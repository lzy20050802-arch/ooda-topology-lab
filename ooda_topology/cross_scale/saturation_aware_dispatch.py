"""Proof-gated fast path for root-star candidates that saturate proven bounds.

The certificate is restricted to the root-star subfamily.  It never replaces
the common strict evaluator for output validation and never implies a global
optimum over all legal rooted topologies.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import log
from typing import Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile


@dataclass(frozen=True, slots=True)
class RootStarSaturationCertificate:
    topology_id: str
    follower_count: int
    edge_count: int
    extra_edge_count: int
    covered_followers: int
    survive_count: int
    root_star_survive_upper_bound: int
    r1: float
    r1_upper_bound: float
    balanced_root_star: bool
    normal_grounded_laplacian: bool
    settling_time: float | None
    energy: float | None
    task_feasible: bool
    saturated: bool


@dataclass(frozen=True, slots=True)
class SaturationDispatch:
    route: str
    candidates: tuple[GeneratedStructure, ...]
    certificates: tuple[RootStarSaturationCertificate, ...]
    fallback_reason: str | None
    fallback_candidates: tuple[GeneratedStructure, ...]


def certify_root_star_candidate(
    condition: GenerationCondition,
    candidate: GeneratedStructure,
    task_profile: TaskProfile | None = None,
) -> RootStarSaturationCertificate | None:
    """Certify exact root-star R1 bounds and, when balanced, T/J bounds.

    All edges are represented as (source, target), while the grounded integer
    Laplacian follows A[target, source]=1 and L=D_in-A.  A balanced follower
    subgraph gives the existing exact certificate T=ln(50), J=1/2.
    """
    profile = task_profile or TaskProfile()
    if not isinstance(profile, TaskProfile):
        raise ValueError("task_profile must be a TaskProfile")
    config = condition.configuration
    root = config.root_node
    followers = tuple(node for node in config.canonical_nodes if node != root)
    q = len(followers)
    edges = tuple(candidate.canonical_edges)
    edge_set = set(edges)
    if len(edge_set) != len(edges):
        raise ValueError("candidate contains duplicate edges")
    if len(edges) != condition.edge_budget:
        raise ValueError("candidate edge count does not match GenerationCondition")
    node_set = set(config.canonical_nodes)
    if any(source not in node_set or target not in node_set or source == target
           for source, target in edges):
        raise ValueError("candidate has an unknown node or self-loop")
    if any(target == root for _, target in edges):
        return None
    star = {(root, node) for node in followers}
    if not star.issubset(edge_set):
        return None

    extras = edge_set - star
    index = {node: position for position, node in enumerate(followers)}
    grounded = [[0 for _ in range(q)] for _ in range(q)]
    extra_indegree = [0] * q
    extra_outdegree = [0] * q
    for source, target in edges:
        row = index[target]
        grounded[row][row] += 1
        if source != root:
            column = index[source]
            grounded[row][column] -= 1
            extra_indegree[row] += 1
            extra_outdegree[column] += 1

    balanced = (
        all(sum(row) == 1 for row in grounded)
        and all(sum(grounded[row][column] for row in range(q)) == 1
                for column in range(q))
    )
    gram = [
        [
            sum(grounded[row][left] * grounded[row][right] for row in range(q))
            for right in range(q)
        ]
        for left in range(q)
    ]
    reverse_gram = [
        [
            sum(grounded[left][row] * grounded[right][row] for row in range(q))
            for right in range(q)
        ]
        for left in range(q)
    ]
    normal = gram == reverse_gram
    covered = sum(value > 0 for value in extra_indegree)
    extra_count = len(extras)
    survive = extra_count + covered
    survive_upper = extra_count + min(extra_count, q)
    edge_count = len(edges)
    r1 = survive / edge_count
    r1_upper = survive_upper / edge_count
    # Eulerian balance alone does not imply normality.  Only a normal grounded
    # Laplacian certifies equality in the T and J lower bounds.
    exact_dynamics = balanced and normal
    settling = log(50.0) if exact_dynamics else None
    energy = 0.5 if exact_dynamics else None

    constraints = profile.constraints
    task_feasible = bool(
        (constraints.minimum_r1 is None
         or Fraction(survive, edge_count) >= constraints.minimum_r1)
        and (constraints.maximum_settling_time is None
             or (settling is not None and settling <= constraints.maximum_settling_time))
        and (constraints.maximum_error_energy is None
             or (energy is not None and energy <= constraints.maximum_error_energy))
        and (constraints.maximum_edge_count is None
             or edge_count <= constraints.maximum_edge_count)
    )
    saturated = exact_dynamics and survive == survive_upper and task_feasible
    return RootStarSaturationCertificate(
        topology_id=candidate.topology_id,
        follower_count=q,
        edge_count=edge_count,
        extra_edge_count=extra_count,
        covered_followers=covered,
        survive_count=survive,
        root_star_survive_upper_bound=survive_upper,
        r1=r1,
        r1_upper_bound=r1_upper,
        balanced_root_star=balanced,
        normal_grounded_laplacian=normal,
        settling_time=settling,
        energy=energy,
        task_feasible=task_feasible,
        saturated=saturated,
    )


def select_saturated_fast_path(
    condition: GenerationCondition,
    simple_candidates: Sequence[GeneratedStructure],
    *,
    count: int,
    task_profile: TaskProfile | None = None,
) -> SaturationDispatch:
    """Use simple candidates only when the requested full K reaches all bounds.

    If the certificate does not fill K unique candidates, return an explicit
    fallback-required decision with no selected output, while preserving the
    simple pool for use if the advanced generator fails or times out.  Any such
    rescue candidates still require strict evaluation.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    identities = [item.topology_id for item in simple_candidates]
    if len(identities) != len(set(identities)):
        raise ValueError("simple candidate pool must be unique by topology_id")
    certifiable: list[tuple[GeneratedStructure, RootStarSaturationCertificate]] = []
    for candidate in simple_candidates:
        certificate = certify_root_star_candidate(condition, candidate, task_profile)
        if certificate is not None and certificate.saturated:
            certifiable.append((candidate, certificate))
    if len(certifiable) < count:
        return SaturationDispatch(
            route="fallback_required",
            candidates=(),
            certificates=tuple(item[1] for item in certifiable),
            fallback_reason="fewer_than_K_unique_candidates_reach_all_root_star_bounds",
            fallback_candidates=tuple(simple_candidates),
        )
    selected = certifiable[:count]
    return SaturationDispatch(
        route="root_star_saturation_fast_path",
        candidates=tuple(item[0] for item in selected),
        certificates=tuple(item[1] for item in selected),
        fallback_reason=None,
        fallback_candidates=(),
    )


__all__ = [
    "RootStarSaturationCertificate",
    "SaturationDispatch",
    "certify_root_star_candidate",
    "select_saturated_fast_path",
]
