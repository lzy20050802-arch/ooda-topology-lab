"""Exact task metrics for root broadcast plus disjoint directed cycles."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import log
from typing import Sequence

from ooda_topology.core import validate_topology
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile


@dataclass(frozen=True, slots=True)
class CycleUnionCertificate:
    edge_count: int
    cycle_edge_count: int
    survive_count: int
    r1: float
    settling_time: float
    error_energy: float

    def task_qualified(self, profile: TaskProfile) -> bool:
        if not isinstance(profile, TaskProfile):
            raise ValueError("profile must be a TaskProfile")
        constraints = profile.constraints
        return bool(
            (constraints.minimum_r1 is None
             or Fraction(self.survive_count, self.edge_count) >= constraints.minimum_r1)
            and (constraints.maximum_settling_time is None
                 or self.settling_time <= constraints.maximum_settling_time)
            and (constraints.maximum_error_energy is None
                 or self.error_energy <= constraints.maximum_error_energy)
            and (constraints.maximum_edge_count is None
                 or self.edge_count <= constraints.maximum_edge_count)
        )


def certify_broadcast_cycle_union(
    condition: GenerationCondition,
    edges: Sequence[tuple[str, str]],
) -> CycleUnionCertificate | None:
    """Return exact R1/T/J only when the verifiable cycle-union class holds.

    Follower internal in/out degrees must each be zero or one and equal.
    This makes the internal graph a disjoint union of directed cycles. The
    root must broadcast to every follower and receive no edge. Other legal
    graphs return None rather than inheriting this special-case theorem.
    """
    try:
        validation = validate_topology(condition.configuration, edges)
    except ValueError:
        return None
    canonical = validation.normalized_edges
    if len(canonical) != condition.edge_budget or not validation.is_root_reachable:
        return None
    root = condition.configuration.root_node
    followers = set(condition.configuration.canonical_nodes) - {root}
    root_edges = {(root, node) for node in followers}
    if not root_edges.issubset(canonical) or any(target == root for _, target in canonical):
        return None
    internal = [(source, target) for source, target in canonical if source != root]
    incoming = {node: 0 for node in followers}
    outgoing = {node: 0 for node in followers}
    for source, target in internal:
        outgoing[source] += 1
        incoming[target] += 1
    if any(incoming[node] != outgoing[node] or incoming[node] > 1 for node in followers):
        return None
    cycle_edges = len(internal)
    survived = 2 * cycle_edges
    return CycleUnionCertificate(
        edge_count=len(canonical), cycle_edge_count=cycle_edges,
        survive_count=survived, r1=survived / len(canonical),
        settling_time=log(50.0), error_energy=0.5,
    )


__all__ = ["CycleUnionCertificate", "certify_broadcast_cycle_union"]
