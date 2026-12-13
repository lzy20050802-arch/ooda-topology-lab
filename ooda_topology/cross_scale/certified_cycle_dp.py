"""Exact planning and unranking for one directed cycle per role layer.

The counted class broadcasts from the root and uses at most one directed
cycle in each follower role layer. The structural certificate also accepts
multi-cycle graphs, but they are not counted or generated here. A missing
allocation does not prove the full OODA topology problem infeasible.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import comb, factorial, gcd
from typing import Callable

from ooda_topology.core import generate_allowed_edges
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.cycle_union_certificate import (
    CycleUnionCertificate,
)
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.universal_model_bounds import universal_model_bounds
from ooda_topology.predictor_v2.step60 import STEP60_LABELED_IDENTITY_VERSION


@dataclass(frozen=True, slots=True)
class CycleAllocationPlan:
    total_count_exact: int
    unique_structure_count_exact: int
    allocations: tuple[tuple[int, int, int, int], ...]
    truncated: bool


@dataclass(frozen=True, slots=True)
class CertifiedCyclePool:
    candidates: tuple[GeneratedStructure, ...]
    attempted_proposals: int
    allocation_count_exact: int
    unique_structure_count_exact: int
    materialized_allocations: int
    status: str


def _role_follower_groups(condition: GenerationCondition) -> tuple[tuple[str, ...], ...]:
    root = condition.configuration.root_node
    return tuple(tuple(node for node in nodes if node != root)
                 for nodes in condition.configuration.nodes_by_layer.values())


def _variant_count(size: int, length: int) -> int:
    return 1 if length == 0 else comb(size, length) * factorial(length - 1)


def _unique_counter(groups: tuple[tuple[str, ...], ...]
                    ) -> tuple[tuple[tuple[int, ...], ...], Callable[[int, int], int]]:
    choices = tuple((0, *range(2, len(group) + 1)) for group in groups)

    @lru_cache(maxsize=None)
    def unique_from(index: int, remaining: int) -> int:
        if index == 4:
            return int(remaining == 0)
        return sum(_variant_count(len(groups[index]), length)
                   * unique_from(index + 1, remaining - length)
                   for length in choices[index] if length <= remaining)

    return choices, unique_from


def plan_cycle_allocations(
    condition: GenerationCondition, *, materialize_limit: int = 4096,
) -> CycleAllocationPlan:
    """Count all feasible node-count allocations for at most one cycle per role.

    For one role with ``s`` follower nodes, one directed cycle can use zero
    or any integer from 2 to ``s`` nodes. The returned count is
    exact even when only the first ``materialize_limit`` allocations are
    materialized for bounded construction.
    """
    if type(materialize_limit) is not int or materialize_limit < 1:
        raise ValueError("materialize_limit must be a positive integer")
    groups = _role_follower_groups(condition)
    surplus = condition.edge_budget - (condition.node_count - 1)
    if surplus > sum(map(len, groups)):
        return CycleAllocationPlan(0, 0, (), False)
    choices = tuple((0, *range(2, len(group) + 1)) for group in groups)

    @lru_cache(maxsize=None)
    def count_from(index: int, remaining: int) -> int:
        if index == 4:
            return int(remaining == 0)
        return sum(count_from(index + 1, remaining - length)
                   for length in choices[index] if length <= remaining)

    total = count_from(0, surplus)

    _, unique_from = _unique_counter(groups)
    unique_total = unique_from(0, surplus)
    allocations: list[tuple[int, int, int, int]] = []

    def visit(index: int, remaining: int, chosen: tuple[int, ...]) -> None:
        if len(allocations) >= materialize_limit:
            return
        if index == 4:
            if remaining == 0:
                allocations.append(chosen)  # type: ignore[arg-type]
            return
        for length in choices[index]:
            if length <= remaining and count_from(index + 1, remaining - length):
                visit(index + 1, remaining - length, (*chosen, length))
                if len(allocations) >= materialize_limit:
                    return

    visit(0, surplus, ())
    return CycleAllocationPlan(total, unique_total, tuple(allocations),
                               total > len(allocations))


def _key(*parts: object) -> bytes:
    return sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
                  .encode("utf-8")).digest()


def _unrank_role_cycle(group: tuple[str, ...], length: int,
                       rank: int) -> tuple[tuple[str, str], ...]:
    if length == 0:
        return ()
    permutation_count = factorial(length - 1)
    combination_rank, permutation_rank = divmod(rank, permutation_count)
    selected: list[str] = []
    first_index = 0
    for remaining in range(length, 0, -1):
        for index in range(first_index, len(group) - remaining + 1):
            block = comb(len(group) - index - 1, remaining - 1)
            if combination_rank >= block:
                combination_rank -= block
            else:
                selected.append(group[index])
                first_index = index + 1
                break
        else:
            raise RuntimeError("Combination rank escaped its exact range")
    available = selected[1:]
    ordered = [selected[0]]
    for remaining in range(length - 1, 0, -1):
        block = factorial(remaining - 1)
        index, permutation_rank = divmod(permutation_rank, block)
        ordered.append(available.pop(index))
    return tuple((ordered[index], ordered[(index + 1) % length])
                 for index in range(length))


def _unrank_global_cycles(groups: tuple[tuple[str, ...], ...], surplus: int,
                          rank: int, choices: tuple[tuple[int, ...], ...],
                          unique_from: Callable[[int, int], int]
                          ) -> tuple[tuple[str, str], ...]:
    if not 0 <= rank < unique_from(0, surplus):
        raise ValueError("Global cycle rank outside the exact feasible set")
    remaining = surplus
    edges: list[tuple[str, str]] = []
    for role_index, group in enumerate(groups):
        for length in choices[role_index]:
            if length > remaining:
                continue
            suffix_count = unique_from(role_index + 1, remaining - length)
            block = _variant_count(len(group), length) * suffix_count
            if rank >= block:
                rank -= block
                continue
            variant_rank, rank = divmod(rank, suffix_count)
            edges.extend(_unrank_role_cycle(group, length, variant_rank))
            remaining -= length
            break
        else:
            raise RuntimeError("Weighted allocation unranking failed")
    if remaining != 0 or rank != 0:
        raise RuntimeError("Global cycle rank did not terminate exactly")
    return tuple(edges)


def _certified_structure(
    condition: GenerationCondition,
    edges: tuple[tuple[str, str], ...],
    edge_positions: dict[tuple[str, str], int],
    canonical_nodes: tuple[str, ...],
    *, seed: int, attempt: int,
    tag: str = "certified-cycle-dp-1.0.0",
) -> tuple[GeneratedStructure, CycleUnionCertificate]:
    """Validate one constructed graph using precomputed OODA edge positions."""
    root = condition.configuration.root_node
    followers = set(canonical_nodes) - {root}
    broadcast = {(root, follower) for follower in followers}
    if (len(edges) != condition.edge_budget or len(set(edges)) != len(edges)
            or any(edge not in edge_positions for edge in edges)
            or not broadcast.issubset(edges)
            or any(target == root for _, target in edges)):
        raise RuntimeError("Certified construction failed legality, identity, or broadcast")
    incoming = {node: 0 for node in followers}
    outgoing = {node: 0 for node in followers}
    for source, target in edges:
        if source != root:
            outgoing[source] += 1
            incoming[target] += 1
    if any(incoming[node] != outgoing[node] or incoming[node] > 1
           for node in followers):
        raise RuntimeError("Constructed follower edges are not disjoint cycles")
    normalized = tuple(sorted(edges, key=edge_positions.__getitem__))
    payload = {
        "identity_version": STEP60_LABELED_IDENTITY_VERSION,
        "configuration": list(condition.configuration.configuration_tuple),
        "nodes": list(canonical_nodes),
        "normalized_labeled_edges": [list(edge) for edge in normalized],
    }
    identity = sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                      .encode("utf-8")).hexdigest()
    structure = GeneratedStructure(
        topology_id=identity, canonical_edges=normalized, route="rule_guided",
        seed=seed, attempt_index=attempt,
        explanation_tags=(tag, "proved_R1_T_J",
                          "no_training", "fixed_node_labels"),
    )
    surplus = len(edges) - len(broadcast)
    certificate = CycleUnionCertificate(
        edge_count=len(edges), cycle_edge_count=surplus,
        survive_count=2 * surplus, r1=2 * surplus / len(edges),
        settling_time=universal_model_bounds(condition.node_count,
                                              condition.edge_budget).settling_time_lower,
        error_energy=.5,
    )
    return structure, certificate


def build_certified_cycle_pool(
    condition: GenerationCondition,
    *,
    count: int,
    seed: int,
    attempt_limit: int | None = None,
) -> CertifiedCyclePool:
    """Produce unique exact-m topologies with a valid three-objective certificate.

    No strict target labels, small-graph table, or ML model is read. This is
    a mathematically certified fallback/ceiling comparator, not evidence of
    small-data knowledge benefit. The exact structure count covers at most
    one cycle per follower role layer, not every certifiable multi-cycle graph.
    Exact weighted rank/unrank produces K
    different graphs whenever K does not exceed the exact class size and the
    optional attempt limit.
    """
    if (type(count) is not int or not 1 <= count <= 256
            or type(seed) is not int or seed < 0
            or (attempt_limit is not None
                and (type(attempt_limit) is not int or attempt_limit < 1))):
        raise ValueError("Invalid count, seed, or attempt limit")
    plan = plan_cycle_allocations(condition,
                                  materialize_limit=min(4096, max(64, count)))
    if not plan.allocations:
        return CertifiedCyclePool((), 0, plan.total_count_exact,
                                  plan.unique_structure_count_exact, 0,
                                  "no_disjoint_cycle_allocation")
    groups = _role_follower_groups(condition)
    root = condition.configuration.root_node
    broadcast = tuple((root, node) for group in groups for node in group)
    edge_positions = {edge: index for index, edge in enumerate(
        generate_allowed_edges(condition.configuration))}
    canonical_nodes = condition.configuration.canonical_nodes
    if condition.edge_budget == condition.node_count - 1:
        only, certificate = _certified_structure(
            condition, broadcast, edge_positions, canonical_nodes, seed=seed, attempt=0)
        if certificate.survive_count != 0:
            raise RuntimeError("Root-broadcast star failed its structural certificate")
        return CertifiedCyclePool((only,), 1, 1, 1, 1,
                                  "target_count_reached" if count == 1
                                  else "unique_structure_exhausted")
    total_unique = plan.unique_structure_count_exact
    limit = min(count, total_unique, attempt_limit if attempt_limit is not None else count)
    choices, unique_from = _unique_counter(groups)
    if unique_from(0, condition.edge_budget - (condition.node_count - 1)) != total_unique:
        raise RuntimeError("Weighted exact count changed between planning and construction")
    identity = (condition.node_count, condition.configuration.configuration_tuple,
                condition.edge_budget)
    start = int.from_bytes(_key(seed, identity, "start"), "big") % total_unique
    step = int.from_bytes(_key(seed, identity, "step"), "big") % total_unique
    step = step or 1
    while gcd(step, total_unique) != 1:
        step += 1
    candidates: list[GeneratedStructure] = []
    for attempt in range(limit):
        rank = (start + attempt * step) % total_unique
        edges = (*broadcast, *_unrank_global_cycles(groups,
                   condition.edge_budget - (condition.node_count - 1), rank,
                   choices, unique_from))
        item, certificate = _certified_structure(
            condition, edges, edge_positions, canonical_nodes,
            seed=seed, attempt=attempt)
        bounds = universal_model_bounds(condition.node_count, condition.edge_budget)
        if (certificate.cycle_edge_count
                != condition.edge_budget - (condition.node_count - 1)
                or certificate.r1 != float(bounds.r1_upper)
                or abs(certificate.settling_time - bounds.settling_time_lower) > 1e-12
                or abs(certificate.error_energy - bounds.error_energy_lower) > 1e-12):
            raise RuntimeError("Planned cycle failed the exact structural/objective certificate")
        candidates.append(item)
    if len({item.topology_id for item in candidates}) != len(candidates):
        raise RuntimeError("Exact cycle rank/unrank produced duplicate graph identities")
    return CertifiedCyclePool(
        tuple(candidates), len(candidates), plan.total_count_exact, total_unique,
        len(plan.allocations),
        "target_count_reached" if len(candidates) == count else (
            "unique_structure_exhausted" if len(candidates) == total_unique
            else "attempt_limit_reached"),
    )


@lru_cache(maxsize=None)
def _derangement_count(length: int) -> int:
    if length == 0:
        return 1
    if length == 1:
        return 0
    return (length - 1) * (_derangement_count(length - 1)
                           + _derangement_count(length - 2))


@lru_cache(maxsize=None)
def _partial_derangement_count(remaining: int, forbidden: int) -> int:
    """Count bijections with ``forbidden`` independent diagonal exclusions."""
    return sum((-1) ** k * comb(forbidden, k) * factorial(remaining - k)
               for k in range(forbidden + 1))


def _unrank_role_derangement(
    group: tuple[str, ...], length: int, rank: int,
) -> tuple[tuple[str, str], ...]:
    if length == 0:
        return ()
    derangements = _derangement_count(length)
    combination_rank, permutation_rank = divmod(rank, derangements)
    selected: list[str] = []
    first_index = 0
    for remaining in range(length, 0, -1):
        for index in range(first_index, len(group) - remaining + 1):
            block = comb(len(group) - index - 1, remaining - 1)
            if combination_rank >= block:
                combination_rank -= block
            else:
                selected.append(group[index])
                first_index = index + 1
                break
        else:
            raise RuntimeError("Multi-cycle combination rank escaped its exact range")
    available = list(selected)
    edges: list[tuple[str, str]] = []
    for index, source in enumerate(selected):
        remaining_sources = set(selected[index + 1:])
        for target in available:
            if target == source:
                continue
            future_targets = set(available) - {target}
            block = _partial_derangement_count(
                len(available) - 1, len(remaining_sources & future_targets),
            )
            if permutation_rank >= block:
                permutation_rank -= block
                continue
            edges.append((source, target))
            available.remove(target)
            break
        else:
            raise RuntimeError("Multi-cycle permutation rank escaped its exact range")
    if permutation_rank != 0:
        raise RuntimeError("Multi-cycle permutation rank did not terminate")
    return tuple(edges)


def build_certified_multicycle_pool(
    condition: GenerationCondition,
    *,
    count: int,
    seed: int,
    attempt_limit: int | None = None,
) -> CertifiedCyclePool:
    """Unrank the full root-broadcast/disjoint-cycle certificate class.

    Each selected follower has one predecessor and one successor in its own
    role layer; multiple disjoint cycles in one layer are allowed. This is
    still only a sufficient, certifiable structure class, not the full legal
    graph universe. Final output quality needs the common strict evaluator.
    """
    if (type(count) is not int or not 1 <= count <= 256
            or type(seed) is not int or seed < 0
            or (attempt_limit is not None
                and (type(attempt_limit) is not int or attempt_limit < 1))):
        raise ValueError("Invalid count, seed, or attempt limit")
    groups = _role_follower_groups(condition)
    surplus = condition.edge_budget - (condition.node_count - 1)
    if surplus > sum(map(len, groups)):
        return CertifiedCyclePool((), 0, 0, 0, 0,
                                  "no_disjoint_cycle_allocation")
    choices = tuple((0, *range(2, len(group) + 1)) for group in groups)

    @lru_cache(maxsize=None)
    def allocation_count(index: int, remaining: int) -> int:
        if index == 4:
            return int(remaining == 0)
        return sum(allocation_count(index + 1, remaining - length)
                   for length in choices[index] if length <= remaining)

    @lru_cache(maxsize=None)
    def unique_count(index: int, remaining: int) -> int:
        if index == 4:
            return int(remaining == 0)
        return sum(comb(len(groups[index]), length)
                   * _derangement_count(length)
                   * unique_count(index + 1, remaining - length)
                   for length in choices[index] if length <= remaining)

    allocation_total = allocation_count(0, surplus)
    unique_total = unique_count(0, surplus)
    if unique_total == 0:
        return CertifiedCyclePool((), 0, allocation_total, 0, 0,
                                  "no_disjoint_cycle_allocation")
    root = condition.configuration.root_node
    broadcast = tuple((root, node) for group in groups for node in group)
    edge_positions = {edge: index for index, edge in enumerate(
        generate_allowed_edges(condition.configuration))}
    canonical_nodes = condition.configuration.canonical_nodes
    identity = (condition.node_count, condition.configuration.configuration_tuple,
                condition.edge_budget)
    start = int.from_bytes(_key(seed, identity, "multi_start"), "big") % unique_total
    step = int.from_bytes(_key(seed, identity, "multi_step"), "big") % unique_total or 1
    while gcd(step, unique_total) != 1:
        step += 1
    limit = min(count, unique_total, attempt_limit if attempt_limit is not None else count)
    candidates: list[GeneratedStructure] = []
    for attempt in range(limit):
        rank = (start + attempt * step) % unique_total
        remaining = surplus
        internal: list[tuple[str, str]] = []
        for role_index, group in enumerate(groups):
            for length in choices[role_index]:
                if length > remaining:
                    continue
                suffix = unique_count(role_index + 1, remaining - length)
                block = comb(len(group), length) * _derangement_count(length) * suffix
                if rank >= block:
                    rank -= block
                    continue
                variant_rank, rank = divmod(rank, suffix)
                internal.extend(_unrank_role_derangement(group, length, variant_rank))
                remaining -= length
                break
            else:
                raise RuntimeError("Multi-cycle allocation rank escaped its exact range")
        if remaining != 0 or rank != 0:
            raise RuntimeError("Multi-cycle global rank did not terminate")
        item, certificate = _certified_structure(
            condition, (*broadcast, *internal), edge_positions, canonical_nodes,
            seed=seed, attempt=attempt, tag="certified-multicycle-dp-1.0.0",
        )
        bounds = universal_model_bounds(condition.node_count, condition.edge_budget)
        if (certificate.r1 != float(bounds.r1_upper)
                or abs(certificate.settling_time - bounds.settling_time_lower) > 1e-12
                or abs(certificate.error_energy - bounds.error_energy_lower) > 1e-12):
            raise RuntimeError("Multi-cycle candidate failed its objective certificate")
        candidates.append(item)
    if len({item.topology_id for item in candidates}) != len(candidates):
        raise RuntimeError("Multi-cycle rank/unrank produced duplicate graph identities")
    return CertifiedCyclePool(
        tuple(candidates), len(candidates), allocation_total, unique_total,
        0,
        "target_count_reached" if len(candidates) == count else (
            "unique_structure_exhausted" if len(candidates) == unique_total
            else "attempt_limit_reached"),
    )


__all__ = [
    "CycleAllocationPlan", "CertifiedCyclePool", "plan_cycle_allocations",
    "build_certified_cycle_pool", "build_certified_multicycle_pool",
]
