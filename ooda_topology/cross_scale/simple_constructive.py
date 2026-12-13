"""Training-free, fixed-budget constructions for an honest strong comparison.

These methods use only OODA legality and elementary structural policies. They
never access objective labels, fitted models, or the small-scale data archive.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Sequence

from ooda_topology.core import generate_allowed_edges, is_root_reachable, normalize_edges
from ooda_topology.cross_scale.baselines import GeneratedStructure, compute_rule_feature_records
from ooda_topology.cross_scale.baselines import rank_rule_only
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.predictor_v2.step60 import generate_labeled_root_free_pool
from ooda_topology.predictor_v2.step60 import STEP60_LABELED_IDENTITY_VERSION


VERSION = "simple-constructive-1.0.0"
METHODS = (
    "legacy_champion",
    "star_target_cover",
    "balanced_cycle_first",
    "legal_random",
    "transparent_portfolio",
)
Edge = tuple[str, str]


@dataclass(frozen=True, slots=True)
class ConstructivePool:
    candidates: tuple[GeneratedStructure, ...]
    ranking: tuple[str, ...]
    method: str
    attempted_proposals: int | None
    balanced_prefix_count: int = 0


def _key(*values: object) -> bytes:
    return sha256(json.dumps(values, separators=(",", ":")).encode()).digest()


def _structure(
    condition: GenerationCondition,
    edges: Sequence[Edge],
    *,
    method: str,
    seed: int,
    attempt: int,
) -> GeneratedStructure:
    normalized = normalize_edges(condition.configuration, edges)
    if len(normalized) != condition.edge_budget or not is_root_reachable(
        condition.configuration, normalized
    ):
        raise ValueError("Simple construction violated the fixed condition")
    if any(target == condition.configuration.root_node for _, target in normalized):
        raise ValueError("Simple construction introduced a root incoming edge")
    # Match the established Step60/77 identity; provenance is not graph identity.
    payload = {
        "identity_version": STEP60_LABELED_IDENTITY_VERSION,
        "configuration": list(condition.configuration.configuration_tuple),
        "nodes": list(condition.configuration.canonical_nodes),
        "normalized_labeled_edges": [list(edge) for edge in normalized],
    }
    topology_id = sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    return GeneratedStructure(
        topology_id=topology_id,
        canonical_edges=normalized,
        route="rule_guided",
        seed=seed,
        attempt_index=attempt,
        explanation_tags=(VERSION, method, "no_training", "fixed_node_labels"),
    )


def _catalogue(condition: GenerationCondition) -> tuple[tuple[Edge, ...], tuple[Edge, ...]]:
    root = condition.configuration.root_node
    nodes = condition.configuration.canonical_nodes
    star = tuple((root, node) for node in nodes if node != root)
    extras = tuple(
        edge
        for edge in generate_allowed_edges(condition.configuration)
        if edge[0] != root and edge[1] != root
    )
    if condition.edge_budget > len(star) + len(extras):
        raise ValueError("Root-free edge budget exceeds the allowed catalogue")
    return star, extras


def _cover_edges(condition: GenerationCondition, *, seed: int, attempt: int) -> tuple[Edge, ...]:
    """Root-to-all plus a different target before repeat-target augmentation."""
    star, extras = _catalogue(condition)
    needed = condition.edge_budget - len(star)
    groups: dict[str, list[Edge]] = {}
    for edge in extras:
        groups.setdefault(edge[1], []).append(edge)
    selected: list[Edge] = []
    targets = sorted(groups, key=lambda target: (_key(seed, attempt, "target", target), target))
    for target in targets:
        if len(selected) == needed:
            break
        selected.append(
            min(groups[target], key=lambda edge: (_key(seed, attempt, "parent", edge), edge))
        )
    remaining = sorted(
        set(extras) - set(selected),
        key=lambda edge: (_key(seed, attempt, "extra", edge), edge),
    )
    selected.extend(remaining[: needed - len(selected)])
    return star + tuple(selected)


def _cycle_edges(
    condition: GenerationCondition, *, seed: int, attempt: int
) -> tuple[Edge, ...] | None:
    """Add entire directed cycles inside roles, never leave a one-edge residue."""
    star, extras = _catalogue(condition)
    remaining = condition.edge_budget - len(star)
    if remaining == 0:
        return star
    allowed = set(extras)
    selected: set[Edge] = set()
    groups = [
        tuple(node for node in nodes if node != condition.configuration.root_node)
        for nodes in condition.configuration.nodes_by_layer.values()
    ]
    for round_index in range(4 * (condition.node_count + remaining)):
        cycles: list[tuple[Edge, ...]] = []
        for group_index, group in enumerate(groups):
            ordered = sorted(
                group,
                key=lambda node: (_key(seed, attempt, round_index, group_index, node), node),
            )
            for length in range(2, min(len(group), remaining) + 1):
                if remaining - length == 1:
                    continue
                cycle = tuple(
                    (ordered[index], ordered[(index + 1) % length]) for index in range(length)
                )
                if set(cycle) <= allowed and not set(cycle) & selected:
                    cycles.append(cycle)
        if not cycles:
            return None
        covered = {target for _, target in selected}
        cycle = min(
            cycles,
            key=lambda item: (
                -len({target for _, target in item} - covered),
                _key(seed, attempt, round_index, item), item,
            ),
        )
        selected.update(cycle)
        remaining -= len(cycle)
        if remaining == 0:
            return star + tuple(sorted(selected))
    return None


def _round_robin(queues: Sequence[Sequence[str]]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for index in range(max((len(queue) for queue in queues), default=0)):
        for queue in queues:
            if index < len(queue) and queue[index] not in seen:
                seen.add(queue[index])
                result.append(queue[index])
    return tuple(result)


def build_simple_pool(
    condition: GenerationCondition,
    *,
    method: str,
    count: int = 96,
    seed: int = 0,
    maximum_attempts: int = 4096,
) -> ConstructivePool:
    """Return at most ``count`` unique candidates and disclose natural exhaustion.

    Cycle-first may have few balanced candidates for a particular exact edge
    budget. It first keeps those, then uses the declared cover fallback. It
    does not invent duplicates to fill a strict budget.
    """
    if method not in {"star_target_cover", "balanced_cycle_first"}:
        raise ValueError("Unknown training-free construction")
    if type(count) is not int or count <= 0 or count > 4096:
        raise ValueError("Candidate count must lie in [1,4096]")
    if type(seed) is not int or seed < 0 or maximum_attempts <= 0:
        raise ValueError("Invalid seed or attempt budget")
    _catalogue(condition)
    selected: dict[str, GeneratedStructure] = {}
    attempted = 0
    if method == "balanced_cycle_first":
        for attempt in range(min(512, maximum_attempts // 2)):
            edges = _cycle_edges(condition, seed=seed, attempt=attempt)
            attempted += 1
            if edges is not None:
                structure = _structure(condition, edges, method=method, seed=seed, attempt=attempt)
                selected.setdefault(structure.topology_id, structure)
            if len(selected) >= count:
                break
    balanced_count = len(selected) if method == "balanced_cycle_first" else 0
    for attempt in range(maximum_attempts - attempted):
        if len(selected) >= count:
            break
        edges = _cover_edges(condition, seed=seed, attempt=attempt)
        attempted += 1
        structure = _structure(
            condition, edges, method=f"{method}_cover", seed=seed, attempt=attempt
        )
        selected.setdefault(structure.topology_id, structure)
        if condition.edge_budget == condition.node_count - 1:
            break  # One root star, regardless of how often it is proposed.
    candidates = tuple(selected.values())
    if method == "balanced_cycle_first":
        prefix = sorted(
            candidates[:balanced_count],
            key=lambda item: (
                -len({target for source, target in item.canonical_edges if source != "OBS1"}),
                item.topology_id,
            ),
        )
        candidates = tuple(prefix) + candidates[balanced_count:]
    return ConstructivePool(
        candidates=candidates,
        ranking=tuple(item.topology_id for item in candidates),
        method=method,
        attempted_proposals=attempted,
        balanced_prefix_count=balanced_count,
    )


def _legacy_pool(condition: GenerationCondition, *, count: int, seed: int) -> ConstructivePool:
    """Reuse the frozen rule ranking, with a disclosed internal rule reservoir."""
    random_count = count - count // 2
    rule_count = count // 2
    random = generate_labeled_root_free_pool(
        condition, route="legal_random", count=random_count, seed=seed * 100 + 1
    )
    rule = generate_labeled_root_free_pool(
        condition,
        route="rule_guided",
        count=max(rule_count * 3, rule_count + 24),
        seed=seed * 100 + 2,
    )
    excluded = {item.topology_id for item in random}
    disjoint = tuple(item for item in rule if item.topology_id not in excluded)[:rule_count]
    if len(disjoint) != rule_count:
        raise RuntimeError("Cannot fill a disjoint legacy pool")
    pool = random + disjoint
    ranking = rank_rule_only(compute_rule_feature_records(condition, pool))
    attempts = sum(max(item.attempt_index for item in batch) + 1 for batch in (random, rule))
    return ConstructivePool(pool, ranking, "legacy_champion", attempts)


def build_method_pool(
    condition: GenerationCondition, *, method: str, count: int = 96, seed: int = 0
) -> ConstructivePool:
    """Frozen five-method engine; no method reads strict targets during ranking."""
    if method not in METHODS:
        raise ValueError("Unknown Step86 method")
    if method in {"star_target_cover", "balanced_cycle_first"}:
        return build_simple_pool(condition, method=method, count=count, seed=seed)
    if method == "legacy_champion":
        return _legacy_pool(condition, count=count, seed=seed)
    if method == "legal_random":
        pool = generate_labeled_root_free_pool(
            condition, route="legal_random", count=count, seed=seed * 100 + 3
        )
        return ConstructivePool(
            pool, tuple(item.topology_id for item in pool), method,
            max(item.attempt_index for item in pool) + 1,
        )
    if count < 6:
        piece = build_simple_pool(
            condition, method="balanced_cycle_first", count=count, seed=seed
        )
        return ConstructivePool(
            piece.candidates, piece.ranking, method,
            piece.attempted_proposals, piece.balanced_prefix_count,
        )
    base_count = max(2, count // 3)
    pieces = (
        build_simple_pool(condition, method="balanced_cycle_first", count=base_count, seed=seed),
        build_simple_pool(condition, method="star_target_cover", count=base_count, seed=seed + 1),
        _legacy_pool(condition, count=count - 2 * base_count, seed=seed + 2),
    )
    by_id = {item.topology_id: item for piece in pieces for item in piece.candidates}
    ranking = list(_round_robin(tuple(piece.ranking for piece in pieces)))
    refill = build_simple_pool(
        condition, method="star_target_cover", count=count, seed=seed + 10000
    )
    for item in refill.candidates:
        if len(ranking) == count:
            break
        if item.topology_id not in by_id:
            by_id[item.topology_id] = item
            ranking.append(item.topology_id)
    return ConstructivePool(
        tuple(by_id[item] for item in ranking), tuple(ranking), method,
        sum(piece.attempted_proposals or 0 for piece in pieces)
        + (refill.attempted_proposals or 0),
        pieces[0].balanced_prefix_count,
    )


def structural_r1_upper_bound(condition: GenerationCondition) -> float:
    """Necessary bound, for root-free simple graphs under the current model.

    Every follower needs an incoming edge; at least 2q-m followers still have
    only one. An allowed in-degree of one additionally forces a root bridge.
    This diagnostic is evaluated after preregistration, not used as a label.
    """
    root = condition.configuration.root_node
    incoming = {node: 0 for node in condition.configuration.canonical_nodes if node != root}
    for _, target in generate_allowed_edges(condition.configuration):
        if target != root:
            incoming[target] += 1
    q = condition.node_count - 1
    forced = sum(count == 1 for count in incoming.values())
    bridges = max(0, 2 * q - condition.edge_budget, forced)
    return 1.0 - bridges / condition.edge_budget


__all__ = [
    "METHODS", "VERSION", "ConstructivePool", "build_method_pool", "build_simple_pool",
    "structural_r1_upper_bound",
]
