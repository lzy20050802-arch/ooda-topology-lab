"""Target-free source mixing and edge-set diversity ordering.

The adaptive fraction is an empirical routing heuristic, not a theorem.  This
module only selects/reorders already generated candidates; it never reads true
R1, settling-time, energy, Pareto, or task-qualification labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure


@dataclass(frozen=True, slots=True)
class ComponentMix:
    candidates: tuple[GeneratedStructure, ...]
    source_membership: tuple[tuple[str, ...], ...]
    requested_archive_count: int
    requested_data_free_count: int
    realized_archive_count: int
    realized_data_free_count: int


def adaptive_archive_fraction(node_count: int, edge_budget: int) -> float:
    """Use the frozen M109.5e piecewise empirical rule."""
    if type(node_count) is not int or node_count < 2:
        raise ValueError("node_count must be an integer >= 2")
    if type(edge_budget) is not int or edge_budget < node_count - 1:
        raise ValueError("edge_budget must cover root reachability")
    rho = (edge_budget - (node_count - 1)) / (node_count - 1)
    return 0.25 if rho <= 0.5 else 0.75


def edge_swap_distance(left: GeneratedStructure, right: GeneratedStructure) -> int:
    """Return the number of directed edge replacements between equal-size graphs."""
    left_edges, right_edges = set(left.canonical_edges), set(right.canonical_edges)
    if len(left_edges) != len(right_edges):
        raise ValueError("edge-swap distance requires equal edge counts")
    return len(left_edges ^ right_edges) // 2


def mix_component_candidates(
    archive_candidates: Sequence[GeneratedStructure],
    data_free_candidates: Sequence[GeneratedStructure],
    *,
    count: int,
    archive_fraction: float,
) -> ComponentMix:
    """Select a deterministic source-quota mix and disclose source overlap.

    Each input order is the source route's target-free component-certificate
    ranking.  Duplicate topology identities are selected once; remaining slots
    are filled by deterministic rank-interleaving.  Membership reports whether
    a selected graph occurred in either source pool, avoiding false claims of
    exclusive provenance when pools overlap.
    """
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer")
    if isinstance(archive_fraction, bool) or not isinstance(archive_fraction, (float, int)):
        raise ValueError("archive_fraction must be numeric")
    if not 0.0 <= float(archive_fraction) <= 1.0:
        raise ValueError("archive_fraction must lie in [0,1]")
    archive_ids = [item.topology_id for item in archive_candidates]
    data_free_ids = [item.topology_id for item in data_free_candidates]
    if len(archive_ids) != len(set(archive_ids)) or len(data_free_ids) != len(set(data_free_ids)):
        raise ValueError("source candidate pools must be unique by topology_id")
    membership = {
        identity: tuple(source for source, ids in (
            ("archive", set(archive_ids)), ("data_free", set(data_free_ids))
        ) if identity in ids)
        for identity in set(archive_ids) | set(data_free_ids)
    }
    archive_quota = min(len(archive_candidates), round(count * float(archive_fraction)))
    data_free_quota = min(len(data_free_candidates), count - archive_quota)
    selected: list[GeneratedStructure] = []
    seen: set[str] = set()

    def take(pool: Sequence[GeneratedStructure], limit: int) -> None:
        added = 0
        for item in pool:
            if added >= limit:
                return
            if item.topology_id not in seen:
                selected.append(item)
                seen.add(item.topology_id)
                added += 1

    # Consume source quotas while preserving each source's own ranking.
    take(archive_candidates, archive_quota)
    target_total = min(count, archive_quota + data_free_quota)
    for item in data_free_candidates:
        if len(selected) >= target_total:
            break
        if item.topology_id not in seen:
            selected.append(item)
            seen.add(item.topology_id)
    # Refill any slots lost to overlap or a short source pool by rank interleave.
    cursors = [0, 0]
    pools = (archive_candidates, data_free_candidates)
    while len(selected) < count:
        changed = False
        for source_index, pool in enumerate(pools):
            while cursors[source_index] < len(pool):
                item = pool[cursors[source_index]]
                cursors[source_index] += 1
                if item.topology_id not in seen:
                    selected.append(item)
                    seen.add(item.topology_id)
                    changed = True
                    break
        if not changed:
            break
    selected = selected[:count]
    selected_membership = tuple(membership[item.topology_id] for item in selected)
    return ComponentMix(
        candidates=tuple(selected), source_membership=selected_membership,
        requested_archive_count=archive_quota,
        requested_data_free_count=data_free_quota,
        realized_archive_count=sum("archive" in item for item in selected_membership),
        realized_data_free_count=sum("data_free" in item for item in selected_membership),
    )


def greedy_diversity_order(
    candidates: Sequence[GeneratedStructure], *, seed: int,
) -> tuple[GeneratedStructure, ...]:
    """Greedy max-min edge-swap ordering with deterministic hash tie breaks."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    identities = [item.topology_id for item in candidates]
    if len(identities) != len(set(identities)):
        raise ValueError("candidate identities must be unique")
    remaining = list(candidates)
    if not remaining:
        return ()
    def tie(item: GeneratedStructure) -> tuple[str, str]:
        return sha256(f"{seed}|{item.topology_id}".encode()).hexdigest(), item.topology_id

    selected = [min(remaining, key=tie)]
    remaining.remove(selected[0])
    while remaining:
        distances = {
            item.topology_id: min(edge_swap_distance(item, chosen) for chosen in selected)
            for item in remaining
        }
        max_distance = max(distances.values())
        next_item = min(
            (item for item in remaining if distances[item.topology_id] == max_distance),
            key=tie,
        )
        selected.append(next_item)
        remaining.remove(next_item)
    return tuple(selected)


__all__ = [
    "ComponentMix", "adaptive_archive_fraction", "edge_swap_distance",
    "greedy_diversity_order", "mix_component_candidates",
]
