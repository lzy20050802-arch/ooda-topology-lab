"""Bounded, task-feasible and non-dominated certified role-block library."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.four_role_block import FourRoleBlock
from ooda_topology.cross_scale.mixed_role_blocks import assemble_mixed_blocks
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.cross_scale.role_component_bank import RoleComponent
from ooda_topology.cross_scale.simple_constructive import build_simple_pool


@dataclass(frozen=True, slots=True)
class DiverseMixedPool:
    candidates: tuple[GeneratedStructure, ...]
    predicted_metrics: tuple[dict[str, object], ...]
    examined_search_nodes: int
    completed_compositions: int
    selected_pareto_signatures: int
    fallback_count: int
    search_status: str


def _dominates(a: dict[str, object], b: dict[str, object]) -> bool:
    no_worse = (a["R1"] >= b["R1"] and a["T_0.02_math"] <= b["T_0.02_math"]
                and a["J_wc"] <= b["J_wc"])
    better = (a["R1"] > b["R1"] or a["T_0.02_math"] < b["T_0.02_math"]
              or a["J_wc"] < b["J_wc"])
    return bool(no_worse and better)


def _signature(row: dict[str, object]) -> tuple[int, float, float]:
    return (int(row["survive_count"]), round(float(row["T_0.02_math"]), 8),
            round(float(row["J_wc"]), 8))


def _block_distance(a: dict[str, object], b: dict[str, object]) -> int:
    left = Counter(a["block_ids"])
    right = Counter(b["block_ids"])
    return sum(abs(left[key] - right[key]) for key in left.keys() | right.keys())


def build_diverse_mixed_portfolio(
    condition: GenerationCondition,
    profile: TaskProfile,
    four_blocks: Sequence[FourRoleBlock],
    small_blocks: Sequence[RoleComponent],
    *,
    count: int,
    seed: int,
) -> DiverseMixedPool:
    """Prioritize Pareto-feasible signatures then role-block composition spread.

    Fallback simple candidates have no local certificate; they are never
    considered qualified before the common whole-graph strict gate.
    """
    if type(count) is not int or not 1 <= count <= 256 or type(seed) is not int or seed < 0:
        raise ValueError("count must be 1..256 and seed a nonnegative integer")
    composition_limit = min(4096, max(64, 4 * count))
    pool = assemble_mixed_blocks(
        condition, four_blocks, small_blocks,
        count=min(256, max(64, count)), seed=seed, task_profile=profile,
        composition_limit=composition_limit,
        search_node_limit=max(1000, 30 * composition_limit),
    )
    by_id = {item.topology_id: item for item in pool.candidates}
    rows = list(pool.predicted_metrics)
    pareto = [row for row in rows if not any(_dominates(other, row) for other in rows)]
    if len(pareto) < count:
        eligible = [*pareto, *(row for row in rows if row not in pareto)]
    else:
        eligible = pareto

    selected: list[dict[str, object]] = []
    selected_ids: set[str] = set()
    seen_signatures: set[tuple[int, float, float]] = set()
    for row in eligible:
        if len(selected) == count:
            break
        signature = _signature(row)
        if signature not in seen_signatures:
            selected.append(row)
            selected_ids.add(str(row["topology_id"]))
            seen_signatures.add(signature)
    while len(selected) < min(count, len(eligible)):
        remaining = [row for row in eligible if row["topology_id"] not in selected_ids]
        best = max(remaining, key=lambda row: (
            min(_block_distance(row, old) for old in selected) if selected else 0,
            -eligible.index(row),
        ))
        selected.append(best)
        selected_ids.add(str(best["topology_id"]))

    candidates = [by_id[str(row["topology_id"])] for row in selected]
    fallback_count = 0
    if len(candidates) < count:
        simple = build_simple_pool(condition, method="balanced_cycle_first",
                                   count=count, seed=seed)
        for item in simple.candidates:
            if len(candidates) == count:
                break
            if item.topology_id not in selected_ids:
                candidates.append(item)
                selected_ids.add(item.topology_id)
                fallback_count += 1
    tagged = tuple({**row, "library_tier": "pareto_core" if row in pareto else "task_qualified_representative"}
                   for row in selected)
    return DiverseMixedPool(
        tuple(candidates), tagged, pool.visited_search_nodes,
        pool.completed_compositions, len({_signature(row) for row in selected if row in pareto}),
        fallback_count, pool.status,
    )


__all__ = ["DiverseMixedPool", "build_diverse_mixed_portfolio"]
