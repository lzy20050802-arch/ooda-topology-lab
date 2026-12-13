"""Target-free quality-first switch between cycle-union and block libraries."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.cycle_union_certificate import certify_broadcast_cycle_union
from ooda_topology.cross_scale.diverse_mixed_portfolio import build_diverse_mixed_portfolio
from ooda_topology.cross_scale.four_role_block import FourRoleBlock
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.cross_scale.role_component_bank import RoleComponent
from ooda_topology.cross_scale.simple_constructive import build_simple_pool


@dataclass(frozen=True, slots=True)
class AdaptiveCertifiedPool:
    candidates: tuple[GeneratedStructure, ...]
    decision: str
    qualified_cycle_certificates: tuple[dict[str, object], ...]
    mixed_search_status: str | None
    attempted_proposals: int


def build_adaptive_certified_portfolio(
    condition: GenerationCondition,
    profile: TaskProfile,
    four_blocks: Sequence[FourRoleBlock],
    small_blocks: Sequence[RoleComponent],
    *,
    count: int,
    target_k: int,
    seed: int,
) -> AdaptiveCertifiedPool:
    """Use mathematical cycle certificates when enough task-qualified graphs exist.

    No target-scale strict labels are read. Every returned graph must still
    pass the common whole-graph strict gate before being called an output.
    """
    if (type(count) is not int or not 1 <= count <= 256
            or type(target_k) is not int or not 1 <= target_k <= count
            or type(seed) is not int or seed < 0 or not isinstance(profile, TaskProfile)):
        raise ValueError("Invalid adaptive candidate, K, seed, or profile input")
    simple = build_simple_pool(condition, method="balanced_cycle_first",
                               count=count, seed=seed)
    qualifying = []
    certificates = []
    for item in simple.candidates:
        certificate = certify_broadcast_cycle_union(condition, item.canonical_edges)
        if certificate is not None and certificate.task_qualified(profile):
            qualifying.append(item)
            certificates.append({
                "topology_id": item.topology_id,
                "edge_count": certificate.edge_count,
                "cycle_edge_count": certificate.cycle_edge_count,
                "survive_count": certificate.survive_count,
                "R1": certificate.r1,
                "T_0.02_math": certificate.settling_time,
                "J_wc": certificate.error_energy,
                "task_feasible_by_mathematical_certificate": True,
            })
    if len(qualifying) >= target_k:
        chosen = qualifying[:count]
        chosen_ids = {item.topology_id for item in chosen}
        for item in simple.candidates:
            if len(chosen) == count:
                break
            if item.topology_id not in chosen_ids:
                chosen.append(item)
                chosen_ids.add(item.topology_id)
        return AdaptiveCertifiedPool(
            tuple(chosen), "qualified_cycle_union_first", tuple(certificates),
            None, simple.attempted_proposals or len(simple.candidates),
        )
    mixed = build_diverse_mixed_portfolio(
        condition, profile, four_blocks, small_blocks, count=count, seed=seed,
    )
    chosen = list(mixed.candidates)
    chosen_ids = {item.topology_id for item in chosen}
    for item in simple.candidates:
        if len(chosen) == count:
            break
        if item.topology_id not in chosen_ids:
            chosen.append(item)
            chosen_ids.add(item.topology_id)
    return AdaptiveCertifiedPool(
        tuple(chosen), "certified_mixed_first", tuple(certificates),
        mixed.search_status,
        (simple.attempted_proposals or len(simple.candidates)) + mixed.examined_search_nodes,
    )


__all__ = ["AdaptiveCertifiedPool", "build_adaptive_certified_portfolio"]
