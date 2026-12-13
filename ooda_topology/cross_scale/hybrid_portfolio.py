"""Target-free alternating portfolio of certified blocks and task construction.

The fixed 50/50 quota and ordering are a development hypothesis. Strict
outcomes are never inspected while constructing or ordering this pool.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.cross_scale.role_component_bank import RoleComponent, assemble_role_components
from ooda_topology.cross_scale.task_redundancy import build_task_pool


@dataclass(frozen=True, slots=True)
class HybridPortfolioPool:
    candidates: tuple[GeneratedStructure, ...]
    component_quota: int
    task_quota: int
    component_count: int
    task_count: int
    duplicate_count: int
    attempted_proposals: int
    selection_semantics: str


def build_hybrid_portfolio(
    condition: GenerationCondition,
    profile: TaskProfile,
    components: Sequence[RoleComponent | Mapping[str, object]],
    *,
    count: int,
    seed: int,
    composition_limit: int = 2048,
) -> HybridPortfolioPool:
    """Use at most ``count`` generated proposals and alternate both routes.

    Odd quotas give the extra slot to the component route. Duplicate topology
    IDs are omitted; no replacement candidate is generated beyond the quota.
    Each constituent route retains its own target-free ordering.
    """
    if type(count) is not int or not 2 <= count <= 256:
        raise ValueError("Hybrid count must be an integer in [2, 256]")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a non-negative integer")
    if not isinstance(profile, TaskProfile):
        raise ValueError("profile must be a TaskProfile")
    component_quota = (count + 1) // 2
    task_quota = count // 2
    component = assemble_role_components(
        condition, components, count=component_quota, seed=seed,
        task_profile=profile, composition_limit=max(composition_limit, component_quota),
    )
    task = build_task_pool(
        condition, task_profile=profile, count=task_quota, seed=seed,
        protected_prefix=1,
    )
    merged: list[GeneratedStructure] = []
    seen: set[str] = set()
    duplicates = 0
    for index in range(max(len(component.candidates), len(task.candidates))):
        for batch in (component.candidates, task.candidates):
            if index >= len(batch):
                continue
            item = batch[index]
            if item.topology_id in seen:
                duplicates += 1
            else:
                seen.add(item.topology_id)
                merged.append(item)
    return HybridPortfolioPool(
        candidates=tuple(merged), component_quota=component_quota,
        task_quota=task_quota, component_count=len(component.candidates),
        task_count=len(task.candidates), duplicate_count=duplicates,
        attempted_proposals=component.explored_compositions + task.attempted_proposals,
        selection_semantics="fixed 50/50 component/task quotas, component first alternating; no strict-label peeking",
    )


__all__ = ["HybridPortfolioPool", "build_hybrid_portfolio"]
