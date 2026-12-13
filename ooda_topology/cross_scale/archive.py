"""Strict best-found layered archive construction for conditional generation."""

from __future__ import annotations

from typing import Final, Sequence

import numpy as np

from ooda_topology.analysis import TopologyObjectiveRecord
from ooda_topology.cross_scale.near_pareto import label_condition_quality_layers
from ooda_topology.cross_scale.protocol import (
    EvaluationBudget,
    LayeredLibraryResult,
    TaskPreset,
    TaskProfile,
    TopologyCandidate,
)


BEST_FOUND_ARCHIVE_VERSION: Final[str] = "strict-best-found-archive-1.0.0"


def _objective_record(candidate: TopologyCandidate) -> TopologyObjectiveRecord:
    metrics = candidate.strict_metrics
    if metrics is None:
        raise ValueError("Layered archive candidates require strict metrics.")
    return TopologyObjectiveRecord(
        topology_id=candidate.topology_id,
        readable_id=candidate.readable_id,
        node_count=candidate.condition.node_count,
        configuration_id=candidate.condition.configuration_id,
        edge_count=metrics.edge_count,
        survival_numerator=metrics.survival_numerator,
        survival_denominator=metrics.survival_denominator,
        settling_time=metrics.settling_time,
        worst_case_error_energy=metrics.worst_case_error_energy,
    )


def _task_feasible(candidate: TopologyCandidate, profile: TaskProfile) -> bool:
    metrics = candidate.strict_metrics
    if metrics is None:
        return False
    constraints = profile.constraints
    return (
        (constraints.minimum_r1 is None or metrics.r1 >= constraints.minimum_r1)
        and (
            constraints.maximum_settling_time is None
            or metrics.settling_time <= constraints.maximum_settling_time
        )
        and (
            constraints.maximum_error_energy is None
            or metrics.worst_case_error_energy <= constraints.maximum_error_energy
        )
        and (
            constraints.maximum_edge_count is None
            or metrics.edge_count <= constraints.maximum_edge_count
        )
    )


def _balanced_key(
    candidate: TopologyCandidate,
    feasible: Sequence[TopologyCandidate],
) -> tuple[float | str, ...]:
    metrics = candidate.strict_metrics
    if metrics is None:
        raise RuntimeError("Balanced selection requires strict metrics.")
    values = np.asarray(
        [
            (
                1.0 - float(item.strict_metrics.r1),
                item.strict_metrics.settling_time,
                item.strict_metrics.worst_case_error_energy,
            )
            for item in feasible
            if item.strict_metrics is not None
        ],
        dtype=np.float64,
    )
    lower = np.min(values, axis=0)
    upper = np.max(values, axis=0)
    scale = upper - lower
    scale[scale <= np.finfo(np.float64).eps] = 1.0
    normalized = (
        np.asarray(
            (
                1.0 - float(metrics.r1),
                metrics.settling_time,
                metrics.worst_case_error_energy,
            )
        )
        - lower
    ) / scale
    return (
        float(np.max(normalized)),
        float(normalized[0]),
        float(normalized[1]),
        float(normalized[2]),
        candidate.topology_id,
    )


def select_task_representative(
    candidates: Sequence[TopologyCandidate],
    profile: TaskProfile,
) -> tuple[TopologyCandidate, ...]:
    """Select zero or one hard-feasible representative without a weighted score."""

    feasible = tuple(candidate for candidate in candidates if _task_feasible(candidate, profile))
    if not feasible:
        return ()

    def key(candidate: TopologyCandidate) -> tuple[float | str, ...]:
        metrics = candidate.strict_metrics
        if metrics is None:
            raise RuntimeError("Task selection requires strict metrics.")
        if profile.preset is TaskPreset.HIGH_ROBUSTNESS:
            return (
                -float(metrics.r1),
                metrics.settling_time,
                metrics.worst_case_error_energy,
                candidate.topology_id,
            )
        if profile.preset is TaskPreset.FAST_SETTLING:
            return (
                metrics.settling_time,
                -float(metrics.r1),
                metrics.worst_case_error_energy,
                candidate.topology_id,
            )
        if profile.preset is TaskPreset.LOW_ENERGY:
            return (
                metrics.worst_case_error_energy,
                -float(metrics.r1),
                metrics.settling_time,
                candidate.topology_id,
            )
        if profile.preset is TaskPreset.LOW_COST:
            return (
                metrics.edge_count,
                -float(metrics.r1),
                metrics.settling_time,
                metrics.worst_case_error_energy,
                candidate.topology_id,
            )
        return _balanced_key(candidate, feasible)

    return (min(feasible, key=key),)


def build_strict_best_found_archive(
    candidates: Sequence[TopologyCandidate],
    *,
    task_profile: TaskProfile,
    budget: EvaluationBudget,
    route: str,
    route_version: str,
) -> LayeredLibraryResult:
    """Label Pareto/near layers within one strictly evaluated candidate cohort."""

    items = tuple(candidates)
    if not items or len({candidate.topology_id for candidate in items}) != len(items):
        raise ValueError("Archive candidates must be non-empty and identity-unique.")
    condition = items[0].condition
    if any(candidate.condition != condition for candidate in items):
        raise ValueError("Archive candidates must share one fixed condition.")
    if any(candidate.strict_metrics is None for candidate in items):
        raise ValueError("Archive labeling requires strict metrics for every candidate.")
    records = tuple(_objective_record(candidate) for candidate in items)
    layers = label_condition_quality_layers(records)
    by_id = {candidate.topology_id: candidate for candidate in items}
    core = tuple(by_id[topology_id] for topology_id in sorted(layers.pareto_core_ids))
    near = tuple(by_id[topology_id] for topology_id in sorted(layers.near_pareto_ids))
    high_quality = core + near
    representatives = select_task_representative(high_quality, task_profile)
    return LayeredLibraryResult(
        condition=condition,
        task_profile=task_profile,
        budget=budget,
        pareto_core_candidates=core,
        near_pareto_candidates=near,
        task_representatives=representatives,
        route=route,
        route_version=route_version,
    )


__all__ = [
    "BEST_FOUND_ARCHIVE_VERSION",
    "build_strict_best_found_archive",
    "select_task_representative",
]
