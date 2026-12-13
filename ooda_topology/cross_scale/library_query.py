"""Unified query surface over the sealed Step55 4--9 layered library."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Sequence

import numpy as np
import pandas as pd

from ooda_topology.cross_scale.protocol import TaskPreset, TaskProfile, is_full_sha256


LIBRARY_QUERY_VERSION: Final[str] = "multi-scale-library-query-2.0.0"
QUALITY_LAYERS: Final[tuple[str, ...]] = ("pareto_core", "near_pareto")
UNIFIED_LIBRARY_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step55_unified_4_9_v1/layered_topologies.parquet"
)


def _validate_filters(
    node_count: int | None,
    configuration_id: str | None,
    edge_budget: int | None,
    quality_layers: Sequence[str],
) -> tuple[str, ...]:
    if node_count is not None and node_count not in set(range(4, 10)):
        raise ValueError("Sealed Step55 library query supports node counts 4--9.")
    if configuration_id is not None and not configuration_id.startswith("N"):
        raise ValueError("configuration_id is malformed.")
    if edge_budget is not None and (type(edge_budget) is not int or edge_budget <= 0):
        raise ValueError("edge_budget must be positive when provided.")
    layers = tuple(quality_layers)
    if not layers or len(layers) != len(set(layers)) or not set(layers).issubset(QUALITY_LAYERS):
        raise ValueError("quality_layers must be unique Pareto/near layer names.")
    return layers


def _apply_constraints(frame: pd.DataFrame, profile: TaskProfile) -> pd.DataFrame:
    constraints = profile.constraints
    selected = frame
    if constraints.minimum_r1 is not None:
        selected = selected.loc[
            selected["survival_numerator"].astype(int)
            * constraints.minimum_r1.denominator
            >= constraints.minimum_r1.numerator
            * selected["survival_denominator"].astype(int)
        ]
    if constraints.maximum_settling_time is not None:
        selected = selected.loc[
            selected["settling_time"] <= constraints.maximum_settling_time
        ]
    if constraints.maximum_error_energy is not None:
        selected = selected.loc[
            selected["worst_case_error_energy"] <= constraints.maximum_error_energy
        ]
    if constraints.maximum_edge_count is not None:
        selected = selected.loc[selected["edge_budget"] <= constraints.maximum_edge_count]
    return selected


def _balanced_order(group: pd.DataFrame) -> pd.DataFrame:
    costs = np.column_stack(
        (
            1.0
            - group["survival_numerator"].to_numpy(float)
            / group["survival_denominator"].to_numpy(float),
            group["settling_time"].to_numpy(float),
            group["worst_case_error_energy"].to_numpy(float),
        )
    )
    lower = np.min(costs, axis=0)
    scale = np.max(costs, axis=0) - lower
    scale[scale <= np.finfo(np.float64).eps] = 1.0
    normalized = (costs - lower) / scale
    working = group.copy()
    working["_minimax"] = np.max(normalized, axis=1)
    working["_r"] = normalized[:, 0]
    working["_t"] = normalized[:, 1]
    working["_j"] = normalized[:, 2]
    return working.sort_values(
        ["_minimax", "_r", "_t", "_j", "topology_id"], kind="stable"
    ).drop(columns=["_minimax", "_r", "_t", "_j"])


def _task_order(group: pd.DataFrame, profile: TaskProfile) -> pd.DataFrame:
    working = group.copy()
    working["_r1"] = (
        working["survival_numerator"].astype(float)
        / working["survival_denominator"].astype(float)
    )
    if profile.preset is TaskPreset.HIGH_ROBUSTNESS:
        columns, ascending = (
            ["_r1", "settling_time", "worst_case_error_energy", "topology_id"],
            [False, True, True, True],
        )
    elif profile.preset is TaskPreset.FAST_SETTLING:
        columns, ascending = (
            ["settling_time", "_r1", "worst_case_error_energy", "topology_id"],
            [True, False, True, True],
        )
    elif profile.preset is TaskPreset.LOW_ENERGY:
        columns, ascending = (
            ["worst_case_error_energy", "_r1", "settling_time", "topology_id"],
            [True, False, True, True],
        )
    elif profile.preset is TaskPreset.LOW_COST:
        columns, ascending = (
            ["edge_budget", "_r1", "settling_time", "worst_case_error_energy", "topology_id"],
            [True, False, True, True, True],
        )
    else:
        return _balanced_order(working.drop(columns="_r1"))
    return working.sort_values(columns, ascending=ascending, kind="stable").drop(columns="_r1")


def select_task_representative_ids(
    frame: pd.DataFrame,
    profile: TaskProfile,
) -> tuple[str, ...]:
    """Select at most one feasible representative per fixed ``(n,c,m)``."""

    feasible = _apply_constraints(frame, profile)
    representative_ids: list[str] = []
    for _, group in feasible.groupby(
        ["node_count", "configuration_id", "edge_budget"], sort=True
    ):
        ordered = _task_order(group, profile)
        if not ordered.empty:
            representative_ids.append(str(ordered.iloc[0]["topology_id"]))
    return tuple(representative_ids)


def query_layered_library(
    project_root: str | Path,
    *,
    node_count: int | None = None,
    configuration_id: str | None = None,
    edge_budget: int | None = None,
    quality_layers: Sequence[str] = QUALITY_LAYERS,
    task_profile: TaskProfile | None = None,
    representatives_only: bool = False,
) -> pd.DataFrame:
    """Query strict 4--9 core/near rows and optionally select task representatives.

    The returned ``evidence_scope`` and ``claim_scope`` columns are authoritative:
    node counts 8 and 9 are budget-limited best-found archives, not global Pareto sets.
    """

    layers = _validate_filters(
        node_count,
        configuration_id,
        edge_budget,
        quality_layers,
    )
    if representatives_only and task_profile is None:
        raise ValueError("representatives_only requires a TaskProfile.")
    root = Path(project_root).resolve()
    path = root / UNIFIED_LIBRARY_RELATIVE_PATH
    frame = pd.read_parquet(path)
    mask = frame["quality_layer"].isin(layers)
    if node_count is not None:
        mask &= frame["node_count"].eq(node_count)
    if configuration_id is not None:
        mask &= frame["configuration_id"].astype(str).eq(configuration_id)
    if edge_budget is not None:
        mask &= frame["edge_budget"].eq(edge_budget)
    selected = frame.loc[mask].copy()
    if selected.empty:
        return selected.assign(
            single_edge_failure_retention_R1=pd.Series(dtype=float),
            is_task_representative=pd.Series(dtype=bool),
            query_version=pd.Series(dtype=str),
        )
    if not selected["topology_id"].map(is_full_sha256).all():
        raise RuntimeError("Layered library contains an invalid topology identity.")
    selected["single_edge_failure_retention_R1"] = (
        selected["survival_numerator"].astype(float)
        / selected["survival_denominator"].astype(float)
    )
    selected["is_task_representative"] = False
    if task_profile is not None:
        representative_ids = set(select_task_representative_ids(selected, task_profile))
        selected["is_task_representative"] = selected["topology_id"].isin(
            representative_ids
        )
        if representatives_only:
            selected = selected.loc[selected["is_task_representative"]]
    selected["query_version"] = LIBRARY_QUERY_VERSION
    return selected.sort_values(
        ["node_count", "configuration_id", "edge_budget", "quality_layer", "topology_id"],
        kind="stable",
    ).reset_index(drop=True)


__all__ = [
    "LIBRARY_QUERY_VERSION",
    "QUALITY_LAYERS",
    "UNIFIED_LIBRARY_RELATIVE_PATH",
    "query_layered_library",
    "select_task_representative_ids",
]
