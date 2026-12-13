"""Read-only 4--7 ground-truth adapters and scalable layer summaries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ooda_topology.analysis import TopologyObjectiveRecord
from ooda_topology.analysis.scalable_pareto import scalable_pareto_topology_ids
from ooda_topology.cross_scale.near_pareto import (
    FROZEN_NEAR_PARETO_POLICY,
    NearParetoPolicy,
)
from ooda_topology.metrics import (
    SETTLING_TIME_ATOL,
    SETTLING_TIME_RTOL,
    WORST_CASE_ERROR_ENERGY_ATOL,
    WORST_CASE_ERROR_ENERGY_RTOL,
)


GROUND_TRUTH_ADAPTER_VERSION: Final[str] = "ground-truth-adapter-1.0.0"
GROUND_TRUTH_SUMMARY_VERSION: Final[str] = "near-pareto-ground-truth-summary-1.0.0"

SOURCE_COLUMNS: Final[tuple[str, ...]] = (
    "single_edge_survive_count",
    "single_edge_survival_total",
    "settling_time_math_eps_0_02",
    "worst_case_error_energy",
)
SIGNATURE_COLUMNS: Final[tuple[str, ...]] = (
    "survival_numerator",
    "survival_denominator",
    "settling_time",
    "worst_case_error_energy",
    "topology_multiplicity",
)

_N7_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"configuration_id=(N7_C\d+)/edge_count=(\d+)"
)


@dataclass(frozen=True, slots=True)
class GroundTruthCondition:
    """One read-only fixed-condition source partition."""

    node_count: int
    configuration_id: str
    edge_budget: int
    topology_count: int
    source_files: tuple[Path, ...]
    library_schema_version: str

    @property
    def condition_id(self) -> str:
        return f"{self.configuration_id}_M{self.edge_budget:03d}"


@dataclass(frozen=True, slots=True)
class ConditionLayerSummary:
    """Weighted topology/signature counts for one fixed ground-truth condition."""

    node_count: int
    configuration_id: str
    edge_budget: int
    topology_count: int
    objective_signature_count: int
    pareto_core_topology_count: int
    pareto_core_signature_count: int
    near_pareto_topology_count: int
    near_pareto_signature_count: int
    dominated_other_topology_count: int
    dominated_other_signature_count: int
    near_condition_nonempty: bool
    relative_regret: float
    maximum_survival_count_regret: int
    adapter_version: str = GROUND_TRUTH_ADAPTER_VERSION
    summary_version: str = GROUND_TRUTH_SUMMARY_VERSION

    def to_payload(self) -> dict[str, object]:
        return {
            field: getattr(self, field)
            for field in self.__dataclass_fields__
        }


def _validate_node_count(node_count: int) -> None:
    if type(node_count) is not int or node_count not in {4, 5, 6, 7}:
        raise ValueError("Ground-truth adapter supports exactly node counts 4--7.")


def discover_ground_truth_conditions(
    project_root: str | Path,
    node_count: int,
) -> tuple[GroundTruthCondition, ...]:
    """Discover fixed ``(n, config, m)`` sources without changing formal data."""

    _validate_node_count(node_count)
    root = Path(project_root).resolve()
    library_root = root / "data/topology_library" / f"node_count={node_count}"
    if node_count <= 6:
        path = library_root / "topology_master.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        table = pq.ParquetFile(path).read(columns=["configuration_id", "edge_count"])
        frame = table.to_pandas()
        counts = (
            frame.groupby(["configuration_id", "edge_count"], sort=True)
            .size()
            .rename("topology_count")
        )
        return tuple(
            GroundTruthCondition(
                node_count=node_count,
                configuration_id=str(configuration_id),
                edge_budget=int(edge_budget),
                topology_count=int(topology_count),
                source_files=(path,),
                library_schema_version="1.2.0",
            )
            for (configuration_id, edge_budget), topology_count in counts.items()
        )

    master_root = library_root / "topology_master"
    grouped_files: dict[tuple[str, int], list[Path]] = {}
    grouped_counts: dict[tuple[str, int], int] = {}
    for path in sorted(master_root.rglob("*.parquet")):
        match = _N7_PATH_PATTERN.search(path.as_posix())
        if match is None:
            raise RuntimeError(f"Unexpected seven-node partition path: {path}")
        key = (match.group(1), int(match.group(2)))
        grouped_files.setdefault(key, []).append(path)
        grouped_counts[key] = grouped_counts.get(key, 0) + int(
            pq.ParquetFile(path).metadata.num_rows
        )
    if not grouped_files:
        raise RuntimeError("Seven-node formal topology master is empty.")
    return tuple(
        GroundTruthCondition(
            node_count=7,
            configuration_id=key[0],
            edge_budget=key[1],
            topology_count=grouped_counts[key],
            source_files=tuple(grouped_files[key]),
            library_schema_version="2.0.0",
        )
        for key in sorted(grouped_files)
    )


def _source_frame(condition: GroundTruthCondition) -> pd.DataFrame:
    tables: list[pa.Table] = []
    for path in condition.source_files:
        table = pq.ParquetFile(path).read(
            columns=(
                ("configuration_id", "edge_count") + SOURCE_COLUMNS
                if condition.node_count <= 6
                else SOURCE_COLUMNS
            )
        )
        tables.append(table)
    combined = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    frame = combined.to_pandas()
    if condition.node_count <= 6:
        frame = frame.loc[
            (frame["configuration_id"].astype(str) == condition.configuration_id)
            & (frame["edge_count"].astype(int) == condition.edge_budget),
            list(SOURCE_COLUMNS),
        ]
    if len(frame) != condition.topology_count:
        raise RuntimeError("Ground-truth condition row count does not match discovery.")
    if frame.isna().any().any():
        raise RuntimeError("Formal ground-truth objectives contain missing values.")
    return frame


def load_condition_objective_signatures(
    condition: GroundTruthCondition,
) -> pd.DataFrame:
    """Collapse exact duplicate objective tuples while retaining multiplicity."""

    frame = _source_frame(condition).rename(
        columns={
            "single_edge_survive_count": "survival_numerator",
            "single_edge_survival_total": "survival_denominator",
            "settling_time_math_eps_0_02": "settling_time",
        }
    )
    grouped = (
        frame.groupby(
            [
                "survival_numerator",
                "survival_denominator",
                "settling_time",
                "worst_case_error_energy",
            ],
            sort=True,
            dropna=False,
        )
        .size()
        .rename("topology_multiplicity")
        .reset_index()
    )
    grouped = grouped.astype(
        {
            "survival_numerator": "int64",
            "survival_denominator": "int64",
            "settling_time": "float64",
            "worst_case_error_energy": "float64",
            "topology_multiplicity": "int64",
        }
    )
    if tuple(grouped.columns) != SIGNATURE_COLUMNS:
        raise RuntimeError("Unexpected objective-signature schema.")
    if not (grouped["survival_denominator"] == condition.edge_budget).all():
        raise RuntimeError("Formal R1 denominator does not match fixed edge budget.")
    if int(grouped["topology_multiplicity"].sum()) != condition.topology_count:
        raise RuntimeError("Objective-signature multiplicities are incomplete.")
    return grouped


def _signature_records(
    condition: GroundTruthCondition,
    signatures: pd.DataFrame,
) -> tuple[TopologyObjectiveRecord, ...]:
    return tuple(
        TopologyObjectiveRecord(
            topology_id=f"{index + 1:064x}",
            readable_id=f"{condition.condition_id}_S{index + 1:08d}",
            node_count=condition.node_count,
            configuration_id=condition.configuration_id,
            edge_count=condition.edge_budget,
            survival_numerator=int(row.survival_numerator),
            survival_denominator=int(row.survival_denominator),
            settling_time=float(row.settling_time),
            worst_case_error_energy=float(row.worst_case_error_energy),
        )
        for index, row in enumerate(signatures.itertuples(index=False))
    )


def _no_worse_minimized(
    witness: float,
    candidates: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[np.ndarray, np.ndarray]:
    tolerance = atol + rtol * np.maximum(abs(witness), np.abs(candidates))
    tied = np.abs(witness - candidates) <= tolerance
    return (witness < candidates) | tied, (witness < candidates) & ~tied


def _near_mask(
    signatures: pd.DataFrame,
    core_indices: np.ndarray,
    *,
    maximum_survival_count_regret: int,
    relative_regret: float,
) -> np.ndarray:
    survive = signatures["survival_numerator"].to_numpy(dtype=np.int64, copy=False)
    settling = signatures["settling_time"].to_numpy(dtype=np.float64, copy=False)
    energy = signatures["worst_case_error_energy"].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    near = np.zeros(len(signatures), dtype=np.bool_)
    for core_index in core_indices:
        core_survive = int(survive[core_index])
        core_settling = float(settling[core_index])
        core_energy = float(energy[core_index])
        settling_no_worse, settling_strict = _no_worse_minimized(
            core_settling,
            settling,
            atol=SETTLING_TIME_ATOL,
            rtol=SETTLING_TIME_RTOL,
        )
        energy_no_worse, energy_strict = _no_worse_minimized(
            core_energy,
            energy,
            atol=WORST_CASE_ERROR_ENERGY_ATOL,
            rtol=WORST_CASE_ERROR_ENERGY_RTOL,
        )
        robustness_no_worse = core_survive >= survive
        robustness_strict = core_survive > survive
        dominated = (
            robustness_no_worse
            & settling_no_worse
            & energy_no_worse
            & (robustness_strict | settling_strict | energy_strict)
        )
        within_regret = (
            (core_survive - survive <= maximum_survival_count_regret)
            & (settling <= core_settling * (1.0 + relative_regret) + SETTLING_TIME_ATOL)
            & (energy <= core_energy * (1.0 + relative_regret) + WORST_CASE_ERROR_ENERGY_ATOL)
        )
        near |= dominated & within_regret
    near[core_indices] = False
    return near


def summarize_condition_quality_layers(
    condition: GroundTruthCondition,
    signatures: pd.DataFrame,
    *,
    policy: NearParetoPolicy = FROZEN_NEAR_PARETO_POLICY,
    relative_regret: float | None = None,
) -> ConditionLayerSummary:
    """Compute exact core and vector-regret near layers over unique signatures."""

    if tuple(signatures.columns) != SIGNATURE_COLUMNS:
        raise ValueError("Unexpected objective-signature input schema.")
    regret = (
        policy.maximum_settling_relative_regret
        if relative_regret is None
        else float(relative_regret)
    )
    if not np.isfinite(regret) or regret < 0.0:
        raise ValueError("relative_regret must be finite and non-negative.")
    core_indices = _core_signature_indices(condition, signatures)
    return _summary_from_core_indices(
        condition,
        signatures,
        core_indices,
        policy=policy,
        relative_regret=regret,
    )


def _core_signature_indices(
    condition: GroundTruthCondition,
    signatures: pd.DataFrame,
) -> np.ndarray:
    records = _signature_records(condition, signatures)
    pareto_result = scalable_pareto_topology_ids(records)
    return np.asarray(
        sorted(int(topology_id, 16) - 1 for topology_id in pareto_result.topology_ids),
        dtype=np.int64,
    )


def _summary_from_core_indices(
    condition: GroundTruthCondition,
    signatures: pd.DataFrame,
    core_indices: np.ndarray,
    *,
    policy: NearParetoPolicy,
    relative_regret: float,
) -> ConditionLayerSummary:
    near = _near_mask(
        signatures,
        core_indices,
        maximum_survival_count_regret=policy.maximum_survival_count_regret,
        relative_regret=relative_regret,
    )
    core = np.zeros(len(signatures), dtype=np.bool_)
    core[core_indices] = True
    multiplicities = signatures["topology_multiplicity"].to_numpy(
        dtype=np.int64,
        copy=False,
    )
    core_topology_count = int(multiplicities[core].sum())
    near_topology_count = int(multiplicities[near].sum())
    other_topology_count = condition.topology_count - core_topology_count - near_topology_count
    return ConditionLayerSummary(
        node_count=condition.node_count,
        configuration_id=condition.configuration_id,
        edge_budget=condition.edge_budget,
        topology_count=condition.topology_count,
        objective_signature_count=len(signatures),
        pareto_core_topology_count=core_topology_count,
        pareto_core_signature_count=int(core.sum()),
        near_pareto_topology_count=near_topology_count,
        near_pareto_signature_count=int(near.sum()),
        dominated_other_topology_count=other_topology_count,
        dominated_other_signature_count=int((~core & ~near).sum()),
        near_condition_nonempty=bool(near.any()),
        relative_regret=relative_regret,
        maximum_survival_count_regret=policy.maximum_survival_count_regret,
    )


def summarize_sensitivity(
    condition: GroundTruthCondition,
    signatures: pd.DataFrame,
    relative_regrets: Iterable[float] = (0.025, 0.05, 0.10),
) -> tuple[ConditionLayerSummary, ...]:
    """Evaluate predeclared thresholds without changing the frozen 5% policy."""

    regrets = tuple(float(value) for value in relative_regrets)
    if not regrets or len(regrets) != len(set(regrets)):
        raise ValueError("relative_regrets must be non-empty and unique.")
    if tuple(signatures.columns) != SIGNATURE_COLUMNS:
        raise ValueError("Unexpected objective-signature input schema.")
    if any(not np.isfinite(regret) or regret < 0.0 for regret in regrets):
        raise ValueError("relative_regrets must be finite and non-negative.")
    core_indices = _core_signature_indices(condition, signatures)
    return tuple(
        _summary_from_core_indices(
            condition,
            signatures,
            core_indices,
            policy=FROZEN_NEAR_PARETO_POLICY,
            relative_regret=regret,
        )
        for regret in regrets
    )


__all__ = [
    "GROUND_TRUTH_ADAPTER_VERSION",
    "GROUND_TRUTH_SUMMARY_VERSION",
    "SIGNATURE_COLUMNS",
    "ConditionLayerSummary",
    "GroundTruthCondition",
    "discover_ground_truth_conditions",
    "load_condition_objective_signatures",
    "summarize_condition_quality_layers",
    "summarize_sensitivity",
]
