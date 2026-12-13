"""Materialize compact 4--7 replay truth without copying dominated libraries."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ooda_topology.cross_scale.ground_truth import (
    SIGNATURE_COLUMNS,
    SOURCE_COLUMNS,
    GroundTruthCondition,
    _core_signature_indices,
    _near_mask,
    discover_ground_truth_conditions,
    load_condition_objective_signatures,
)
from ooda_topology.cross_scale.near_pareto import FROZEN_NEAR_PARETO_POLICY
from ooda_topology.cross_scale.replay import (
    CompactReplayTruth,
    ObjectiveBounds,
    ReplayTruthRecord,
)
from ooda_topology.cross_scale.protocol import StrictObjectiveMetrics
from ooda_topology.cross_scale.validation import _write_dataframe_atomic
from ooda_topology.search import sha256_file, write_json_atomic


REPLAY_TRUTH_SCHEMA_VERSION: Final[str] = "compact-replay-truth-schema-1.0.0"
REPLAY_TRUTH_MATERIALIZATION_VERSION: Final[str] = (
    "compact-replay-truth-materialization-1.0.0"
)

HIGH_QUALITY_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "node_count",
    "configuration_id",
    "edge_budget",
    "quality_layer",
    "survival_numerator",
    "survival_denominator",
    "settling_time",
    "worst_case_error_energy",
)

CONDITION_INDEX_COLUMNS: Final[tuple[str, ...]] = (
    "node_count",
    "configuration_id",
    "edge_budget",
    "topology_count",
    "pareto_core_count",
    "near_pareto_count",
    "minimum_r1_loss",
    "minimum_settling_time",
    "minimum_error_energy",
    "maximum_r1_loss",
    "maximum_settling_time",
    "maximum_error_energy",
    "schema_version",
)


@dataclass(frozen=True, slots=True)
class MaterializedConditionTruth:
    high_quality: pd.DataFrame
    condition_index: pd.DataFrame


def _condition_source_with_identity(condition: GroundTruthCondition) -> pd.DataFrame:
    columns = ("topology_id",) + SOURCE_COLUMNS
    if condition.node_count <= 6:
        columns = ("topology_id", "configuration_id", "edge_count") + SOURCE_COLUMNS
    tables = [pq.ParquetFile(path).read(columns=columns) for path in condition.source_files]
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    frame = table.to_pandas()
    if condition.node_count <= 6:
        frame = frame.loc[
            (frame["configuration_id"].astype(str) == condition.configuration_id)
            & (frame["edge_count"].astype(int) == condition.edge_budget)
        ].drop(columns=["configuration_id", "edge_count"])
    if len(frame) != condition.topology_count:
        raise RuntimeError("Replay-truth source row coverage is incomplete.")
    frame = frame.rename(
        columns={
            "single_edge_survive_count": "survival_numerator",
            "single_edge_survival_total": "survival_denominator",
            "settling_time_math_eps_0_02": "settling_time",
        }
    )
    if condition.node_count == 7:
        frame["topology_id"] = frame["topology_id"].map(bytes.hex)
    else:
        frame["topology_id"] = frame["topology_id"].astype(str)
    return frame


def materialize_condition_replay_truth(
    condition: GroundTruthCondition,
) -> MaterializedConditionTruth:
    """Materialize only formal Pareto/near identities for one fixed condition."""

    signatures = load_condition_objective_signatures(condition)
    core_indices = _core_signature_indices(condition, signatures)
    near = _near_mask(
        signatures,
        core_indices,
        maximum_survival_count_regret=(
            FROZEN_NEAR_PARETO_POLICY.maximum_survival_count_regret
        ),
        relative_regret=FROZEN_NEAR_PARETO_POLICY.maximum_settling_relative_regret,
    )
    core = np.zeros(len(signatures), dtype=np.bool_)
    core[core_indices] = True
    labels = signatures.loc[
        core | near,
        list(SIGNATURE_COLUMNS[:-1]),
    ].copy()
    labels["quality_layer"] = np.where(core[core | near], "pareto_core", "near_pareto")
    source = _condition_source_with_identity(condition)
    merge_columns = list(SIGNATURE_COLUMNS[:-1])
    high_quality = source.merge(
        labels,
        on=merge_columns,
        how="inner",
        validate="many_to_one",
    )
    high_quality.insert(1, "node_count", condition.node_count)
    high_quality.insert(2, "configuration_id", condition.configuration_id)
    high_quality.insert(3, "edge_budget", condition.edge_budget)
    high_quality = high_quality.loc[:, list(HIGH_QUALITY_COLUMNS)].sort_values(
        ["quality_layer", "topology_id"],
        kind="stable",
    ).reset_index(drop=True)
    expected_core = int(signatures.loc[core, "topology_multiplicity"].sum())
    expected_near = int(signatures.loc[near, "topology_multiplicity"].sum())
    actual_counts = high_quality.groupby("quality_layer").size().to_dict()
    if actual_counts.get("pareto_core", 0) != expected_core:
        raise RuntimeError("Materialized Pareto identity coverage is incomplete.")
    if actual_counts.get("near_pareto", 0) != expected_near:
        raise RuntimeError("Materialized near-Pareto identity coverage is incomplete.")
    r1_loss = 1.0 - (
        signatures["survival_numerator"] / signatures["survival_denominator"]
    )
    condition_index = pd.DataFrame(
        [
            {
                "node_count": condition.node_count,
                "configuration_id": condition.configuration_id,
                "edge_budget": condition.edge_budget,
                "topology_count": condition.topology_count,
                "pareto_core_count": expected_core,
                "near_pareto_count": expected_near,
                "minimum_r1_loss": float(r1_loss.min()),
                "minimum_settling_time": float(signatures["settling_time"].min()),
                "minimum_error_energy": float(
                    signatures["worst_case_error_energy"].min()
                ),
                "maximum_r1_loss": float(r1_loss.max()),
                "maximum_settling_time": float(signatures["settling_time"].max()),
                "maximum_error_energy": float(
                    signatures["worst_case_error_energy"].max()
                ),
                "schema_version": REPLAY_TRUTH_SCHEMA_VERSION,
            }
        ],
        columns=CONDITION_INDEX_COLUMNS,
    )
    return MaterializedConditionTruth(high_quality, condition_index)


def load_compact_replay_truth(
    high_quality: pd.DataFrame,
    condition_index: pd.DataFrame,
) -> CompactReplayTruth:
    """Build the runtime compact evaluator index from materialized tables."""

    if len(condition_index) != 1:
        raise ValueError("condition_index must contain exactly one condition row.")
    row = condition_index.iloc[0]
    condition_mask = (
        (high_quality["node_count"] == int(row["node_count"]))
        & (high_quality["configuration_id"].astype(str) == str(row["configuration_id"]))
        & (high_quality["edge_budget"] == int(row["edge_budget"]))
    )
    selected = high_quality.loc[condition_mask]

    def record_from_row(item: object) -> ReplayTruthRecord:
        return ReplayTruthRecord(
            topology_id=str(item.topology_id),
            metrics=StrictObjectiveMetrics(
                edge_count=int(item.edge_budget),
                survival_numerator=int(item.survival_numerator),
                survival_denominator=int(item.survival_denominator),
                settling_time=float(item.settling_time),
                worst_case_error_energy=float(item.worst_case_error_energy),
            ),
            quality_layer=str(item.quality_layer),
        )

    records = tuple(record_from_row(item) for item in selected.itertuples(index=False))
    return CompactReplayTruth(
        topology_count=int(row["topology_count"]),
        pareto_core=tuple(record for record in records if record.quality_layer == "pareto_core"),
        near_pareto=tuple(record for record in records if record.quality_layer == "near_pareto"),
        objective_bounds=ObjectiveBounds(
            minimum=(
                float(row["minimum_r1_loss"]),
                float(row["minimum_settling_time"]),
                float(row["minimum_error_energy"]),
            ),
            maximum=(
                float(row["maximum_r1_loss"]),
                float(row["maximum_settling_time"]),
                float(row["maximum_error_energy"]),
            ),
        ),
    )


def all_ground_truth_conditions(project_root: str | Path) -> tuple[GroundTruthCondition, ...]:
    root = Path(project_root).resolve()
    return tuple(
        condition
        for node_count in (4, 5, 6, 7)
        for condition in discover_ground_truth_conditions(root, node_count)
    )


def _read_json_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected one JSON object: {path}")
    return payload


def _verify_manifest(project_root: Path, relative_path: str) -> str:
    path = project_root / relative_path
    manifest = _read_json_object(path)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"Manifest has no artifact mapping: {relative_path}")
    if int(manifest.get("artifact_count", -1)) != len(artifacts):
        raise RuntimeError(f"Manifest artifact count changed: {relative_path}")
    for artifact, expected in artifacts.items():
        artifact_path = project_root / str(artifact)
        if not artifact_path.is_file() or sha256_file(artifact_path) != str(expected):
            raise RuntimeError(f"Manifest artifact mismatch: {artifact}")
    return sha256_file(path)


def _valid_materialization_checkpoint(
    audit_path: Path,
    condition: GroundTruthCondition,
    source_chain: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if not audit_path.is_file():
        return None
    try:
        audit = _read_json_object(audit_path)
        if audit.get("materialization_version") != REPLAY_TRUTH_MATERIALIZATION_VERSION:
            return None
        if audit.get("condition_id") != condition.condition_id:
            return None
        if audit.get("source_chain") != source_chain:
            return None
        high_path = audit_path.parent / str(audit["high_quality_file"])
        index_path = audit_path.parent / str(audit["condition_index_file"])
        if sha256_file(high_path) != str(audit["high_quality_sha256"]):
            return None
        if sha256_file(index_path) != str(audit["condition_index_sha256"]):
            return None
        return pd.read_parquet(high_path), pd.read_parquet(index_path)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def run_replay_truth_materialization(project_root: str | Path) -> dict[str, object]:
    """Checkpoint and seal compact Pareto/near truth for all 574 conditions."""

    root = Path(project_root).resolve()
    source_chain = {
        "step55_protocol_manifest": _verify_manifest(
            root,
            "results/logs/step55_cross_scale_protocol_manifest.json",
        ),
        "step55_near_manifest": _verify_manifest(
            root,
            "results/logs/step55_near_pareto_ground_truth_manifest.json",
        ),
    }
    protocol_audit = _read_json_object(
        root / "results/logs/step55_cross_scale_protocol_audit.json"
    )
    if protocol_audit.get("step55_protocol_freeze_complete") is not True:
        raise RuntimeError("Step55 protocol is not completely frozen.")
    checkpoint_root = (
        root / "data/intermediate/step55_compact_replay_truth_v1/checkpoints"
    )
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    high_frames: list[pd.DataFrame] = []
    index_frames: list[pd.DataFrame] = []
    computed = 0
    resumed = 0
    conditions = all_ground_truth_conditions(root)
    for number, condition in enumerate(conditions, start=1):
        directory = checkpoint_root / condition.condition_id
        directory.mkdir(parents=True, exist_ok=True)
        audit_path = directory / "audit.json"
        restored = _valid_materialization_checkpoint(
            audit_path,
            condition,
            source_chain,
        )
        if restored is None:
            materialized = materialize_condition_replay_truth(condition)
            high_path = directory / "high_quality.parquet"
            index_path = directory / "condition_index.parquet"
            _write_dataframe_atomic(materialized.high_quality, high_path)
            _write_dataframe_atomic(materialized.condition_index, index_path)
            checkpoint_audit = {
                "materialization_version": REPLAY_TRUTH_MATERIALIZATION_VERSION,
                "condition_id": condition.condition_id,
                "source_chain": source_chain,
                "high_quality_file": high_path.name,
                "high_quality_sha256": sha256_file(high_path),
                "condition_index_file": index_path.name,
                "condition_index_sha256": sha256_file(index_path),
                "topology_count": condition.topology_count,
                "high_quality_count": len(materialized.high_quality),
            }
            write_json_atomic(audit_path, checkpoint_audit)
            high_frame = materialized.high_quality
            index_frame = materialized.condition_index
            computed += 1
        else:
            high_frame, index_frame = restored
            resumed += 1
        high_frames.append(high_frame)
        index_frames.append(index_frame)
        if number % 20 == 0 or number == len(conditions):
            print(
                f"Step55 compact replay truth {number}/{len(conditions)} "
                f"computed={computed} resumed={resumed}",
                flush=True,
            )

    high_quality = pd.concat(high_frames, ignore_index=True).sort_values(
        ["node_count", "configuration_id", "edge_budget", "quality_layer", "topology_id"],
        kind="stable",
    ).reset_index(drop=True)
    condition_index = pd.concat(index_frames, ignore_index=True).sort_values(
        ["node_count", "configuration_id", "edge_budget"],
        kind="stable",
    ).reset_index(drop=True)
    if len(condition_index) != 574:
        raise RuntimeError("Compact replay condition coverage is incomplete.")
    if high_quality["topology_id"].duplicated().any():
        raise RuntimeError("Compact replay truth contains duplicate formal identities.")
    summary = pd.read_parquet(
        root / "results/tables/step55_near_pareto_ground_truth_summary.parquet"
    )
    frozen = summary.loc[summary["relative_regret"] == 0.05]
    expected = frozen.set_index(["node_count", "configuration_id", "edge_budget"])[
        ["pareto_core_topology_count", "near_pareto_topology_count"]
    ].sort_index()
    actual = condition_index.set_index(["node_count", "configuration_id", "edge_budget"])[
        ["pareto_core_count", "near_pareto_count"]
    ].sort_index()
    actual.columns = expected.columns
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)

    output_root = root / "data/topology_library/step55_compact_replay_truth_v1"
    high_path = output_root / "high_quality_topologies.parquet"
    index_path = output_root / "condition_index.parquet"
    high_csv_path = root / "results/tables/step55_compact_replay_high_quality.csv"
    index_csv_path = root / "results/tables/step55_compact_replay_conditions.csv"
    for frame, path in (
        (high_quality, high_path),
        (condition_index, index_path),
        (high_quality, high_csv_path),
        (condition_index, index_csv_path),
    ):
        _write_dataframe_atomic(frame, path)
    source_chain_after = {
        "step55_protocol_manifest": sha256_file(
            root / "results/logs/step55_cross_scale_protocol_manifest.json"
        ),
        "step55_near_manifest": sha256_file(
            root / "results/logs/step55_near_pareto_ground_truth_manifest.json"
        ),
    }
    if source_chain != source_chain_after:
        raise RuntimeError("Protected Step55 source chain changed during materialization.")
    audit_path = root / "results/logs/step55_compact_replay_truth_audit.json"
    manifest_path = root / "results/logs/step55_compact_replay_truth_manifest.json"
    audit = {
        "completion_status": "complete",
        "materialization_version": REPLAY_TRUTH_MATERIALIZATION_VERSION,
        "schema_version": REPLAY_TRUTH_SCHEMA_VERSION,
        "condition_count": len(condition_index),
        "high_quality_topology_count": len(high_quality),
        "pareto_core_count": int((high_quality["quality_layer"] == "pareto_core").sum()),
        "near_pareto_count": int((high_quality["quality_layer"] == "near_pareto").sum()),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "full_dominated_library_copied": False,
        "formal_topology_identity_is_full_sha256": True,
        "source_chain_before": source_chain,
        "source_chain_after": source_chain_after,
        "source_chain_unchanged": True,
    }
    write_json_atomic(audit_path, audit)
    artifact_paths = (
        "src/ooda_topology/cross_scale/replay.py",
        "src/ooda_topology/cross_scale/replay_truth.py",
        "scripts/materialize_step55_compact_replay_truth.py",
        "tests/test_cross_scale_replay.py",
        "tests/test_cross_scale_replay_truth.py",
        "data/topology_library/step55_compact_replay_truth_v1/high_quality_topologies.parquet",
        "data/topology_library/step55_compact_replay_truth_v1/condition_index.parquet",
        "results/tables/step55_compact_replay_high_quality.csv",
        "results/tables/step55_compact_replay_conditions.csv",
        "results/logs/step55_compact_replay_truth_audit.json",
    )
    manifest = {
        "manifest_version": "1.0.0",
        "materialization_version": REPLAY_TRUTH_MATERIALIZATION_VERSION,
        "artifact_count": len(artifact_paths),
        "artifacts": {path: sha256_file(root / path) for path in artifact_paths},
        "source_chain_unchanged": True,
    }
    write_json_atomic(manifest_path, manifest)
    return {
        "materialization_version": REPLAY_TRUTH_MATERIALIZATION_VERSION,
        "condition_count": len(condition_index),
        "high_quality_topology_count": len(high_quality),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "audit_path": str(audit_path),
        "manifest_path": str(manifest_path),
    }


__all__ = [
    "CONDITION_INDEX_COLUMNS",
    "HIGH_QUALITY_COLUMNS",
    "REPLAY_TRUTH_SCHEMA_VERSION",
    "REPLAY_TRUTH_MATERIALIZATION_VERSION",
    "MaterializedConditionTruth",
    "all_ground_truth_conditions",
    "load_compact_replay_truth",
    "materialize_condition_replay_truth",
    "run_replay_truth_materialization",
]
