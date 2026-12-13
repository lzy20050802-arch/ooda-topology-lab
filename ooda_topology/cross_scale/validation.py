"""Checkpointed 4--7 ground-truth validation for Step55 quality layers."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Final

import pandas as pd

from ooda_topology.cross_scale.ground_truth import (
    GROUND_TRUTH_ADAPTER_VERSION,
    GROUND_TRUTH_SUMMARY_VERSION,
    GroundTruthCondition,
    discover_ground_truth_conditions,
    load_condition_objective_signatures,
    summarize_sensitivity,
)
from ooda_topology.cross_scale.near_pareto import NEAR_PARETO_POLICY_VERSION
from ooda_topology.search import sha256_file, write_json_atomic


STEP55_NEAR_VALIDATION_VERSION: Final[str] = "step55-near-validation-1.0.0"
SENSITIVITY_REGRETS: Final[tuple[float, ...]] = (0.025, 0.05, 0.10)
EXPECTED_TOPOLOGY_COUNTS: Final[dict[int, int]] = {
    4: 21,
    5: 1_809,
    6: 216_959,
    7: 49_757_347,
}


def _read_json_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected one JSON object: {path}")
    return payload


def _library_manifest_paths(project_root: Path) -> dict[int, Path]:
    result = {
        node_count: (
            project_root
            / "data/topology_library"
            / f"node_count={node_count}"
            / "library_manifest.json"
        )
        for node_count in (4, 5, 6)
    }
    result[7] = project_root / "results/logs/seven_node_formal_library_manifest.json"
    return result


def _verify_formal_master_sources(project_root: Path) -> dict[int, str]:
    """Verify every formal master file used by the validation."""

    manifest_paths = _library_manifest_paths(project_root)
    manifest_hashes = {
        node_count: sha256_file(path)
        for node_count, path in manifest_paths.items()
    }
    for node_count in (4, 5, 6):
        manifest = _read_json_object(manifest_paths[node_count])
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise ValueError("Small-scale library manifest has no files mapping.")
        master = files.get("topology_master_parquet")
        if not isinstance(master, dict):
            raise ValueError("Small-scale library manifest has no master record.")
        relative_path = str(master["path"])
        expected_hash = str(master["sha256"])
        path = manifest_paths[node_count].parent / relative_path
        if sha256_file(path) != expected_hash:
            raise RuntimeError(f"Formal {node_count}-node master hash mismatch.")
        if int(manifest.get("topology_count", -1)) != EXPECTED_TOPOLOGY_COUNTS[node_count]:
            raise RuntimeError(f"Formal {node_count}-node topology count changed.")

    seven_manifest = _read_json_object(manifest_paths[7])
    artifacts = seven_manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Seven-node formal manifest has no artifact list.")
    master_entries = [
        item
        for item in artifacts
        if isinstance(item, dict)
        and "/topology_master/" in str(item.get("relative_path", "")).replace("\\", "/")
        and str(item.get("relative_path", "")).endswith(".parquet")
    ]
    if len(master_entries) != 1_262:
        raise RuntimeError("Seven-node formal master partition count changed.")
    verified_rows = 0
    for item in master_entries:
        relative_path = str(item["relative_path"])
        path = project_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(item["size_bytes"]):
            raise RuntimeError(f"Seven-node master size mismatch: {relative_path}")
        if sha256_file(path) != str(item["sha256"]):
            raise RuntimeError(f"Seven-node master hash mismatch: {relative_path}")
        verified_rows += int(pd.read_parquet(path, columns=[]).shape[0])
    if verified_rows != EXPECTED_TOPOLOGY_COUNTS[7]:
        raise RuntimeError("Seven-node verified master row coverage is incomplete.")
    return manifest_hashes


def _checkpoint_path(checkpoint_root: Path, condition: GroundTruthCondition) -> Path:
    return checkpoint_root / f"{condition.condition_id}.json"


def _valid_checkpoint(
    path: Path,
    condition: GroundTruthCondition,
    source_manifest_sha256: str,
) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        payload = _read_json_object(path)
        if payload.get("validation_version") != STEP55_NEAR_VALIDATION_VERSION:
            return None
        if payload.get("source_manifest_sha256") != source_manifest_sha256:
            return None
        if payload.get("condition_id") != condition.condition_id:
            return None
        if int(payload.get("topology_count", -1)) != condition.topology_count:
            return None
        summaries = payload.get("summaries")
        if not isinstance(summaries, list) or len(summaries) != len(SENSITIVITY_REGRETS):
            return None
        if [float(item["relative_regret"]) for item in summaries] != list(
            SENSITIVITY_REGRETS
        ):
            return None
        return payload
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _write_dataframe_atomic(dataframe: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        if destination.suffix == ".parquet":
            dataframe.to_parquet(temporary_path, index=False, engine="pyarrow")
        elif destination.suffix == ".csv":
            dataframe.to_csv(
                temporary_path,
                index=False,
                encoding="utf-8-sig",
                lineterminator="\n",
            )
        else:
            raise ValueError("Unsupported output table suffix.")
        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _aggregate_scale_rows(rows: pd.DataFrame, relative_regret: float) -> list[dict[str, object]]:
    selected = rows.loc[rows["relative_regret"] == relative_regret]
    output: list[dict[str, object]] = []
    for node_count, group in selected.groupby("node_count", sort=True):
        topology_count = int(group["topology_count"].sum())
        output.append(
            {
                "node_count": int(node_count),
                "relative_regret": relative_regret,
                "condition_count": len(group),
                "topology_count": topology_count,
                "objective_signature_count": int(group["objective_signature_count"].sum()),
                "pareto_core_topology_count": int(
                    group["pareto_core_topology_count"].sum()
                ),
                "near_pareto_topology_count": int(
                    group["near_pareto_topology_count"].sum()
                ),
                "dominated_other_topology_count": int(
                    group["dominated_other_topology_count"].sum()
                ),
                "near_nonempty_condition_count": int(group["near_condition_nonempty"].sum()),
                "near_nonempty_condition_rate": float(group["near_condition_nonempty"].mean()),
                "near_topology_rate": float(
                    group["near_pareto_topology_count"].sum() / topology_count
                ),
            }
        )
    return output


def _validate_summary_table(rows: pd.DataFrame) -> None:
    expected_regrets = set(SENSITIVITY_REGRETS)
    if set(float(value) for value in rows["relative_regret"].unique()) != expected_regrets:
        raise RuntimeError("Sensitivity thresholds are incomplete.")
    for node_count, expected_count in EXPECTED_TOPOLOGY_COUNTS.items():
        for regret in SENSITIVITY_REGRETS:
            group = rows.loc[
                (rows["node_count"] == node_count)
                & (rows["relative_regret"] == regret)
            ]
            if int(group["topology_count"].sum()) != expected_count:
                raise RuntimeError(f"Node {node_count} topology coverage is incomplete.")
            conserved = (
                group["pareto_core_topology_count"]
                + group["near_pareto_topology_count"]
                + group["dominated_other_topology_count"]
            )
            if not (conserved == group["topology_count"]).all():
                raise RuntimeError("Quality-layer topology counts do not conserve coverage.")
    pivot = rows.pivot_table(
        index=["node_count", "configuration_id", "edge_budget"],
        columns="relative_regret",
        values="near_pareto_topology_count",
        aggfunc="first",
    )
    if not (
        (pivot[0.025] <= pivot[0.05]).all()
        and (pivot[0.05] <= pivot[0.10]).all()
    ):
        raise RuntimeError("near-Pareto sensitivity counts are not monotone.")


def run_step55_near_validation(
    project_root: str | Path,
    *,
    checkpoint_root: str | Path | None = None,
) -> dict[str, object]:
    """Validate and seal the frozen near-Pareto definition on all 4--7 truth."""

    root = Path(project_root).resolve()
    checkpoints = (
        Path(checkpoint_root).resolve()
        if checkpoint_root is not None
        else root / "data/intermediate/step55_near_pareto_validation_v1/checkpoints"
    )
    checkpoints.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    source_manifest_hashes_before = _verify_formal_master_sources(root)
    rows: list[dict[str, object]] = []
    computed = 0
    resumed = 0

    all_conditions = tuple(
        condition
        for node_count in (4, 5, 6, 7)
        for condition in discover_ground_truth_conditions(root, node_count)
    )
    for index, condition in enumerate(all_conditions, start=1):
        checkpoint_path = _checkpoint_path(checkpoints, condition)
        checkpoint = _valid_checkpoint(
            checkpoint_path,
            condition,
            source_manifest_hashes_before[condition.node_count],
        )
        if checkpoint is None:
            signatures = load_condition_objective_signatures(condition)
            summaries = summarize_sensitivity(condition, signatures)
            checkpoint = {
                "validation_version": STEP55_NEAR_VALIDATION_VERSION,
                "condition_id": condition.condition_id,
                "node_count": condition.node_count,
                "configuration_id": condition.configuration_id,
                "edge_budget": condition.edge_budget,
                "topology_count": condition.topology_count,
                "objective_signature_count": len(signatures),
                "source_manifest_sha256": source_manifest_hashes_before[
                    condition.node_count
                ],
                "summaries": [summary.to_payload() for summary in summaries],
            }
            write_json_atomic(checkpoint_path, checkpoint)
            computed += 1
        else:
            resumed += 1
        summaries_payload = checkpoint["summaries"]
        if not isinstance(summaries_payload, list):
            raise RuntimeError("Validated checkpoint lost its summary list.")
        rows.extend(dict(item) for item in summaries_payload if isinstance(item, Mapping))
        if index % 20 == 0 or index == len(all_conditions):
            print(
                f"Step55 near validation {index}/{len(all_conditions)} "
                f"computed={computed} resumed={resumed}",
                flush=True,
            )

    table = pd.DataFrame(rows).sort_values(
        ["node_count", "configuration_id", "edge_budget", "relative_regret"],
        kind="stable",
    ).reset_index(drop=True)
    _validate_summary_table(table)
    table_path = root / "results/tables/step55_near_pareto_ground_truth_summary.parquet"
    csv_path = root / "results/tables/step55_near_pareto_ground_truth_summary.csv"
    _write_dataframe_atomic(table, table_path)
    _write_dataframe_atomic(table, csv_path)

    source_manifest_hashes_after = {
        node_count: sha256_file(path)
        for node_count, path in _library_manifest_paths(root).items()
    }
    if source_manifest_hashes_before != source_manifest_hashes_after:
        raise RuntimeError("Formal ground-truth manifests changed during validation.")
    scale_sensitivity = {
        str(regret): _aggregate_scale_rows(table, regret)
        for regret in SENSITIVITY_REGRETS
    }
    audit_path = root / "results/logs/step55_near_pareto_ground_truth_audit.json"
    manifest_path = root / "results/logs/step55_near_pareto_ground_truth_manifest.json"
    audit = {
        "completion_status": "complete",
        "step55_near_pareto_ground_truth_4_7_complete": True,
        "validation_version": STEP55_NEAR_VALIDATION_VERSION,
        "adapter_version": GROUND_TRUTH_ADAPTER_VERSION,
        "summary_version": GROUND_TRUTH_SUMMARY_VERSION,
        "near_pareto_policy_version": NEAR_PARETO_POLICY_VERSION,
        "frozen_relative_regret": 0.05,
        "sensitivity_relative_regrets": list(SENSITIVITY_REGRETS),
        "condition_count": len(all_conditions),
        "checkpoint_count": len(all_conditions),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "topology_counts": EXPECTED_TOPOLOGY_COUNTS,
        "scale_sensitivity": scale_sensitivity,
        "count_conservation_passed": True,
        "sensitivity_monotonicity_passed": True,
        "selection_basis": "one_survival_count_and_five_percent_T_J_vector_regret",
        "selection_tuned_to_maximize_recall": False,
        "uses_weighted_composite_score": False,
        "source_manifest_hashes_before": source_manifest_hashes_before,
        "source_manifest_hashes_after": source_manifest_hashes_after,
        "source_manifests_unchanged": True,
        "formal_ground_truth_master_hashes_verified": True,
        "elapsed_seconds": perf_counter() - started,
    }
    write_json_atomic(audit_path, audit)
    artifact_paths = (
        "src/ooda_topology/cross_scale/ground_truth.py",
        "src/ooda_topology/cross_scale/validation.py",
        "scripts/validate_step55_near_pareto_ground_truth.py",
        "tests/test_cross_scale_ground_truth.py",
        "results/tables/step55_near_pareto_ground_truth_summary.parquet",
        "results/tables/step55_near_pareto_ground_truth_summary.csv",
        "results/logs/step55_near_pareto_ground_truth_audit.json",
    )
    manifest = {
        "manifest_version": "1.0.0",
        "validation_version": STEP55_NEAR_VALIDATION_VERSION,
        "artifact_count": len(artifact_paths),
        "artifacts": {path: sha256_file(root / path) for path in artifact_paths},
        "source_manifests_unchanged": True,
    }
    write_json_atomic(manifest_path, manifest)
    return {
        "validation_version": STEP55_NEAR_VALIDATION_VERSION,
        "condition_count": len(all_conditions),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "table_path": str(table_path),
        "audit_path": str(audit_path),
        "manifest_path": str(manifest_path),
        "elapsed_seconds": audit["elapsed_seconds"],
    }


__all__ = [
    "EXPECTED_TOPOLOGY_COUNTS",
    "SENSITIVITY_REGRETS",
    "STEP55_NEAR_VALIDATION_VERSION",
    "run_step55_near_validation",
]
