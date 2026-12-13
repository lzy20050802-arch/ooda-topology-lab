"""Checkpointed progressive-scale training data and ridge model materialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, Sequence

import numpy as np
import pandas as pd

from ooda_topology.core import build_configuration_id, iter_ooda_configurations
from ooda_topology.cross_scale.baselines import (
    GeneratedStructure,
    compute_rule_feature_records,
    generate_candidate_batch,
)
from ooda_topology.cross_scale.ground_truth import (
    GroundTruthCondition,
    discover_ground_truth_conditions,
)
from ooda_topology.cross_scale.ml import (
    ML_FEATURE_NAMES,
    ML_PROTOCOL_VERSION,
    RidgeObjectiveModel,
    fit_ridge_objective_model,
    ml_feature_matrix,
)
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.strict_lookup import load_formal_strict_metric_index
from ooda_topology.cross_scale.validation import _write_dataframe_atomic
from ooda_topology.search import sha256_file, write_json_atomic


ML_TRAINING_VERSION: Final[str] = "step55-ml-training-1.0.0"
TRAINING_ROUTES: Final[tuple[str, ...]] = ("legal_random", "rule_guided")
TRAINING_SEEDS: Final[tuple[int, ...]] = (101, 211)
TRAINING_CANDIDATE_CAP: Final[int] = 128
PROGRESSIVE_STAGES: Final[dict[int, tuple[int, ...]]] = {
    6: (4, 5),
    7: (4, 5, 6),
}


def _generation_condition(source: GroundTruthCondition) -> GenerationCondition:
    matches = tuple(
        configuration
        for configuration in iter_ooda_configurations(source.node_count)
        if build_configuration_id(configuration) == source.configuration_id
    )
    if len(matches) != 1:
        raise RuntimeError("Formal configuration identity cannot be resolved.")
    return GenerationCondition(
        node_count=source.node_count,
        configuration=matches[0],
        edge_budget=source.edge_budget,
    )


def training_candidate_count(topology_count: int, *, cap: int = TRAINING_CANDIDATE_CAP) -> int:
    """Return the frozen per-route-seed generated training sample count."""

    if type(topology_count) is not int or topology_count <= 0:
        raise ValueError("topology_count must be a positive integer.")
    if type(cap) is not int or cap <= 0:
        raise ValueError("cap must be a positive integer.")
    if topology_count == 1:
        return 1
    return min(cap, max(2, (topology_count + 3) // 4))


def build_training_condition_frame(
    project_root: str | Path,
    source: GroundTruthCondition,
    *,
    routes: Sequence[str] = TRAINING_ROUTES,
    seeds: Sequence[int] = TRAINING_SEEDS,
    candidate_cap: int = TRAINING_CANDIDATE_CAP,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Generate, deduplicate, featurize, and strictly label one training condition."""

    if tuple(routes) != TRAINING_ROUTES:
        raise ValueError("Training routes differ from the frozen ML protocol.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be non-empty and unique.")
    condition = _generation_condition(source)
    count = training_candidate_count(source.topology_count, cap=candidate_cap)
    candidates: dict[str, GeneratedStructure] = {}
    provenance: dict[str, tuple[str, int]] = {}
    attempted_total = 0
    generated_total = 0
    for route in routes:
        for seed in seeds:
            batch = generate_candidate_batch(
                condition,
                route=route,
                count=count,
                seed=int(seed),
            )
            attempted_total += batch.attempted_count
            generated_total += len(batch.candidates)
            for candidate in batch.candidates:
                candidates.setdefault(candidate.topology_id, candidate)
                provenance.setdefault(candidate.topology_id, (route, int(seed)))
    structures = tuple(candidates.values())
    records = compute_rule_feature_records(condition, structures)
    feature_ids, features = ml_feature_matrix(condition, records)
    index = load_formal_strict_metric_index(project_root, condition)
    evaluated = index.lookup(feature_ids)
    if feature_ids != tuple(item.topology_id for item in evaluated):
        raise RuntimeError("Strict training labels changed feature identity order.")
    rows: list[dict[str, object]] = []
    for row_index, (record, strict) in enumerate(zip(records, evaluated, strict=True)):
        route, seed = provenance[record.topology_id]
        metrics = strict.metrics
        row = {
            "topology_id": record.topology_id,
            "node_count": source.node_count,
            "configuration_id": source.configuration_id,
            "edge_budget": source.edge_budget,
            "formal_topology_count": source.topology_count,
            "first_generation_route": route,
            "first_generation_seed": seed,
            "survival_numerator": metrics.survival_numerator,
            "survival_denominator": metrics.survival_denominator,
            "single_edge_failure_retention_R1": float(metrics.r1),
            "strict_settling_time_T_0.02_math": metrics.settling_time,
            "worst_case_error_energy_J_wc": metrics.worst_case_error_energy,
            "target_robustness_loss": 1.0 - float(metrics.r1),
            "target_log_settling": float(np.log(metrics.settling_time)),
            "target_log_energy": float(np.log(metrics.worst_case_error_energy)),
        }
        row.update(
            {
                feature_name: float(features[row_index, feature_index])
                for feature_index, feature_name in enumerate(ML_FEATURE_NAMES)
            }
        )
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values("topology_id", kind="stable").reset_index(drop=True)
    if frame["topology_id"].duplicated().any() or len(frame) > source.topology_count:
        raise RuntimeError("Training condition identities are invalid.")
    audit = {
        "completion_status": "complete",
        "training_version": ML_TRAINING_VERSION,
        "protocol_version": ML_PROTOCOL_VERSION,
        "condition_id": source.condition_id,
        "node_count": source.node_count,
        "topology_count": source.topology_count,
        "candidates_per_route_seed": count,
        "generated_before_deduplication": generated_total,
        "attempted_candidates": attempted_total,
        "unique_training_rows": len(frame),
        "routes": list(routes),
        "seeds": list(seeds),
        "strict_training_labels_used": True,
        "evaluation_scale_labels_used": False,
    }
    return frame, audit


def _calibration_summary(
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, object]:
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 3:
        raise ValueError("Calibration matrices must align on three transformed targets.")
    transformed_names = ("robustness_loss", "log_settling", "log_energy")
    transformed: dict[str, dict[str, float]] = {}
    absolute_error = np.abs(prediction - truth)
    for index, name in enumerate(transformed_names):
        errors = absolute_error[:, index]
        transformed[name] = {
            "mae": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(np.square(prediction[:, index] - truth[:, index])))),
            "median_absolute_error": float(np.median(errors)),
            "absolute_residual_quantile_90": float(np.quantile(errors, 0.9)),
        }
    truth_original = np.column_stack(
        (1.0 - truth[:, 0], np.exp(truth[:, 1]), np.exp(truth[:, 2]))
    )
    prediction_original = np.column_stack(
        (
            np.clip(1.0 - prediction[:, 0], 0.0, 1.0),
            np.exp(np.clip(prediction[:, 1], -50.0, 50.0)),
            np.exp(np.clip(prediction[:, 2], -50.0, 50.0)),
        )
    )
    original: dict[str, dict[str, float]] = {}
    for index, name in enumerate(("R1", "T_0.02_math", "J_wc")):
        errors = np.abs(prediction_original[:, index] - truth_original[:, index])
        original[name] = {
            "mae": float(np.mean(errors)),
            "rmse": float(
                np.sqrt(
                    np.mean(
                        np.square(prediction_original[:, index] - truth_original[:, index])
                    )
                )
            ),
            "median_absolute_error": float(np.median(errors)),
            "absolute_residual_quantile_90": float(np.quantile(errors, 0.9)),
        }
        if index > 0:
            relative = errors / truth_original[:, index]
            original[name]["mean_absolute_relative_error"] = float(np.mean(relative))
            original[name]["median_absolute_relative_error"] = float(np.median(relative))
    return {
        "row_count": len(truth),
        "transformed_targets": transformed,
        "original_objectives": original,
    }


def fit_progressive_model(
    frame: pd.DataFrame,
    *,
    evaluation_node_count: int,
) -> tuple[RidgeObjectiveModel, dict[str, object]]:
    """Calibrate on the preceding scale and refit on every declared train scale."""

    train_scales = PROGRESSIVE_STAGES.get(evaluation_node_count)
    if train_scales is None:
        raise ValueError("evaluation_node_count must be 6 or 7.")
    if set(frame["node_count"].astype(int)) != set(train_scales):
        raise RuntimeError("Training dataset scale coverage differs from the protocol.")
    if int(frame["node_count"].max()) >= evaluation_node_count:
        raise RuntimeError("Evaluation-scale label leakage detected.")
    feature_columns = list(ML_FEATURE_NAMES)
    target_columns = [
        "target_robustness_loss",
        "target_log_settling",
        "target_log_energy",
    ]
    calibration_scale = max(train_scales)
    calibration_fit_scales = train_scales[:-1]
    calibration_train = frame.loc[frame["node_count"].isin(calibration_fit_scales)]
    calibration_validation = frame.loc[frame["node_count"].eq(calibration_scale)]
    calibration_model = fit_ridge_objective_model(
        calibration_train[feature_columns].to_numpy(float),
        calibration_train[target_columns].to_numpy(float),
        train_node_counts=calibration_fit_scales,
    )
    calibration_truth = calibration_validation[target_columns].to_numpy(float)
    calibration_prediction = calibration_model.predict_transformed(
        calibration_validation[feature_columns].to_numpy(float)
    )
    calibration = {
        "fit_node_counts": list(calibration_fit_scales),
        "validation_node_count": calibration_scale,
        "evaluation_node_count": evaluation_node_count,
        **_calibration_summary(calibration_truth, calibration_prediction),
    }
    final_model = fit_ridge_objective_model(
        frame[feature_columns].to_numpy(float),
        frame[target_columns].to_numpy(float),
        train_node_counts=train_scales,
    )
    return final_model, calibration


def materialize_ml_training_and_models(
    project_root: str | Path,
) -> dict[str, object]:
    """Resume all training-condition checkpoints and seal both progressive models."""

    root = Path(project_root).resolve()
    protocol_path = root / "configs/step55_ml_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if protocol.get("protocol_version") != ML_PROTOCOL_VERSION:
        raise RuntimeError("Unexpected frozen ML protocol version.")
    protocol_sha256 = sha256_file(protocol_path)
    checkpoint_root = root / "data/intermediate/step55_ml_training_v1/conditions"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    all_conditions = tuple(
        condition
        for scale in (4, 5, 6)
        for condition in discover_ground_truth_conditions(root, scale)
    )
    contract = {
        "training_version": ML_TRAINING_VERSION,
        "protocol_sha256": protocol_sha256,
        "routes": list(TRAINING_ROUTES),
        "seeds": list(TRAINING_SEEDS),
        "candidate_cap": TRAINING_CANDIDATE_CAP,
    }
    frames_by_scale: dict[int, list[pd.DataFrame]] = {4: [], 5: [], 6: []}
    computed = 0
    resumed = 0
    condition_audits: list[dict[str, object]] = []
    for position, condition in enumerate(all_conditions, start=1):
        table_path = checkpoint_root / f"{condition.condition_id}.parquet"
        audit_path = checkpoint_root / f"{condition.condition_id}.json"
        restored = False
        if table_path.is_file() and audit_path.is_file():
            audit_payload = json.loads(audit_path.read_text(encoding="utf-8-sig"))
            if (
                audit_payload.get("checkpoint_contract") == contract
                and audit_payload.get("result", {}).get("completion_status") == "complete"
                and audit_payload.get("table_sha256") == sha256_file(table_path)
            ):
                frame = pd.read_parquet(table_path)
                condition_audit = audit_payload["result"]
                restored = True
        if not restored:
            frame, condition_audit = build_training_condition_frame(root, condition)
            _write_dataframe_atomic(frame, table_path)
            write_json_atomic(
                audit_path,
                {
                    "checkpoint_contract": contract,
                    "result": condition_audit,
                    "table_sha256": sha256_file(table_path),
                },
            )
            computed += 1
        else:
            resumed += 1
        frames_by_scale[condition.node_count].append(frame)
        condition_audits.append(condition_audit)
        print(
            f"Step55 ML training {position}/{len(all_conditions)} "
            f"computed={computed} resumed={resumed}",
            flush=True,
        )

    library_root = root / "data/topology_library/step55_ml_training_v1"
    library_root.mkdir(parents=True, exist_ok=True)
    model_root = root / "results/models"
    model_root.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    stage_audits: dict[str, object] = {}
    for evaluation_scale, train_scales in PROGRESSIVE_STAGES.items():
        frame = pd.concat(
            [item for scale in train_scales for item in frames_by_scale[scale]],
            ignore_index=True,
        ).sort_values(
            ["node_count", "configuration_id", "edge_budget", "topology_id"],
            kind="stable",
        ).reset_index(drop=True)
        if frame.duplicated(["node_count", "configuration_id", "edge_budget", "topology_id"]).any():
            raise RuntimeError("Progressive ML training dataset has duplicate identities.")
        train_label = "_".join(map(str, train_scales))
        dataset_path = library_root / f"train_{train_label}_for_{evaluation_scale}.parquet"
        _write_dataframe_atomic(frame, dataset_path)
        output_paths.append(dataset_path)
        model, calibration = fit_progressive_model(
            frame,
            evaluation_node_count=evaluation_scale,
        )
        model_path = model_root / f"step55_ridge_train_{train_label}_for_{evaluation_scale}.json"
        model_payload = {
            **model.core_payload(),
            "model_id": model.model_id,
            "evaluation_node_count": evaluation_scale,
            "calibration": calibration,
            "strict_evaluator_is_final_authority": True,
            "candidate_distribution_note": "generated training cohort; not an unbiased full-space sample",
        }
        write_json_atomic(model_path, model_payload)
        output_paths.append(model_path)
        stage_audits[str(evaluation_scale)] = {
            "train_node_counts": list(train_scales),
            "training_row_count": len(frame),
            "model_id": model.model_id,
            "calibration": calibration,
            "evaluation_scale_labels_used": False,
        }

    audit_path = root / "results/logs/step55_ml_training_v1_audit.json"
    manifest_path = root / "results/logs/step55_ml_training_v1_manifest.json"
    audit = {
        "completion_status": "training_complete",
        "training_version": ML_TRAINING_VERSION,
        "protocol_version": ML_PROTOCOL_VERSION,
        "condition_count": len(all_conditions),
        "condition_counts_by_scale": {
            str(scale): sum(condition.node_count == scale for condition in all_conditions)
            for scale in (4, 5, 6)
        },
        "unique_rows_by_scale": {
            str(scale): int(sum(len(frame) for frame in frames_by_scale[scale]))
            for scale in (4, 5, 6)
        },
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "evaluation_scale_labels_used": False,
        "weighted_composite_score_used": False,
        "stages": stage_audits,
    }
    write_json_atomic(audit_path, audit)
    source_paths = (
        root / "configs/step55_ml_protocol_v1.json",
        root / "src/ooda_topology/cross_scale/ml.py",
        root / "src/ooda_topology/cross_scale/ml_training.py",
        root / "scripts/run_step55_ml_training.py",
        root / "tests/test_cross_scale_ml.py",
        root / "tests/test_cross_scale_ml_training.py",
        *output_paths,
        audit_path,
    )
    artifacts = {
        str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
        for path in source_paths
    }
    manifest = {
        "manifest_version": "1.0.0",
        "training_version": ML_TRAINING_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "evaluation_scale_labels_used": False,
        "weighted_composite_score_used": False,
    }
    write_json_atomic(manifest_path, manifest)
    return {**audit, "audit_path": str(audit_path), "manifest_path": str(manifest_path)}


__all__ = [
    "ML_TRAINING_VERSION",
    "PROGRESSIVE_STAGES",
    "TRAINING_CANDIDATE_CAP",
    "TRAINING_ROUTES",
    "TRAINING_SEEDS",
    "build_training_condition_frame",
    "fit_progressive_model",
    "materialize_ml_training_and_models",
    "training_candidate_count",
]
