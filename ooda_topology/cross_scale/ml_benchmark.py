"""Checkpointed equal-budget ML-only and fusion replay for Step55."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter, process_time
from typing import Final, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ooda_topology.core import build_configuration_id, iter_ooda_configurations
from ooda_topology.cross_scale.baselines import (
    compute_rule_feature_records,
    generate_candidate_batch,
)
from ooda_topology.cross_scale.ground_truth import (
    GroundTruthCondition,
    discover_ground_truth_conditions,
)
from ooda_topology.cross_scale.ml import (
    RidgeObjectiveModel,
    ml_feature_matrix,
    rank_ml_predictions,
)
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.replay import (
    ReplayEvaluation,
    StrictEvaluatedCandidate,
    evaluate_compact_ranked_replay,
    validate_fair_replay_results,
)
from ooda_topology.cross_scale.strict_lookup import (
    load_condition_compact_truth,
    load_formal_strict_metric_index,
)
from ooda_topology.cross_scale.validation import _write_dataframe_atomic
from ooda_topology.search import sha256_file, write_json_atomic


ML_BENCHMARK_VERSION: Final[str] = "step55-ml-benchmark-1.0.0"
ML_BENCHMARK_METHODS: Final[tuple[str, ...]] = ("ml_only", "fusion")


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


def _budget_checkpoints(strict_budget: int) -> tuple[int, ...]:
    return tuple(
        sorted({value for value in (1, 5, 10, 20, 50, strict_budget) if value <= strict_budget})
    )


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.ptp(left) == 0.0 or np.ptp(right) == 0.0:
        return None
    value = float(spearmanr(left, right).statistic)
    return value if np.isfinite(value) else None


def _prediction_accuracy(
    evaluated: Sequence[StrictEvaluatedCandidate],
    predicted_by_id,
) -> dict[str, float | None]:
    predicted = tuple(predicted_by_id[item.topology_id] for item in evaluated)
    true_r1 = np.asarray([float(item.metrics.r1) for item in evaluated])
    true_log_t = np.log([item.metrics.settling_time for item in evaluated])
    true_log_j = np.log([item.metrics.worst_case_error_energy for item in evaluated])
    predicted_r1 = np.asarray([item.r1 for item in predicted])
    predicted_log_t = np.log([item.settling_time for item in predicted])
    predicted_log_j = np.log([item.worst_case_error_energy for item in predicted])
    result: dict[str, float | None] = {}
    for name, truth, estimate in (
        ("R1", true_r1, predicted_r1),
        ("log_T", true_log_t, predicted_log_t),
        ("log_J", true_log_j, predicted_log_j),
    ):
        residual = estimate - truth
        result[f"prediction_{name}_mae"] = float(np.mean(np.abs(residual)))
        result[f"prediction_{name}_rmse"] = float(np.sqrt(np.mean(np.square(residual))))
        result[f"prediction_{name}_spearman"] = _safe_spearman(truth, estimate)
    return result


def _evaluate_method(
    condition: GenerationCondition,
    *,
    route: str,
    method: str,
    seed: int,
    generation_count: int,
    strict_budget: int,
    model: RidgeObjectiveModel,
    index,
    truth,
) -> tuple[dict[str, object], ReplayEvaluation]:
    wall_start, cpu_start = perf_counter(), process_time()
    batch = generate_candidate_batch(
        condition,
        route=route,
        count=generation_count,
        seed=seed,
    )
    records = compute_rule_feature_records(condition, batch.candidates)
    topology_ids, features = ml_feature_matrix(condition, records)
    predictions = model.predict(features)
    ranking = rank_ml_predictions(topology_ids, predictions)
    evaluated = index.lookup(ranking[:strict_budget])
    evaluation = evaluate_compact_ranked_replay(
        truth,
        evaluated,
        strict_budget=strict_budget,
        budget_checkpoints=_budget_checkpoints(strict_budget),
    )
    prediction_by_id = dict(zip(topology_ids, predictions, strict=True))
    payload = {
        "method": method,
        "status": "complete",
        "generation_candidates": generation_count,
        "ranked_candidates": len(ranking),
        "attempted_candidates": batch.attempted_count,
        "strict_evaluations": strict_budget,
        "wall_seconds": perf_counter() - wall_start,
        "cpu_seconds": process_time() - cpu_start,
        "model_id": model.model_id,
        "generation_route": route,
        "evaluation": asdict(evaluation),
        "prediction_accuracy": _prediction_accuracy(evaluated, prediction_by_id),
    }
    return payload, evaluation


def run_ml_condition_seed(
    project_root: str | Path,
    source: GroundTruthCondition,
    *,
    seed: int,
    model: RidgeObjectiveModel,
    generation_cap: int = 256,
    strict_cap: int = 64,
) -> dict[str, object]:
    """Run ML-only and fusion under one fixed condition/seed contract."""

    if max(model.train_node_counts) >= source.node_count:
        raise ValueError("ML model training scales leak into the evaluation scale.")
    condition = _generation_condition(source)
    generation_count = (
        1
        if source.topology_count == 1
        else min(generation_cap, max(2, (source.topology_count + 1) // 2))
    )
    strict_budget = min(strict_cap, generation_count)
    index = load_formal_strict_metric_index(project_root, condition)
    truth = load_condition_compact_truth(project_root, condition)
    method_specs = (
        ("ml_only", "legal_random"),
        ("fusion", "rule_guided"),
    )
    methods: dict[str, dict[str, object]] = {}
    fair_results: dict[str, ReplayEvaluation] = {}
    for method, route in method_specs:
        payload, evaluation = _evaluate_method(
            condition,
            route=route,
            method=method,
            seed=seed,
            generation_count=generation_count,
            strict_budget=strict_budget,
            model=model,
            index=index,
            truth=truth,
        )
        methods[method] = payload
        fair_results[method] = evaluation
    validate_fair_replay_results(fair_results)
    return {
        "completion_status": "complete",
        "benchmark_version": ML_BENCHMARK_VERSION,
        "condition_id": source.condition_id,
        "node_count": source.node_count,
        "configuration_id": source.configuration_id,
        "edge_budget": source.edge_budget,
        "topology_count": source.topology_count,
        "seed": seed,
        "generation_candidates": generation_count,
        "strict_evaluations": strict_budget,
        "model_id": model.model_id,
        "methods": methods,
        "fair_replay_contract_validated": True,
        "evaluation_scale_labels_used_for_training": False,
        "strict_evaluator_is_final_authority": True,
        "weighted_composite_score_used": False,
    }


def _flatten(payloads: Sequence[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for payload in payloads:
        base = {
            key: payload[key]
            for key in (
                "condition_id",
                "node_count",
                "configuration_id",
                "edge_budget",
                "topology_count",
                "seed",
            )
        }
        methods = payload["methods"]
        for method in ML_BENCHMARK_METHODS:
            method_payload = methods[method]
            summary = {
                **base,
                **{
                    key: method_payload[key]
                    for key in (
                        "method",
                        "status",
                        "generation_candidates",
                        "ranked_candidates",
                        "attempted_candidates",
                        "strict_evaluations",
                        "wall_seconds",
                        "cpu_seconds",
                        "model_id",
                        "generation_route",
                    )
                },
                **method_payload["evaluation"]["final"],
                **method_payload["prediction_accuracy"],
            }
            summary_rows.append(summary)
            for point in method_payload["evaluation"]["budget_curve"]:
                curve_rows.append({**base, "method": method, **point})
    summary_frame = pd.DataFrame(summary_rows).sort_values(
        ["node_count", "configuration_id", "edge_budget", "seed", "method"],
        kind="stable",
    ).reset_index(drop=True)
    curve_frame = pd.DataFrame(curve_rows).sort_values(
        ["node_count", "configuration_id", "edge_budget", "seed", "method", "strict_evaluations"],
        kind="stable",
    ).reset_index(drop=True)
    return summary_frame, curve_frame


def _load_models(root: Path) -> tuple[dict[int, RidgeObjectiveModel], dict[int, Path]]:
    paths = {
        6: root / "results/models/step55_ridge_train_4_5_for_6.json",
        7: root / "results/models/step55_ridge_train_4_5_6_for_7.json",
    }
    models: dict[int, RidgeObjectiveModel] = {}
    for scale, path in paths.items():
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        model = RidgeObjectiveModel.from_payload(payload)
        if model.model_id != payload.get("model_id") or max(model.train_node_counts) >= scale:
            raise RuntimeError("Serialized progressive ML model identity or scale boundary is invalid.")
        models[scale] = model
    return models, paths


def run_ml_benchmark(
    project_root: str | Path,
    *,
    evaluation_scales: Sequence[int] = (6, 7),
    seeds: Sequence[int] = (17, 29, 43),
    generation_cap: int = 256,
    strict_cap: int = 64,
    condition_limit: int | None = None,
    tag: str = "formal_v1",
) -> dict[str, object]:
    """Run or resume the complete equal-budget progressive ML/fusion grid."""

    root = Path(project_root).resolve()
    scales = tuple(evaluation_scales)
    seed_tuple = tuple(seeds)
    if not scales or any(scale not in {6, 7} for scale in scales):
        raise ValueError("ML benchmark evaluation scales must be 6 and/or 7.")
    if len(scales) != len(set(scales)) or not seed_tuple or len(seed_tuple) != len(set(seed_tuple)):
        raise ValueError("Evaluation scales and seeds must be unique and non-empty.")
    if not tag or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in tag):
        raise ValueError("tag contains unsupported characters.")
    suite_path = root / "configs/step55_progressive_benchmark_suite_v1_1.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8-sig"))
    if not set(ML_BENCHMARK_METHODS).issubset(set(suite.get("methods", ()))):
        raise RuntimeError("Frozen suite omits ML-only or fusion.")
    models, model_paths = _load_models(root)
    conditions = tuple(
        condition
        for scale in sorted(scales)
        for condition in discover_ground_truth_conditions(root, scale)
    )
    if condition_limit is not None:
        if type(condition_limit) is not int or condition_limit <= 0:
            raise ValueError("condition_limit must be positive when provided.")
        conditions = conditions[:condition_limit]
    contract = {
        "benchmark_version": ML_BENCHMARK_VERSION,
        "suite_sha256": sha256_file(suite_path),
        "model_ids": {str(scale): models[scale].model_id for scale in scales},
        "generation_cap": generation_cap,
        "strict_cap": strict_cap,
    }
    checkpoint_root = root / f"data/intermediate/step55_ml_benchmark_v1/{tag}"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    payloads: list[dict[str, object]] = []
    computed = 0
    resumed = 0
    failures: list[dict[str, object]] = []
    total = len(conditions) * len(seed_tuple)
    completed = 0
    for condition in conditions:
        for seed in seed_tuple:
            checkpoint_path = checkpoint_root / f"{condition.condition_id}_S{seed}.json"
            restored = None
            if checkpoint_path.is_file():
                candidate = json.loads(checkpoint_path.read_text(encoding="utf-8-sig"))
                if candidate.get("checkpoint_contract") == contract:
                    restored = candidate.get("result")
            if restored is None:
                try:
                    result = run_ml_condition_seed(
                        root,
                        condition,
                        seed=seed,
                        model=models[condition.node_count],
                        generation_cap=generation_cap,
                        strict_cap=strict_cap,
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    result = {
                        "completion_status": "failed",
                        "condition_id": condition.condition_id,
                        "node_count": condition.node_count,
                        "configuration_id": condition.configuration_id,
                        "edge_budget": condition.edge_budget,
                        "topology_count": condition.topology_count,
                        "seed": seed,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    }
                write_json_atomic(
                    checkpoint_path,
                    {"checkpoint_contract": contract, "result": result},
                )
                computed += 1
            else:
                result = restored
                resumed += 1
            if result.get("completion_status") == "complete":
                payloads.append(result)
            else:
                failures.append(result)
            completed += 1
            print(
                f"Step55 ML benchmark {completed}/{total} computed={computed} resumed={resumed}",
                flush=True,
            )
    if failures:
        summary = pd.DataFrame()
        curves = pd.DataFrame()
    else:
        summary, curves = _flatten(payloads)
    table_root = root / "results/tables"
    summary_path = table_root / f"step55_ml_benchmark_{tag}_summary.parquet"
    summary_csv_path = table_root / f"step55_ml_benchmark_{tag}_summary.csv"
    curve_path = table_root / f"step55_ml_benchmark_{tag}_curves.parquet"
    curve_csv_path = table_root / f"step55_ml_benchmark_{tag}_curves.csv"
    for frame, path in (
        (summary, summary_path),
        (summary, summary_csv_path),
        (curves, curve_path),
        (curves, curve_csv_path),
    ):
        _write_dataframe_atomic(frame, path)
    full_grid = (
        scales == (6, 7)
        and seed_tuple == (17, 29, 43)
        and generation_cap == 256
        and strict_cap == 64
        and condition_limit is None
    )
    audit_path = root / f"results/logs/step55_ml_benchmark_{tag}_audit.json"
    manifest_path = root / f"results/logs/step55_ml_benchmark_{tag}_manifest.json"
    audit = {
        "completion_status": "complete_with_failures" if failures else "ml_fusion_complete" if full_grid else "pilot_complete",
        "benchmark_version": ML_BENCHMARK_VERSION,
        "full_ml_fusion_grid_executed": full_grid,
        "condition_count": len(conditions),
        "seed_count": len(seed_tuple),
        "condition_seed_count": total,
        "method_count": len(ML_BENCHMARK_METHODS),
        "summary_row_count": len(summary),
        "curve_row_count": len(curves),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "failed_condition_seed_count": len(failures),
        "model_ids": contract["model_ids"],
        "evaluation_scale_labels_used_for_training": False,
        "strict_evaluator_is_final_authority": True,
        "weighted_composite_score_used": False,
        "all_frozen_suite_methods_executed": False,
    }
    write_json_atomic(audit_path, audit)
    artifacts = (
        "configs/step55_progressive_benchmark_suite_v1_1.json",
        "configs/step55_ml_protocol_v1.json",
        "src/ooda_topology/cross_scale/ml.py",
        "src/ooda_topology/cross_scale/ml_benchmark.py",
        "tests/test_cross_scale_ml_benchmark.py",
        str(summary_path.relative_to(root)).replace("\\", "/"),
        str(summary_csv_path.relative_to(root)).replace("\\", "/"),
        str(curve_path.relative_to(root)).replace("\\", "/"),
        str(curve_csv_path.relative_to(root)).replace("\\", "/"),
        str(audit_path.relative_to(root)).replace("\\", "/"),
        *(str(model_paths[scale].relative_to(root)).replace("\\", "/") for scale in scales),
    )
    manifest = {
        "manifest_version": "1.0.0",
        "benchmark_version": ML_BENCHMARK_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": {path: sha256_file(root / path) for path in artifacts},
        "full_ml_fusion_grid_executed": full_grid,
        "all_frozen_suite_methods_executed": False,
    }
    write_json_atomic(manifest_path, manifest)
    return {**audit, "audit_path": str(audit_path), "manifest_path": str(manifest_path)}


__all__ = [
    "ML_BENCHMARK_METHODS",
    "ML_BENCHMARK_VERSION",
    "run_ml_benchmark",
    "run_ml_condition_seed",
]
