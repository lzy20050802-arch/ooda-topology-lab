"""Step58 training, replay, candidate generation, and formal sealing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import exp
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Final, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ooda_topology.core import OODAConfiguration, build_configuration_id, generate_allowed_edges
from ooda_topology.cross_scale.baselines import (
    GeneratedStructure,
    compute_rule_feature_records,
    generate_candidate_batch,
    rank_rule_only,
)
from ooda_topology.cross_scale.protocol import (
    GenerationCondition,
    PredictedObjectiveMetrics,
    TaskPreset,
    TaskProfile,
)
from ooda_topology.cross_scale.validation import _write_dataframe_atomic
from ooda_topology.predictor_v2.data import (
    BASELINE_FEATURE_NAMES,
    EXTENDED_FEATURE_NAMES,
    TARGET_COLUMNS,
    load_step57_frames,
    scale_balanced_population_weights,
)
from ooda_topology.predictor_v2.model import PredictorV2Model, fit_predictor_v2
from ooda_topology.predictor_v2.ranking import (
    deterministic_identity_rank,
    interleave_unique,
    nondominated_fronts,
    objective_round_robin_rank,
    pareto_crowding_rank,
)
from ooda_topology.property_discovery.graph_features import (
    compute_scalar_topology_features,
)
from ooda_topology.search import sha256_file, write_json_atomic


PIPELINE_VERSION: Final[str] = "step58-predictor-v2-pipeline-1.0.0"
PROTOCOL_VERSION: Final[str] = "step58-predictor-v2-protocol-1.0.0"
SCHEMA_VERSION: Final[str] = "step58-predictor-v2-schema-1.0.0"


@dataclass(frozen=True, slots=True)
class PredictedCandidate:
    topology_id: str
    canonical_edges: tuple[tuple[str, str], ...]
    source_routes: tuple[str, ...]
    explanation_tags: tuple[str, ...]
    predicted_metrics: PredictedObjectiveMetrics
    prediction_intervals: tuple[tuple[float, float], ...]
    predicted_pareto_layer: int
    quality_tier: str
    rule_rank: int
    ml_rank: int
    fusion_rank: int
    task_rank: int


@dataclass(frozen=True, slots=True)
class PredictedCandidateSet:
    condition: GenerationCondition
    task_profile: TaskProfile
    model_id: str
    candidates: tuple[PredictedCandidate, ...]
    strict_evaluation_queue: tuple[str, ...]
    claim_scope: str = "prediction_and_screening_only_until_strict_evaluation"
    schema_version: str = SCHEMA_VERSION


def _feature_values(
    condition: GenerationCondition,
    candidate: GeneratedStructure,
    feature_names: Sequence[str],
) -> np.ndarray:
    scalar = compute_scalar_topology_features(
        condition.configuration, candidate.canonical_edges
    )
    node_count = condition.node_count
    allowed_count = len(generate_allowed_edges(condition.configuration))
    values: dict[str, float] = {
        key: float(value) for key, value in scalar.items()
    }
    values.update(
        {
            "node_count": float(node_count),
            "observe_fraction": condition.configuration.observe / node_count,
            "orient_fraction": condition.configuration.orient / node_count,
            "decide_fraction": condition.configuration.decide / node_count,
            "act_fraction": condition.configuration.act / node_count,
            "edge_budget_per_follower": condition.edge_budget / (node_count - 1),
            "edge_density_allowed": condition.edge_budget / allowed_count,
        }
    )
    missing = [name for name in feature_names if name not in values]
    if missing:
        raise RuntimeError(f"Candidate feature extraction is incomplete: {missing}")
    return np.asarray([values[name] for name in feature_names], dtype=np.float64)


def _prediction_intervals(
    prediction: PredictedObjectiveMetrics,
    transformed_q90: Sequence[float],
) -> tuple[tuple[float, float], ...]:
    q_r, q_t, q_j = map(float, transformed_q90)
    robustness_loss = 1.0 - prediction.r1
    r1_interval = (
        float(np.clip(1.0 - (robustness_loss + q_r), 0.0, 1.0)),
        float(np.clip(1.0 - (robustness_loss - q_r), 0.0, 1.0)),
    )
    return (
        r1_interval,
        (
            float(prediction.settling_time * exp(-q_t)),
            float(prediction.settling_time * exp(q_t)),
        ),
        (
            float(prediction.worst_case_error_energy * exp(-q_j)),
            float(prediction.worst_case_error_energy * exp(q_j)),
        ),
    )


def _task_rank(
    ids: Sequence[str],
    prediction_by_id: Mapping[str, PredictedObjectiveMetrics],
    base_rank: Sequence[str],
    profile: TaskProfile,
) -> tuple[str, ...]:
    preset = profile.preset
    if preset in {TaskPreset.BALANCED, TaskPreset.LOW_COST}:
        return tuple(base_rank)

    def key(topology_id: str) -> tuple[float | str, ...]:
        item = prediction_by_id[topology_id]
        if preset == TaskPreset.HIGH_ROBUSTNESS:
            return (-item.r1, item.settling_time, item.worst_case_error_energy, topology_id)
        if preset == TaskPreset.FAST_SETTLING:
            return (item.settling_time, -item.r1, item.worst_case_error_energy, topology_id)
        if preset == TaskPreset.LOW_ENERGY:
            return (item.worst_case_error_energy, -item.r1, item.settling_time, topology_id)
        raise RuntimeError("Unknown task preset.")

    return tuple(sorted(ids, key=key))


def generate_candidates(
    node_count: int,
    ooda_configuration: OODAConfiguration,
    edge_budget: int,
    task_profile: TaskProfile | None = None,
    *,
    model: PredictorV2Model,
    candidate_count_per_route: int = 64,
    strict_queue_size: int = 16,
    seed: int = 0,
) -> PredictedCandidateSet:
    """Generate, predict, and rank a fixed condition without reading true targets."""

    condition = GenerationCondition(node_count, ooda_configuration, edge_budget)
    profile = task_profile or TaskProfile()
    if candidate_count_per_route <= 0 or strict_queue_size <= 0:
        raise ValueError("Candidate and strict queue budgets must be positive.")
    by_id: dict[str, GeneratedStructure] = {}
    routes_by_id: dict[str, list[str]] = {}
    for route_index, route in enumerate(("legal_random", "rule_guided")):
        batch = generate_candidate_batch(
            condition,
            route=route,
            count=candidate_count_per_route,
            seed=seed + route_index,
        )
        for candidate in batch.candidates:
            by_id.setdefault(candidate.topology_id, candidate)
            routes_by_id.setdefault(candidate.topology_id, []).append(route)
    structures = tuple(by_id[topology_id] for topology_id in sorted(by_id))
    features = np.vstack(
        [_feature_values(condition, candidate, model.feature_names) for candidate in structures]
    )
    predictions = model.predict(features)
    ids = tuple(candidate.topology_id for candidate in structures)
    prediction_by_id = dict(zip(ids, predictions, strict=True))
    costs = np.asarray(
        [
            (1.0 - item.r1, item.settling_time, item.worst_case_error_energy)
            for item in predictions
        ],
        dtype=np.float64,
    )
    ml_rank, pareto_layers = pareto_crowding_rank(ids, costs)
    feature_records = compute_rule_feature_records(condition, structures)
    rule_rank = rank_rule_only(feature_records)
    fusion_rank = interleave_unique(rule_rank, ml_rank)
    task_rank = _task_rank(ids, prediction_by_id, fusion_rank, profile)
    rule_position = {value: index + 1 for index, value in enumerate(rule_rank)}
    ml_position = {value: index + 1 for index, value in enumerate(ml_rank)}
    fusion_position = {value: index + 1 for index, value in enumerate(fusion_rank)}
    task_position = {value: index + 1 for index, value in enumerate(task_rank)}
    output = tuple(
        PredictedCandidate(
            topology_id=candidate.topology_id,
            canonical_edges=candidate.canonical_edges,
            source_routes=tuple(sorted(set(routes_by_id[candidate.topology_id]))),
            explanation_tags=candidate.explanation_tags,
            predicted_metrics=prediction_by_id[candidate.topology_id],
            prediction_intervals=_prediction_intervals(
                prediction_by_id[candidate.topology_id], model.residual_q90
            ),
            predicted_pareto_layer=pareto_layers[candidate.topology_id],
            quality_tier=(
                "predicted_pareto_core"
                if pareto_layers[candidate.topology_id] == 0
                else "predicted_near_pareto"
                if pareto_layers[candidate.topology_id] == 1
                else "predicted_candidate"
            ),
            rule_rank=rule_position[candidate.topology_id],
            ml_rank=ml_position[candidate.topology_id],
            fusion_rank=fusion_position[candidate.topology_id],
            task_rank=task_position[candidate.topology_id],
        )
        for candidate in structures
    )
    return PredictedCandidateSet(
        condition=condition,
        task_profile=profile,
        model_id=model.model_id,
        candidates=output,
        strict_evaluation_queue=tuple(task_rank[: min(strict_queue_size, len(task_rank))]),
    )


def _fit_model(
    frame: pd.DataFrame, feature_names: tuple[str, ...], *, alpha: float
) -> PredictorV2Model:
    return fit_predictor_v2(
        frame.loc[:, feature_names].to_numpy(float),
        frame.loc[:, TARGET_COLUMNS].to_numpy(float),
        feature_names=feature_names,
        train_node_counts=tuple(sorted(set(frame["node_count"].astype(int)))),
        sample_weight=scale_balanced_population_weights(frame),
        alpha=alpha,
    )


def _regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    residual = prediction - truth
    original_truth = np.column_stack(
        (1.0 - truth[:, 0], np.exp(truth[:, 1]), np.exp(truth[:, 2]))
    )
    original_prediction = np.column_stack(
        (
            np.clip(1.0 - prediction[:, 0], 0.0, 1.0),
            np.exp(np.clip(prediction[:, 1], -50.0, 50.0)),
            np.exp(np.clip(prediction[:, 2], -50.0, 50.0)),
        )
    )
    names = ("R1", "T_0.02_math", "J_wc")
    metrics: dict[str, object] = {}
    for index, name in enumerate(names):
        transformed_error = residual[:, index]
        original_error = original_prediction[:, index] - original_truth[:, index]
        statistic = spearmanr(
            original_prediction[:, index], original_truth[:, index]
        ).statistic
        metrics[name] = {
            "transformed_mae": float(np.mean(np.abs(transformed_error))),
            "transformed_rmse": float(np.sqrt(np.mean(np.square(transformed_error)))),
            "original_mae": float(np.mean(np.abs(original_error))),
            "original_rmse": float(np.sqrt(np.mean(np.square(original_error)))),
            "spearman": None if not np.isfinite(statistic) else float(statistic),
        }
    return metrics


def _rule_table_rank(part: pd.DataFrame) -> tuple[str, ...]:
    selectors = (
        ("grounded_inverse_frobenius_per_sqrt_follower", True),
        ("grounded_condition_number_2", True),
        ("grounded_symmetric_part_eigen_min", False),
        ("grounded_singular_min", False),
        ("root_distance_max_normalized", True),
    )
    ids = tuple(part["topology_id"].astype(str))
    queues = []
    for column, minimize in selectors:
        values = part[column].to_numpy(float)
        queues.append(
            sorted(
                range(len(part)),
                key=lambda index: (
                    values[index] if minimize else -values[index], ids[index]
                ),
            )
        )
    seen: set[str] = set()
    ranked: list[str] = []
    positions = [0] * len(queues)
    while len(ranked) < len(ids):
        for queue_index, queue in enumerate(queues):
            while positions[queue_index] < len(queue):
                topology_id = ids[queue[positions[queue_index]]]
                positions[queue_index] += 1
                if topology_id not in seen:
                    seen.add(topology_id)
                    ranked.append(topology_id)
                    break
    return tuple(ranked)


def _strict_nondominated_count(part: pd.DataFrame, selected: Sequence[str]) -> int:
    chosen = part.set_index("topology_id").loc[list(selected)]
    values = chosen.loc[:, TARGET_COLUMNS].to_numpy(float)
    return len(nondominated_fronts(values)[0])


def _screening_rows(
    frame: pd.DataFrame,
    baseline_prediction: np.ndarray,
    extended_prediction: np.ndarray,
    *,
    dataset_scope: str,
    seed: int,
) -> list[dict[str, object]]:
    work = frame.copy()
    for index in range(3):
        work[f"_base_{index}"] = baseline_prediction[:, index]
        work[f"_ext_{index}"] = extended_prediction[:, index]
    rows: list[dict[str, object]] = []
    group_columns = ["node_count", "configuration_id", "edge_budget"]
    for keys, part in work.groupby(group_columns, sort=True, observed=True):
        ids = tuple(part["topology_id"].astype(str))
        base_costs = part.loc[:, ["_base_0", "_base_1", "_base_2"]].to_numpy(float)
        ext_costs = part.loc[:, ["_ext_0", "_ext_1", "_ext_2"]].to_numpy(float)
        rule_rank = _rule_table_rank(part)
        rankings = {
            "legal_random": deterministic_identity_rank(ids, seed=seed),
            "rule_only": rule_rank,
            "baseline_17_ml": objective_round_robin_rank(ids, base_costs),
            "extended_ml": objective_round_robin_rank(ids, ext_costs),
        }
        rankings["fusion"] = interleave_unique(rule_rank, rankings["extended_ml"])
        high_quality = dict(
            zip(ids, part["is_high_quality_target"].astype(bool), strict=True)
        )
        pareto = dict(zip(ids, part["is_configuration_pareto"].astype(bool), strict=True))
        truth_pareto_count = sum(pareto.values())
        for method, ranking in rankings.items():
            budget = min(32, len(ranking))
            selected = ranking[:budget]
            selected_part = part.set_index("topology_id").loc[list(selected)]
            rows.append(
                {
                    "dataset_scope": dataset_scope,
                    "node_count": int(keys[0]),
                    "configuration_id": str(keys[1]),
                    "edge_budget": int(keys[2]),
                    "condition_candidate_count": len(part),
                    "method": method,
                    "strict_budget": budget,
                    "high_quality_hits": sum(high_quality[value] for value in selected),
                    "high_quality_precision": float(
                        sum(high_quality[value] for value in selected) / budget
                    ),
                    "pareto_hits": sum(pareto[value] for value in selected),
                    "candidate_cohort_pareto_recall": (
                        None
                        if truth_pareto_count == 0
                        else float(sum(pareto[value] for value in selected) / truth_pareto_count)
                    ),
                    "strict_selected_nondominated_count": _strict_nondominated_count(
                        part, selected
                    ),
                    "strict_best_R1": float(
                        1.0 - selected_part["target_robustness_loss"].min()
                    ),
                    "strict_best_T_0.02_math": float(
                        np.exp(selected_part["target_log_settling"].min())
                    ),
                    "strict_best_J_wc": float(
                        np.exp(selected_part["target_log_energy"].min())
                    ),
                }
            )
    return rows


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", delete=False, dir=path.parent
    ) as handle:
        temporary = Path(handle.name)
        frame.to_csv(handle, index=False)
    temporary.replace(path)


def _candidate_frame(result: PredictedCandidateSet) -> pd.DataFrame:
    queue = set(result.strict_evaluation_queue)
    rows = []
    for item in result.candidates:
        rows.append(
            {
                "topology_id": item.topology_id,
                "node_count": result.condition.node_count,
                "configuration_id": result.condition.configuration_id,
                "configuration_tuple": ",".join(
                    map(str, result.condition.configuration.configuration_tuple)
                ),
                "edge_budget": result.condition.edge_budget,
                "canonical_edges_json": json.dumps(item.canonical_edges, separators=(",", ":")),
                "source_routes": "|".join(item.source_routes),
                "explanation_tags": "|".join(item.explanation_tags),
                "predicted_R1": item.predicted_metrics.r1,
                "predicted_T_0.02_math": item.predicted_metrics.settling_time,
                "predicted_J_wc": item.predicted_metrics.worst_case_error_energy,
                "R1_interval_low": item.prediction_intervals[0][0],
                "R1_interval_high": item.prediction_intervals[0][1],
                "T_interval_low": item.prediction_intervals[1][0],
                "T_interval_high": item.prediction_intervals[1][1],
                "J_interval_low": item.prediction_intervals[2][0],
                "J_interval_high": item.prediction_intervals[2][1],
                "predicted_pareto_layer": item.predicted_pareto_layer,
                "quality_tier": item.quality_tier,
                "rule_rank": item.rule_rank,
                "ml_rank": item.ml_rank,
                "fusion_rank": item.fusion_rank,
                "task_rank": item.task_rank,
                "strict_evaluation_queue": item.topology_id in queue,
                "strictly_evaluated": False,
                "model_id": result.model_id,
                "claim_scope": result.claim_scope,
            }
        )
    return pd.DataFrame(rows).sort_values("task_rank", kind="stable").reset_index(drop=True)


def run_step58_predictor_v2(project_root: str | Path) -> dict[str, object]:
    """Train, replay, demonstrate, and seal the complete Step58 framework."""

    started = perf_counter()
    root = Path(project_root).resolve()
    protocol_path = root / "configs/step58_predictor_v2_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("Unexpected Step58 protocol version.")
    feature_union = tuple(dict.fromkeys((*BASELINE_FEATURE_NAMES, *EXTENDED_FEATURE_NAMES)))
    primary, auxiliary, data_audit = load_step57_frames(
        root, feature_names=feature_union
    )
    alpha = float(protocol["ridge_alpha"])
    progressive_rows: list[dict[str, object]] = []
    residuals: list[np.ndarray] = []
    architecture_scores: dict[str, list[float]] = {"baseline_17": [], "extended": []}
    predictions_by_scope: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}
    for evaluation_scale, train_scales in ((6, (4, 5)), (7, (4, 5, 6))):
        train = primary.loc[primary["node_count"].isin(train_scales)].copy()
        evaluation = primary.loc[primary["node_count"].eq(evaluation_scale)].copy()
        truth = evaluation.loc[:, TARGET_COLUMNS].to_numpy(float)
        baseline = _fit_model(train, BASELINE_FEATURE_NAMES, alpha=alpha)
        extended = _fit_model(train, EXTENDED_FEATURE_NAMES, alpha=alpha)
        baseline_prediction = baseline.predict_transformed(
            evaluation.loc[:, BASELINE_FEATURE_NAMES].to_numpy(float)
        )
        extended_prediction = extended.predict_transformed(
            evaluation.loc[:, EXTENDED_FEATURE_NAMES].to_numpy(float)
        )
        residuals.append(np.abs(extended_prediction - truth))
        for architecture, prediction in (
            ("baseline_17", baseline_prediction),
            ("extended", extended_prediction),
        ):
            metrics = _regression_metrics(truth, prediction)
            score = float(
                np.mean(
                    [metrics[name]["transformed_rmse"] for name in ("R1", "T_0.02_math", "J_wc")]
                )
            )
            architecture_scores[architecture].append(score)
            progressive_rows.append(
                {
                    "evaluation_scale": evaluation_scale,
                    "train_scales": ",".join(map(str, train_scales)),
                    "architecture": architecture,
                    "row_count": len(evaluation),
                    "mean_transformed_rmse": score,
                    "metrics_json": json.dumps(metrics, sort_keys=True, separators=(",", ":")),
                }
            )
        predictions_by_scope[f"exact_n{evaluation_scale}"] = (
            baseline_prediction,
            extended_prediction,
            evaluation,
        )
    mean_scores = {
        name: float(np.mean(values)) for name, values in architecture_scores.items()
    }
    selected_architecture = min(mean_scores, key=lambda name: (mean_scores[name], name))
    selected_features = (
        EXTENDED_FEATURE_NAMES
        if selected_architecture == "extended"
        else BASELINE_FEATURE_NAMES
    )
    residual_q90 = tuple(
        float(value)
        for value in np.quantile(
            np.vstack(residuals), float(protocol["residual_interval_quantile"]), axis=0
        )
    )
    final_model = _fit_model(primary, selected_features, alpha=alpha).with_residual_q90(
        residual_q90
    )
    auxiliary_truth = auxiliary.loc[:, TARGET_COLUMNS].to_numpy(float)
    auxiliary_baseline = _fit_model(primary, BASELINE_FEATURE_NAMES, alpha=alpha)
    auxiliary_extended = _fit_model(primary, EXTENDED_FEATURE_NAMES, alpha=alpha)
    auxiliary_baseline_prediction = auxiliary_baseline.predict_transformed(
        auxiliary.loc[:, BASELINE_FEATURE_NAMES].to_numpy(float)
    )
    auxiliary_extended_prediction = auxiliary_extended.predict_transformed(
        auxiliary.loc[:, EXTENDED_FEATURE_NAMES].to_numpy(float)
    )
    auxiliary_metrics = {
        "baseline_17": _regression_metrics(auxiliary_truth, auxiliary_baseline_prediction),
        "extended": _regression_metrics(auxiliary_truth, auxiliary_extended_prediction),
        "interpretation": "selected strict archive diagnostics only; not population accuracy",
    }
    predictions_by_scope["auxiliary_strict_8_9"] = (
        auxiliary_baseline_prediction,
        auxiliary_extended_prediction,
        auxiliary,
    )
    screening_rows: list[dict[str, object]] = []
    for scope, (base_prediction, ext_prediction, frame) in predictions_by_scope.items():
        screening_rows.extend(
            _screening_rows(
                frame,
                base_prediction,
                ext_prediction,
                dataset_scope=scope,
                seed=int(protocol["candidate_demo"]["seed"]),
            )
        )
    screening = pd.DataFrame(screening_rows).sort_values(
        ["dataset_scope", "node_count", "configuration_id", "edge_budget", "method"],
        kind="stable",
    ).reset_index(drop=True)
    demo = protocol["candidate_demo"]
    configuration = OODAConfiguration(*map(int, demo["configuration"]))
    candidate_result = generate_candidates(
        int(demo["node_count"]),
        configuration,
        int(demo["edge_budget"]),
        model=final_model,
        candidate_count_per_route=int(demo["candidate_count_per_route"]),
        strict_queue_size=int(demo["strict_queue_size"]),
        seed=int(demo["seed"]),
    )
    candidate_frame = _candidate_frame(candidate_result)
    model_root = root / "results/models/step58_predictor_v2_v1"
    table_root = root / "results/tables"
    library_root = root / "data/topology_library/step58_predictor_v2_candidates_v1"
    log_root = root / "results/logs"
    for path in (model_root, table_root, library_root, log_root):
        path.mkdir(parents=True, exist_ok=True)
    model_path = model_root / "predictor_v2_model.json"
    model_payload = {
        **final_model.core_payload(),
        "model_id": final_model.model_id,
        "protocol_version": PROTOCOL_VERSION,
        "selected_architecture": selected_architecture,
        "architecture_selection_source": "progressive_exact_n6_n7_only",
        "auxiliary_8_9_used_for_fit": False,
        "eleven_node_truth_accessed": False,
    }
    write_json_atomic(model_path, model_payload)
    progressive = pd.DataFrame(progressive_rows)
    output_tables = (
        (progressive, table_root / "step58_predictor_v2_progressive_replay_v1.parquet"),
        (screening, table_root / "step58_predictor_v2_screening_v1.parquet"),
        (candidate_frame, library_root / "predicted_candidates.parquet"),
    )
    artifact_paths: list[Path] = [model_path]
    for frame, parquet_path in output_tables:
        _write_dataframe_atomic(frame, parquet_path)
        csv_path = parquet_path.with_suffix(".csv")
        _write_csv_atomic(frame, csv_path)
        artifact_paths.extend((parquet_path, csv_path))
    audit_path = log_root / "step58_predictor_v2_audit.json"
    audit = {
        "completion_status": "step58_complete",
        "pipeline_version": PIPELINE_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "elapsed_seconds": perf_counter() - started,
        "data": data_audit,
        "feature_count_baseline": len(BASELINE_FEATURE_NAMES),
        "feature_count_extended": len(EXTENDED_FEATURE_NAMES),
        "selected_architecture": selected_architecture,
        "selected_feature_count": len(selected_features),
        "model_id": final_model.model_id,
        "architecture_progressive_mean_transformed_rmse": mean_scores,
        "residual_q90_transformed": list(residual_q90),
        "auxiliary_selected_archive_diagnostics": auxiliary_metrics,
        "screening_condition_method_rows": len(screening),
        "screening_methods": sorted(screening["method"].unique()),
        "candidate_demo": {
            "node_count": candidate_result.condition.node_count,
            "configuration_id": build_configuration_id(configuration),
            "edge_budget": candidate_result.condition.edge_budget,
            "unique_candidate_count": len(candidate_result.candidates),
            "predicted_pareto_core_count": sum(
                item.predicted_pareto_layer == 0 for item in candidate_result.candidates
            ),
            "strict_evaluation_queue_count": len(
                candidate_result.strict_evaluation_queue
            ),
            "strict_metrics_computed_for_demo": False,
        },
        "speed_measures": protocol["speed_measures"],
        "strict_replay_truth_source": "existing Step57 strict metrics; no recomputation",
        "strict_evaluator_is_final_authority": True,
        "auxiliary_8_9_used_for_fit": False,
        "eleven_node_truth_accessed": False,
        "weighted_composite_score_used": False,
        "global_optimum_claim_allowed": False,
        "claim_scope": protocol["claim_scope"],
    }
    write_json_atomic(audit_path, audit)
    artifact_paths.append(audit_path)
    source_paths = (
        protocol_path,
        root / "src/ooda_topology/predictor_v2/__init__.py",
        root / "src/ooda_topology/predictor_v2/data.py",
        root / "src/ooda_topology/predictor_v2/model.py",
        root / "src/ooda_topology/predictor_v2/ranking.py",
        root / "src/ooda_topology/predictor_v2/pipeline.py",
        root / "scripts/run_step58_predictor_v2.py",
        root / "tests/test_predictor_v2_step58.py",
        *artifact_paths,
    )
    artifacts = {
        path.relative_to(root).as_posix(): sha256_file(path) for path in source_paths
    }
    manifest_path = log_root / "step58_predictor_v2_manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "manifest_version": "1.0.0",
            "pipeline_version": PIPELINE_VERSION,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "protected_step57_hashes_verified_before_run": True,
            "auxiliary_8_9_used_for_fit": False,
            "eleven_node_truth_accessed": False,
            "weighted_composite_score_used": False,
        },
    )
    return {
        **audit,
        "audit_path": str(audit_path),
        "manifest_path": str(manifest_path),
    }


__all__ = [
    "PIPELINE_VERSION",
    "PredictedCandidate",
    "PredictedCandidateSet",
    "generate_candidates",
    "run_step58_predictor_v2",
]
