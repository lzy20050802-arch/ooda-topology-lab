"""Preregistered eleven-node strict blind validation for Predictor v2."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Final, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ooda_topology.core import (
    LAYER_ORDER,
    OODAConfiguration,
    build_configuration_id,
    build_topology_identity,
    generate_allowed_edges,
    is_root_reachable,
    iter_ooda_configurations,
)
from ooda_topology.cross_scale.archive import build_strict_best_found_archive
from ooda_topology.cross_scale.baselines import (
    GeneratedStructure,
    compute_rule_feature_records,
    rank_legal_random,
    rank_rule_only,
    rank_step53_historical,
)
from ooda_topology.cross_scale.protocol import (
    CandidateProvenance,
    EvaluationBudget,
    GenerationCondition,
    StrictObjectiveMetrics,
    TaskPreset,
    TaskProfile,
    TopologyCandidate,
)
from ooda_topology.cross_scale.replay import (
    additive_epsilon_indicator,
    coverage_indicator,
    hypervolume_3d_minimized,
)
from ooda_topology.cross_scale.strict_core_evaluator import (
    STRICT_CORE_EVALUATOR_VERSION,
    CoreObjectiveRecord,
    evaluate_core_objectives,
)
from ooda_topology.cross_scale.validation import _write_dataframe_atomic
from ooda_topology.predictor_v2.hybrid import OBJECTIVE_NAMES, PerObjectivePredictor
from ooda_topology.predictor_v2.large_scale_evolution import (
    ROOT_FREE_NSGA2_VERSION,
    run_root_free_nsga2,
)
from ooda_topology.predictor_v2.pipeline import _feature_values, _write_csv_atomic
from ooda_topology.predictor_v2.ranking import (
    interleave_unique,
    objective_round_robin_rank,
)
from ooda_topology.search import sha256_file, write_json_atomic
from ooda_topology.search.performance_core_factorization import (
    edges_to_performance_core,
)


STEP59_PREREG_VERSION: Final[str] = "step59-eleven-preregister-1.0.0"
STEP59_REVEAL_VERSION: Final[str] = "step59-eleven-blind-reveal-1.0.0"
FORMAL_SEEDS: Final[tuple[int, ...]] = (1103, 1129, 1151)
EDGE_BUDGETS: Final[tuple[int, ...]] = (10, 15, 20)
CONFIGURATION_COUNT: Final[int] = 6
POOL_SIZE_PER_ROUTE: Final[int] = 32
STRICT_PREFIX: Final[int] = 16
NSGA2_POPULATION: Final[int] = 8
NSGA2_GENERATION_BUDGET: Final[int] = 192
SHARED_METHODS: Final[tuple[str, ...]] = (
    "legal_random",
    "step53_historical",
    "rule_only",
    "step58_1_hybrid_ml",
    "step58_1_hybrid_fusion",
)
FORMAL_METHODS: Final[tuple[str, ...]] = (
    *SHARED_METHODS,
    "root_free_nsga2",
)


def _digest(*parts: object) -> bytes:
    return sha256("|".join(map(str, parts)).encode("utf-8")).digest()


def select_representative_configurations(
    node_count: int, count: int = CONFIGURATION_COUNT
) -> tuple[OODAConfiguration, ...]:
    """Select coordinate extremes followed by deterministic L1 farthest points."""

    configurations = list(iter_ooda_configurations(node_count))
    if count < 4 or count > len(configurations):
        raise ValueError("Representative configuration count is invalid.")
    selected: list[OODAConfiguration] = []
    for coordinate in range(4):
        item = max(
            configurations,
            key=lambda configuration: (
                configuration.configuration_tuple[coordinate],
                tuple(-value for value in configuration.configuration_tuple),
            ),
        )
        if item not in selected:
            selected.append(item)
    while len(selected) < count:
        item = max(
            (candidate for candidate in configurations if candidate not in selected),
            key=lambda candidate: (
                min(
                    sum(
                        abs(left - right)
                        for left, right in zip(
                            candidate.configuration_tuple,
                            chosen.configuration_tuple,
                            strict=True,
                        )
                    )
                    for chosen in selected
                ),
                tuple(-value for value in candidate.configuration_tuple),
            ),
        )
        selected.append(item)
    return tuple(selected)


def eleven_node_conditions() -> tuple[GenerationCondition, ...]:
    return tuple(
        GenerationCondition(11, configuration, edge_budget)
        for configuration in select_representative_configurations(11)
        for edge_budget in EDGE_BUDGETS
    )


def _root_tree(
    condition: GenerationCondition,
    *,
    route: str,
    seed: int,
    attempt_index: int,
) -> tuple[tuple[str, str], ...]:
    configuration = condition.configuration
    root = configuration.root_node
    allowed = {
        edge
        for edge in generate_allowed_edges(configuration)
        if edge[1] != root
    }
    followers: list[str] = []
    for layer in LAYER_ORDER:
        followers.extend(
            sorted(
                (
                    node
                    for node in configuration.nodes_by_layer[layer]
                    if node != root
                ),
                key=lambda node: (
                    _digest(
                        condition.configuration_id,
                        condition.edge_budget,
                        route,
                        seed,
                        attempt_index,
                        "node",
                        node,
                    ),
                    node,
                ),
            )
        )
    reached = [root]
    tree: list[tuple[str, str]] = []
    variant = attempt_index % 4
    for target in followers:
        sources = [source for source in reached if (source, target) in allowed]
        if not sources:
            raise RuntimeError("Root-free layer-valid tree construction failed.")
        if route == "rule_guided":
            target_layer = LAYER_ORDER.index(target[:3])
            sources.sort(
                key=lambda source: (
                    _digest(seed, attempt_index, "rule-parent", source, target),
                    source != root if variant == 0 else source == root,
                    -abs(target_layer - LAYER_ORDER.index(source[:3])),
                    source,
                )
            )
        else:
            sources.sort(
                key=lambda source: (
                    _digest(seed, attempt_index, "random-parent", source, target),
                    source,
                )
            )
        tree.append((sources[0], target))
        reached.append(target)
    return tuple(tree)


def _construct_root_free_edges(
    condition: GenerationCondition,
    *,
    route: str,
    seed: int,
    attempt_index: int,
) -> tuple[tuple[str, str], ...]:
    tree = _root_tree(
        condition, route=route, seed=seed, attempt_index=attempt_index
    )
    remaining = condition.edge_budget - len(tree)
    if remaining == 0:
        return tree
    configuration = condition.configuration
    root = configuration.root_node
    tree_set = set(tree)
    extras = [
        edge
        for edge in generate_allowed_edges(configuration)
        if edge[1] != root and edge not in tree_set
    ]
    variant = attempt_index % 4
    if route == "legal_random":
        extras.sort(
            key=lambda edge: (
                _digest(seed, attempt_index, "random-extra", edge),
                edge,
            )
        )
    else:
        def priority(edge: tuple[str, str]) -> tuple[object, ...]:
            source, target = edge
            jump = LAYER_ORDER.index(target[:3]) - LAYER_ORDER.index(source[:3])
            if variant == 0:
                primary = (source != root, -jump)
            elif variant == 1:
                primary = (source == root, abs(jump))
            elif variant == 2:
                primary = (-jump, source != root)
            else:
                primary = (source == root, -abs(jump))
            return (*primary, _digest(seed, attempt_index, "rule-extra", edge), edge)

        extras.sort(key=priority)
    return tree + tuple(extras[:remaining])


def generate_root_free_pool(
    condition: GenerationCondition,
    *,
    route: str,
    count: int,
    seed: int,
    maximum_attempt_factor: int = 2_000,
) -> tuple[GeneratedStructure, ...]:
    """Generate a deterministic target-free pool with no root incoming edges."""

    if route not in {"legal_random", "rule_guided"}:
        raise ValueError("Unknown root-free generation route.")
    if count <= 0:
        raise ValueError("Pool count must be positive.")
    selected: dict[str, GeneratedStructure] = {}
    for attempt_index in range(count * maximum_attempt_factor):
        edges = _construct_root_free_edges(
            condition, route=route, seed=seed, attempt_index=attempt_index
        )
        if len(edges) != condition.edge_budget or any(
            target == condition.configuration.root_node for _, target in edges
        ):
            raise RuntimeError("Root-free candidate construction changed its budget.")
        if not is_root_reachable(condition.configuration, edges):
            raise RuntimeError("Root-free candidate lost root reachability.")
        identity = build_topology_identity(condition.configuration, edges)
        selected.setdefault(
            identity.topology_id,
            GeneratedStructure(
                topology_id=identity.topology_id,
                canonical_edges=identity.canonical_edges,
                route=route,  # type: ignore[arg-type]
                seed=seed,
                attempt_index=attempt_index,
                explanation_tags=(
                    "target_free_root_tree",
                    "root_incoming_excluded",
                    route,
                ),
            ),
        )
        if len(selected) == count:
            return tuple(selected.values())
    raise RuntimeError("Unable to fill the frozen root-free candidate pool.")


def _load_model(root: Path) -> PerObjectivePredictor:
    path = root / "results/models/step58_1_per_objective_v1/per_objective_predictor.json"
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    model = PerObjectivePredictor.from_payload(payload)
    if model.model_id != payload.get("model_id"):
        raise RuntimeError("Step58.1 model identity changed.")
    return model


def _rank_pool(
    condition: GenerationCondition,
    candidates: Sequence[GeneratedStructure],
    *,
    model: PerObjectivePredictor,
    seed: int,
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[str, tuple[float, float, float]],
]:
    records = compute_rule_feature_records(condition, candidates)
    ids = tuple(candidate.topology_id for candidate in candidates)
    features = np.vstack(
        [_feature_values(condition, candidate, model.feature_names) for candidate in candidates]
    )
    predictions = model.predict(features)
    prediction_by_id = {
        topology_id: (
            prediction.r1,
            prediction.settling_time,
            prediction.worst_case_error_energy,
        )
        for topology_id, prediction in zip(ids, predictions, strict=True)
    }
    costs = np.asarray(
        [
            (1.0 - prediction.r1, prediction.settling_time, prediction.worst_case_error_energy)
            for prediction in predictions
        ]
    )
    rankings = {
        "legal_random": rank_legal_random(candidates, seed=seed),
        "step53_historical": rank_step53_historical(records),
        "rule_only": rank_rule_only(records),
        "step58_1_hybrid_ml": objective_round_robin_rank(ids, costs),
    }
    rankings["step58_1_hybrid_fusion"] = interleave_unique(
        rankings["rule_only"], rankings["step58_1_hybrid_ml"]
    )
    return rankings, prediction_by_id


def _verify_manifest(root: Path, relative_path: str) -> int:
    payload = json.loads((root / relative_path).read_text(encoding="utf-8-sig"))
    artifacts = dict(payload.get("artifacts", {}))
    if int(payload.get("artifact_count", -1)) != len(artifacts):
        raise RuntimeError(f"Manifest count changed: {relative_path}")
    for relative, expected in artifacts.items():
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Protected manifest mismatch: {relative}")
    return len(artifacts)


def preregister_step59(project_root: str | Path) -> dict[str, object]:
    """Freeze n11 identities, rankings, budgets, source and success criteria."""

    root = Path(project_root).resolve()
    checkpoint_root = root / "data/intermediate/step59_eleven_blind_v1"
    if checkpoint_root.exists() and any(checkpoint_root.rglob("*.json")):
        raise RuntimeError("Step59 strict checkpoints already exist; preregistration is sealed.")
    if (root / "results/tables/step59_eleven_strict_formal_v1.parquet").exists():
        raise RuntimeError("Step59 strict result already exists before preregistration.")
    protected = {
        "step57": _verify_manifest(root, "results/logs/step57_v2_training_data_manifest.json"),
        "step58_v1": _verify_manifest(root, "results/logs/step58_predictor_v2_manifest.json"),
        "step58_1": _verify_manifest(root, "results/logs/step58_1_per_objective_manifest.json"),
        "step58_1_gate": _verify_manifest(root, "results/logs/step58_1_completion_gate_manifest.json"),
    }
    model = _load_model(root)
    rows: list[dict[str, object]] = []
    for condition in eleven_node_conditions():
        for seed in FORMAL_SEEDS:
            route_batches = {
                route: generate_root_free_pool(
                    condition,
                    route=route,
                    count=POOL_SIZE_PER_ROUTE,
                    seed=seed + route_index,
                )
                for route_index, route in enumerate(("legal_random", "rule_guided"))
            }
            by_id: dict[str, GeneratedStructure] = {}
            sources: dict[str, set[str]] = {}
            for route, batch in route_batches.items():
                for candidate in batch:
                    by_id.setdefault(candidate.topology_id, candidate)
                    sources.setdefault(candidate.topology_id, set()).add(route)
            candidates = tuple(by_id[topology_id] for topology_id in sorted(by_id))
            rankings, predictions = _rank_pool(
                condition, candidates, model=model, seed=seed
            )
            positions = {
                method: {topology_id: index + 1 for index, topology_id in enumerate(ranking)}
                for method, ranking in rankings.items()
            }
            for candidate in candidates:
                root_inputs, core_code = edges_to_performance_core(
                    condition.configuration, candidate.canonical_edges
                )
                if root_inputs != 0 or core_code.bit_count() != condition.edge_budget:
                    raise RuntimeError("Step59 candidate is not a complete root-free core.")
                predicted = predictions[candidate.topology_id]
                row: dict[str, object] = {
                    "condition_id": f"{condition.configuration_id}_M{condition.edge_budget:03d}",
                    "configuration_id": condition.configuration_id,
                    "configuration_tuple": ",".join(map(str, condition.configuration.configuration_tuple)),
                    "edge_budget": condition.edge_budget,
                    "seed": seed,
                    "topology_id": candidate.topology_id,
                    "canonical_core_code_hex": format(core_code, "x"),
                    "canonical_edges_json": json.dumps(
                        [list(edge) for edge in candidate.canonical_edges], separators=(",", ":")
                    ),
                    "source_routes": ",".join(sorted(sources[candidate.topology_id])),
                    "predicted_R1": predicted[0],
                    "predicted_T_0.02_math": predicted[1],
                    "predicted_J_wc": predicted[2],
                    "model_id": model.model_id,
                }
                for method in SHARED_METHODS:
                    rank = positions[method][candidate.topology_id]
                    row[f"rank__{method}"] = rank
                    row[f"selected__{method}"] = rank <= STRICT_PREFIX
                rows.append(row)
    frame = pd.DataFrame(rows).sort_values(
        ["condition_id", "seed", "topology_id"], kind="stable"
    ).reset_index(drop=True)
    forbidden = {
        "single_edge_failure_retention_R1",
        "strict_settling_time_T_0.02_math",
        "worst_case_error_energy_J_wc",
    }
    if forbidden & set(frame.columns):
        raise RuntimeError("Eleven-node truth leaked into preregistration.")
    candidate_path = root / "data/topology_library/step59_eleven_preregistered_candidates_v1.parquet"
    _write_dataframe_atomic(frame, candidate_path)
    protocol_path = root / "configs/step59_eleven_node_blind_protocol_v1.json"
    model_path = root / "results/models/step58_1_per_objective_v1/per_objective_predictor.json"
    protocol = {
        "protocol_version": STEP59_PREREG_VERSION,
        "interpretation": "prospective_eleven_node_frozen_pool_blind_best_found_under_budget",
        "node_count": 11,
        "configuration_selection": {
            "method": "four_coordinate_extremes_then_L1_farthest_first",
            "configuration_count": CONFIGURATION_COUNT,
            "configurations": [
                {
                    "configuration_id": build_configuration_id(configuration),
                    "configuration_tuple": list(configuration.configuration_tuple),
                }
                for configuration in select_representative_configurations(11)
            ],
            "edge_budgets": list(EDGE_BUDGETS),
            "condition_count": len(eleven_node_conditions()),
        },
        "seeds": list(FORMAL_SEEDS),
        "condition_seed_count": len(eleven_node_conditions()) * len(FORMAL_SEEDS),
        "candidate_pool": {
            "routes": ["legal_random", "rule_guided"],
            "pool_size_per_route": POOL_SIZE_PER_ROUTE,
            "root_incoming_edges_allowed": False,
            "candidate_identity_row_count": len(frame),
            "candidate_table_sha256": sha256_file(candidate_path),
        },
        "shared_pool_methods": list(SHARED_METHODS),
        "formal_methods": list(FORMAL_METHODS),
        "strict_prefix_per_method": STRICT_PREFIX,
        "evolution": {
            "algorithm": "root_free_constrained_nsga2",
            "version": ROOT_FREE_NSGA2_VERSION,
            "strict_budget": STRICT_PREFIX,
            "population_size": NSGA2_POPULATION,
            "generation_candidate_budget": NSGA2_GENERATION_BUDGET,
            "adaptive_strict_labels_fully_charged": True,
        },
        "model_id": model.model_id,
        "model_sha256": sha256_file(model_path),
        "training_scales": [4, 5, 6, 7],
        "eight_nine_used_for_fit_or_selection": False,
        "strict_evaluator_version": STRICT_CORE_EVALUATOR_VERSION,
        "strict_evaluator_is_final_authority": True,
        "success_criteria": {
            "all_condition_seed_method_budgets_complete": True,
            "prediction_mean_transformed_rmse_maximum": 0.15,
            "ml_or_fusion_mean_joint_front_coverage_not_below_random_by_more_than": 0.05,
            "at_least_two_objective_spearman_positive": True,
            "failure_response": "report_without_n11_retuning_then_use_frozen_routes_for_step60_zero_shot",
        },
        "required_metrics": [
            "prediction_R1_T_J_error_and_spearman",
            "joint_pool_nondominated_contribution",
            "union_normalized_hypervolume",
            "coverage_and_additive_epsilon",
            "task_best_strict_objectives",
            "multi_seed_stability",
        ],
        "no_global_truth_metrics": True,
        "global_eleven_node_pareto_claim_allowed": False,
        "universal_winner_claim_allowed": False,
        "weighted_composite_score_allowed": False,
        "eleven_node_labels_available_at_freeze": False,
        "step60_zero_shot_model_frozen_before_reveal": model.model_id,
    }
    write_json_atomic(protocol_path, protocol)
    audit_path = root / "results/logs/step59_eleven_node_preregistration_audit.json"
    audit = {
        "completion_status": "step59_preregistration_complete",
        "version": STEP59_PREREG_VERSION,
        "condition_count": len(eleven_node_conditions()),
        "condition_seed_count": len(eleven_node_conditions()) * len(FORMAL_SEEDS),
        "candidate_identity_row_count": len(frame),
        "unique_topology_count": int(frame["topology_id"].nunique()),
        "pool_size_per_condition_seed_minimum": int(frame.groupby(["condition_id", "seed"]).size().min()),
        "pool_size_per_condition_seed_maximum": int(frame.groupby(["condition_id", "seed"]).size().max()),
        "strict_label_column_count": len(forbidden & set(frame.columns)),
        "eleven_node_labels_available_at_freeze": False,
        "model_id": model.model_id,
        "protected_manifest_counts": protected,
        "strict_evaluator_is_final_authority": True,
        "global_eleven_node_pareto_claim_allowed": False,
        "weighted_composite_score_used": False,
    }
    write_json_atomic(audit_path, audit)
    sources = (
        root / "results/logs/step58_1_completion_gate_manifest.json",
        model_path,
        root / "src/ooda_topology/predictor_v2/large_scale_evolution.py",
        root / "src/ooda_topology/predictor_v2/step59.py",
        root / "scripts/freeze_step59_eleven_node_blind.py",
        root / "scripts/run_step59_eleven_node_blind.py",
        root / "tests/test_step59_eleven_node_blind.py",
        candidate_path,
        protocol_path,
        audit_path,
    )
    artifacts = {
        path.relative_to(root).as_posix(): sha256_file(path) for path in sources
    }
    manifest_path = root / "results/logs/step59_eleven_node_preregistration_manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "manifest_version": "1.0.0",
            "version": STEP59_PREREG_VERSION,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "candidate_table_sha256": sha256_file(candidate_path),
            "eleven_node_labels_available_at_freeze": False,
            "global_eleven_node_pareto_claim_allowed": False,
        },
    )
    return {**audit, "audit_path": str(audit_path), "manifest_path": str(manifest_path)}


def _configuration_from_row(row: Mapping[str, object]) -> OODAConfiguration:
    values = tuple(int(value) for value in str(row["configuration_tuple"]).split(","))
    configuration = OODAConfiguration(*values)
    if build_configuration_id(configuration) != str(row["configuration_id"]):
        raise RuntimeError("Step59 configuration identity changed.")
    return configuration


def _strict_metrics(record: CoreObjectiveRecord) -> StrictObjectiveMetrics:
    return StrictObjectiveMetrics(
        edge_count=record.edge_count,
        survival_numerator=record.survive_count,
        survival_denominator=record.edge_count,
        settling_time=record.settling_time,
        worst_case_error_energy=record.energy,
    )


def _strict_fields(record: CoreObjectiveRecord) -> dict[str, object]:
    return {
        "single_edge_survive_count": record.survive_count,
        "single_edge_survival_total": record.edge_count,
        "single_edge_failure_retention_R1": record.retention,
        "strict_settling_time_T_0.02_math": record.settling_time,
        "strict_settling_crossing_estimate": record.crossing_estimate,
        "strict_settling_interval_width": record.settling_interval_width,
        "strict_settling_function_evaluations": record.settling_function_evaluations,
        "worst_case_error_energy_J_wc": record.energy,
        "lyapunov_min_eigenvalue": record.lyapunov_min_eigenvalue,
        "lyapunov_residual_relative": record.lyapunov_residual_relative,
        "strict_evaluator_version": STRICT_CORE_EVALUATOR_VERSION,
    }


def _evaluate_group(
    part: pd.DataFrame,
    *,
    cache: dict[tuple[int, int], CoreObjectiveRecord],
) -> dict[str, object]:
    first = part.iloc[0]
    configuration = _configuration_from_row(first)
    condition = GenerationCondition(11, configuration, int(first["edge_budget"]))
    seed = int(first["seed"])
    selected_mask = np.zeros(len(part), dtype=bool)
    for method in SHARED_METHODS:
        selected_mask |= part[f"selected__{method}"].astype(bool).to_numpy()
    selected = part.loc[selected_mask].copy()
    records: dict[str, CoreObjectiveRecord] = {}

    def evaluate_code(topology_id: str, code: int) -> CoreObjectiveRecord:
        key = (10, code)
        record = cache.get(key)
        if record is None:
            record = evaluate_core_objectives(topology_id, code, 10)
            cache[key] = record
        if record.edge_count != condition.edge_budget:
            raise RuntimeError("Strict core edge count differs from the frozen budget.")
        return record

    for row in selected.to_dict("records"):
        code = int(str(row["canonical_core_code_hex"]), 16)
        records[str(row["topology_id"])] = evaluate_code(str(row["topology_id"]), code)
    method_rows: list[dict[str, object]] = []
    for method in SHARED_METHODS:
        chosen = part.loc[part[f"selected__{method}"].astype(bool)].sort_values(
            f"rank__{method}", kind="stable"
        )
        if len(chosen) != STRICT_PREFIX:
            raise RuntimeError("Shared method strict prefix changed.")
        for row in chosen.to_dict("records"):
            record = records[str(row["topology_id"])]
            method_rows.append(
                {
                    **row,
                    "method": method,
                    "method_rank": int(row[f"rank__{method}"]),
                    "evaluation_generation": None,
                    "evaluation_index": int(row[f"rank__{method}"]) - 1,
                    **_strict_fields(record),
                }
            )

    def initial_factory(route: str, count: int, local_seed: int) -> tuple[GeneratedStructure, ...]:
        return generate_root_free_pool(
            condition, route=route, count=count, seed=local_seed
        )

    def evaluator(structure: GeneratedStructure) -> StrictObjectiveMetrics:
        root_inputs, code = edges_to_performance_core(
            condition.configuration, structure.canonical_edges
        )
        if root_inputs != 0 or code.bit_count() != condition.edge_budget:
            raise RuntimeError("Evolution candidate violated the root-free contract.")
        return _strict_metrics(evaluate_code(structure.topology_id, code))

    evolution = run_root_free_nsga2(
        condition,
        strict_budget=STRICT_PREFIX,
        population_size=NSGA2_POPULATION,
        generation_candidate_budget=NSGA2_GENERATION_BUDGET,
        seed=seed,
        evaluator=evaluator,
        initial_pool_factory=initial_factory,
    )
    for item in evolution.evaluated:
        root_inputs, code = edges_to_performance_core(
            condition.configuration, item.structure.canonical_edges
        )
        if root_inputs != 0:
            raise RuntimeError("Evolution result has a root incoming edge.")
        record = cache[(10, code)]
        method_rows.append(
            {
                "condition_id": str(first["condition_id"]),
                "configuration_id": condition.configuration_id,
                "configuration_tuple": str(first["configuration_tuple"]),
                "edge_budget": condition.edge_budget,
                "seed": seed,
                "topology_id": item.structure.topology_id,
                "canonical_core_code_hex": format(code, "x"),
                "canonical_edges_json": json.dumps(
                    [list(edge) for edge in item.structure.canonical_edges], separators=(",", ":")
                ),
                "source_routes": "root_free_nsga2",
                "predicted_R1": None,
                "predicted_T_0.02_math": None,
                "predicted_J_wc": None,
                "model_id": None,
                "method": "root_free_nsga2",
                "method_rank": item.evaluation_index + 1,
                "evaluation_generation": item.generation,
                "evaluation_index": item.evaluation_index,
                **_strict_fields(record),
            }
        )
    return {
        "completion_status": "complete",
        "condition_id": str(first["condition_id"]),
        "seed": seed,
        "method_rows": method_rows,
        "shared_strict_union_count": len(records),
        "evolution_generated_candidate_count": evolution.generated_candidate_count,
    }


def _costs(frame: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        (
            1.0 - frame["single_edge_failure_retention_R1"].to_numpy(float),
            frame["strict_settling_time_T_0.02_math"].to_numpy(float),
            frame["worst_case_error_energy_J_wc"].to_numpy(float),
        )
    )


def _normalized(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    minimum = reference.min(axis=0)
    span = reference.max(axis=0) - minimum
    result = np.zeros_like(values)
    nonzero = span > 0.0
    result[:, nonzero] = (values[:, nonzero] - minimum[nonzero]) / span[nonzero]
    return result


def _method_summary(strict: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (condition_id, seed), group in strict.groupby(["condition_id", "seed"], sort=True):
        unique = group.sort_values(["topology_id", "method"], kind="stable").drop_duplicates("topology_id")
        union_costs = _costs(unique)
        union_ids = tuple(unique["topology_id"].astype(str))
        union_normalized = _normalized(union_costs, union_costs)
        dominated = np.zeros(len(unique), dtype=bool)
        for left in range(len(unique)):
            weakly_better = np.all(union_costs <= union_costs[left], axis=1)
            strictly_better = np.any(union_costs < union_costs[left], axis=1)
            dominated[left] = bool(np.any(weakly_better & strictly_better))
        front_ids = {union_ids[index] for index in np.flatnonzero(~dominated)}
        front_normalized = union_normalized[~dominated]
        union_hv = hypervolume_3d_minimized(union_normalized)
        for method in FORMAL_METHODS:
            selected = group.loc[group["method"].eq(method)].drop_duplicates("topology_id")
            if len(selected) != STRICT_PREFIX:
                raise RuntimeError("A Step59 method did not consume its strict budget.")
            method_costs = _costs(selected)
            method_normalized = _normalized(method_costs, union_costs)
            selected_ids = set(selected["topology_id"].astype(str))
            hits = len(selected_ids & front_ids)
            rows.append(
                {
                    "condition_id": condition_id,
                    "seed": int(seed),
                    "node_count": 11,
                    "configuration_id": str(selected.iloc[0]["configuration_id"]),
                    "edge_budget": int(selected.iloc[0]["edge_budget"]),
                    "method": method,
                    "strict_budget": STRICT_PREFIX,
                    "joint_union_unique_count": len(unique),
                    "joint_front_count": len(front_ids),
                    "joint_front_hits": hits,
                    "joint_front_precision": hits / STRICT_PREFIX,
                    "joint_front_coverage": hits / len(front_ids),
                    "normalized_hypervolume": hypervolume_3d_minimized(method_normalized),
                    "normalized_hypervolume_ratio_to_union": (
                        0.0 if union_hv == 0.0 else hypervolume_3d_minimized(method_normalized) / union_hv
                    ),
                    "coverage_indicator_to_joint_front": coverage_indicator(method_normalized, front_normalized),
                    "additive_epsilon_to_joint_front": additive_epsilon_indicator(method_normalized, front_normalized),
                    "strict_best_R1": float(selected["single_edge_failure_retention_R1"].max()),
                    "strict_best_T_0.02_math": float(selected["strict_settling_time_T_0.02_math"].min()),
                    "strict_best_J_wc": float(selected["worst_case_error_energy_J_wc"].min()),
                }
            )
    return pd.DataFrame(rows)


def _prediction_diagnostics(strict: pd.DataFrame, model: PerObjectivePredictor) -> dict[str, object]:
    selected = strict.loc[strict["predicted_R1"].notna()].sort_values(
        ["topology_id", "condition_id", "seed"], kind="stable"
    ).drop_duplicates(["condition_id", "seed", "topology_id"])
    truth = np.column_stack(
        (
            1.0 - selected["single_edge_failure_retention_R1"].to_numpy(float),
            np.log(selected["strict_settling_time_T_0.02_math"].to_numpy(float)),
            np.log(selected["worst_case_error_energy_J_wc"].to_numpy(float)),
        )
    )
    prediction = np.column_stack(
        (
            1.0 - selected["predicted_R1"].to_numpy(float),
            np.log(selected["predicted_T_0.02_math"].to_numpy(float)),
            np.log(selected["predicted_J_wc"].to_numpy(float)),
        )
    )
    residual = prediction - truth
    metrics: dict[str, object] = {}
    positive = 0
    for index, name in enumerate(OBJECTIVE_NAMES):
        statistic = spearmanr(prediction[:, index], truth[:, index]).statistic
        spearman = None if not np.isfinite(statistic) else float(statistic)
        positive += int(spearman is not None and spearman > 0.0)
        metrics[name] = {
            "transformed_mae": float(np.mean(np.abs(residual[:, index]))),
            "transformed_rmse": float(np.sqrt(np.mean(np.square(residual[:, index])))),
            "spearman": spearman,
            "q90_interval_coverage": float(
                np.mean(np.abs(residual[:, index]) <= model.residual_q90[index])
            ),
        }
    return {
        "strict_unique_prediction_count": len(selected),
        "objectives": metrics,
        "mean_transformed_rmse": float(
            np.mean([metrics[name]["transformed_rmse"] for name in OBJECTIVE_NAMES])  # type: ignore[index]
        ),
        "positive_spearman_objective_count": positive,
    }


def _archive(strict: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    archive_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for condition_id, part in strict.groupby("condition_id", sort=True):
        unique = part.sort_values(["topology_id", "seed", "method"], kind="stable").drop_duplicates("topology_id")
        first = unique.iloc[0]
        configuration = _configuration_from_row(first)
        condition = GenerationCondition(11, configuration, int(first["edge_budget"]))
        candidates: list[TopologyCandidate] = []
        row_by_id: dict[str, dict[str, object]] = {}
        for row in unique.to_dict("records"):
            topology_id = str(row["topology_id"])
            edges = tuple(tuple(edge) for edge in json.loads(str(row["canonical_edges_json"])))
            candidate = TopologyCandidate(
                topology_id=topology_id,
                readable_id=f"{condition_id}_{topology_id[:12]}",
                condition=condition,
                canonical_edges=edges,  # type: ignore[arg-type]
                provenance=CandidateProvenance(
                    route=str(row["method"]),
                    route_version=STEP59_REVEAL_VERSION,
                    seed=int(row["seed"]),
                    explanation_tags=("step59_strict_blind",),
                ),
                strict_metrics=StrictObjectiveMetrics(
                    edge_count=condition.edge_budget,
                    survival_numerator=int(row["single_edge_survive_count"]),
                    survival_denominator=int(row["single_edge_survival_total"]),
                    settling_time=float(row["strict_settling_time_T_0.02_math"]),
                    worst_case_error_energy=float(row["worst_case_error_energy_J_wc"]),
                ),
            )
            candidates.append(candidate)
            row_by_id[topology_id] = row
        count = len(candidates)
        result = build_strict_best_found_archive(
            candidates,
            task_profile=TaskProfile(TaskPreset.BALANCED),
            budget=EvaluationBudget(count, count, count, FORMAL_SEEDS),
            route="step59_eleven_blind_union",
            route_version=STEP59_REVEAL_VERSION,
        )
        core_ids = {item.topology_id for item in result.pareto_core_candidates}
        near_ids = {item.topology_id for item in result.near_pareto_candidates}
        task_ids = {item.topology_id for item in result.task_representatives}
        for topology_id in sorted(core_ids | near_ids):
            archive_rows.append(
                {
                    **row_by_id[topology_id],
                    "quality_layer": "pareto_core" if topology_id in core_ids else "near_pareto",
                    "is_task_representative": topology_id in task_ids,
                    "claim_scope": "eleven_node_blind_best_found_under_frozen_budget",
                }
            )
        summaries.append(
            {
                "condition_id": condition_id,
                "strict_union_unique_count": count,
                "pareto_core_count": len(core_ids),
                "near_pareto_count": len(near_ids),
                "task_representative_count": len(task_ids),
            }
        )
    return pd.DataFrame(archive_rows), pd.DataFrame(summaries)


def run_step59_blind(
    project_root: str | Path,
    *,
    tag: str = "formal_v1",
) -> dict[str, object]:
    """Reveal and seal the preregistered eleven-node strict blind experiment."""

    started = perf_counter()
    root = Path(project_root).resolve()
    _verify_manifest(root, "results/logs/step59_eleven_node_preregistration_manifest.json")
    protocol_path = root / "configs/step59_eleven_node_blind_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    candidate_path = root / "data/topology_library/step59_eleven_preregistered_candidates_v1.parquet"
    if sha256_file(candidate_path) != protocol["candidate_pool"]["candidate_table_sha256"]:
        raise RuntimeError("Step59 preregistered candidate table changed.")
    candidates = pd.read_parquet(candidate_path)
    groups = list(candidates.groupby(["condition_id", "seed"], sort=True))
    if len(groups) != int(protocol["condition_seed_count"]):
        raise RuntimeError("Step59 condition-seed coverage changed.")
    checkpoint_root = root / f"data/intermediate/step59_eleven_blind_v1/{tag}"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    contract = {
        "version": STEP59_REVEAL_VERSION,
        "protocol_sha256": sha256_file(protocol_path),
        "candidate_table_sha256": sha256_file(candidate_path),
        "preregistration_manifest_sha256": sha256_file(
            root / "results/logs/step59_eleven_node_preregistration_manifest.json"
        ),
        "strict_evaluator_version": STRICT_CORE_EVALUATOR_VERSION,
        "runner_source_sha256": sha256_file(root / "src/ooda_topology/predictor_v2/step59.py"),
    }
    cache: dict[tuple[int, int], CoreObjectiveRecord] = {}
    all_rows: list[dict[str, object]] = []
    computed = resumed = 0
    for index, ((condition_id, seed), part) in enumerate(groups):
        checkpoint = checkpoint_root / f"{condition_id}_S{int(seed):04d}.json"
        result: dict[str, object]
        if checkpoint.is_file():
            payload = json.loads(checkpoint.read_text(encoding="utf-8-sig"))
            if payload.get("checkpoint_contract") == contract and payload.get("result", {}).get("completion_status") == "complete":
                result = payload["result"]
                resumed += 1
            else:
                raise RuntimeError("Step59 checkpoint contract mismatch.")
        else:
            result = _evaluate_group(part, cache=cache)
            write_json_atomic(checkpoint, {"checkpoint_contract": contract, "result": result})
            computed += 1
        all_rows.extend(result["method_rows"])  # type: ignore[arg-type]
        print(
            f"Step59 eleven-node blind {index + 1}/{len(groups)} computed={computed} resumed={resumed}",
            flush=True,
        )
    strict = pd.DataFrame(all_rows).sort_values(
        ["condition_id", "seed", "method", "method_rank", "topology_id"], kind="stable"
    ).reset_index(drop=True)
    summary = _method_summary(strict)
    model = _load_model(root)
    prediction = _prediction_diagnostics(strict, model)
    archive, archive_summary = _archive(strict)
    method_means = summary.groupby("method", sort=True)[
        ["joint_front_coverage", "normalized_hypervolume_ratio_to_union"]
    ].mean()
    random_coverage = float(method_means.loc["legal_random", "joint_front_coverage"])
    ml_coverage = float(method_means.loc["step58_1_hybrid_ml", "joint_front_coverage"])
    fusion_coverage = float(method_means.loc["step58_1_hybrid_fusion", "joint_front_coverage"])
    success = {
        "all_condition_seed_method_budgets_complete": bool(
            (summary["strict_budget"] == STRICT_PREFIX).all()
            and len(summary) == len(groups) * len(FORMAL_METHODS)
        ),
        "prediction_mean_transformed_rmse_within_0_15": prediction["mean_transformed_rmse"] <= 0.15,
        "ml_or_fusion_coverage_noninferior_to_random": max(ml_coverage, fusion_coverage) >= random_coverage - 0.05,
        "at_least_two_objective_spearman_positive": prediction["positive_spearman_objective_count"] >= 2,
    }
    scientific_success = all(success.values())
    output_frames = (
        (strict, root / f"results/tables/step59_eleven_strict_{tag}.parquet"),
        (summary, root / f"results/tables/step59_eleven_method_summary_{tag}.parquet"),
        (archive, root / f"data/topology_library/step59_eleven_best_found_{tag}.parquet"),
        (archive_summary, root / f"results/tables/step59_eleven_archive_summary_{tag}.parquet"),
    )
    artifact_paths: list[Path] = []
    for frame, parquet_path in output_frames:
        _write_dataframe_atomic(frame, parquet_path)
        csv_path = parquet_path.with_suffix(".csv")
        _write_csv_atomic(frame, csv_path)
        artifact_paths.extend((parquet_path, csv_path))
    audit_path = root / f"results/logs/step59_eleven_blind_{tag}_audit.json"
    audit = {
        "completion_status": "step59_blind_complete",
        "version": STEP59_REVEAL_VERSION,
        "elapsed_seconds": perf_counter() - started,
        "condition_count": len(eleven_node_conditions()),
        "condition_seed_count": len(groups),
        "method_count": len(FORMAL_METHODS),
        "strict_method_row_count": len(strict),
        "strict_unique_topology_count": int(strict["topology_id"].nunique()),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "prediction_diagnostics": prediction,
        "method_mean_metrics": method_means.to_dict(orient="index"),
        "success_criteria": success,
        "scientific_success": scientific_success,
        "best_found_archive_row_count": len(archive),
        "pareto_core_row_count": int((archive["quality_layer"] == "pareto_core").sum()),
        "near_pareto_row_count": int((archive["quality_layer"] == "near_pareto").sum()),
        "strict_evaluator_is_final_authority": True,
        "eleven_node_used_for_training_or_tuning_before_reveal": False,
        "post_reveal_n11_retuning_performed": False,
        "claim_scope": "prospective_eleven_node_best_found_under_frozen_budget_and_candidate_ranges",
        "global_eleven_node_pareto_claim_allowed": False,
        "weighted_composite_score_used": False,
    }
    write_json_atomic(audit_path, audit)
    artifact_paths.append(audit_path)
    sources = (
        protocol_path,
        candidate_path,
        root / "results/logs/step59_eleven_node_preregistration_manifest.json",
        root / "src/ooda_topology/predictor_v2/large_scale_evolution.py",
        root / "src/ooda_topology/predictor_v2/step59.py",
        root / "scripts/run_step59_eleven_node_blind.py",
        root / "tests/test_step59_eleven_node_blind.py",
        *artifact_paths,
    )
    artifacts = {path.relative_to(root).as_posix(): sha256_file(path) for path in sources}
    manifest_path = root / f"results/logs/step59_eleven_blind_{tag}_manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "manifest_version": "1.0.0",
            "version": STEP59_REVEAL_VERSION,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "scientific_success": scientific_success,
            "claim_scope": audit["claim_scope"],
            "global_eleven_node_pareto_claim_allowed": False,
            "weighted_composite_score_used": False,
        },
    )
    return {**audit, "audit_path": str(audit_path), "manifest_path": str(manifest_path)}


__all__ = [
    "EDGE_BUDGETS",
    "FORMAL_METHODS",
    "FORMAL_SEEDS",
    "STEP59_PREREG_VERSION",
    "STEP59_REVEAL_VERSION",
    "eleven_node_conditions",
    "generate_root_free_pool",
    "preregister_step59",
    "run_step59_blind",
    "select_representative_configurations",
]
