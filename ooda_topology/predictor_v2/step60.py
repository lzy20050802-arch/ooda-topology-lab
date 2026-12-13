"""Preregistered 15/20-node frozen-budget extension for Predictor v2."""

from __future__ import annotations

import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import Final, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ooda_topology.analysis import TopologyObjectiveRecord
from ooda_topology.core import (
    OODAConfiguration,
    build_configuration_id,
    generate_allowed_edges,
    is_root_reachable,
    iter_ooda_configurations,
    normalize_edges,
)
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.evolution import EvaluatedIndividual, nondominated_fronts
from ooda_topology.cross_scale.near_pareto import label_condition_quality_layers
from ooda_topology.cross_scale.protocol import (
    GenerationCondition,
    StrictObjectiveMetrics,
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
    RootFreeNSGA2Result,
    _digest,
    _environmental_selection,
)
from ooda_topology.predictor_v2.pipeline import _write_csv_atomic
from ooda_topology.predictor_v2.step59 import (
    FORMAL_METHODS,
    SHARED_METHODS,
    _configuration_from_row,
    _construct_root_free_edges,
    _load_model,
    _normalized,
    _rank_pool,
    _strict_fields,
    _strict_metrics,
    _verify_manifest,
)
from ooda_topology.search import sha256_file, write_json_atomic
from ooda_topology.search.performance_core_factorization import (
    edges_to_performance_core,
)


STEP60_PREREG_VERSION: Final[str] = "step60-large-scale-preregister-1.0.0"
STEP60_REVEAL_VERSION: Final[str] = "step60-large-scale-reveal-1.0.0"
STEP60_LABELED_IDENTITY_VERSION: Final[str] = "step60-large-scale-labeled-identity-1.0.0"
STEP60_LABELED_NSGA2_VERSION: Final[str] = "step60-labeled-root-free-nsga2-1.0.0"
NODE_COUNTS: Final[tuple[int, ...]] = (15, 20)
RATIO_PROFILES: Final[tuple[tuple[float, float, float, float], ...]] = (
    (0.25, 0.25, 0.25, 0.25),
    (0.40, 0.20, 0.20, 0.20),
    (0.20, 0.40, 0.20, 0.20),
    (0.15, 0.20, 0.30, 0.35),
)
EDGE_BUDGETS_BY_SCALE: Final[dict[int, tuple[int, ...]]] = {
    15: (14, 21, 28),
    20: (19, 29, 38),
}
SEEDS_BY_SCALE: Final[dict[int, tuple[int, ...]]] = {
    15: (1501, 1511),
    20: (2003, 2011),
}
POOL_SIZE_PER_ROUTE: Final[int] = 24
STRICT_PREFIX: Final[int] = 12
NSGA2_POPULATION: Final[int] = 8
NSGA2_GENERATION_BUDGET: Final[int] = 192
CALIBRATION_QUANTILE: Final[float] = 0.95
POINT_RMSE_MAXIMUM_BY_SCALE: Final[dict[int, float]] = {15: 0.20, 20: 0.25}


def _labeled_structure(
    condition: GenerationCondition,
    edges: Sequence[tuple[str, str]],
    *,
    route: str,
    seed: int,
    attempt_index: int,
    explanation_tags: tuple[str, ...],
) -> GeneratedStructure:
    """Build a full SHA-256 identity over fixed node labels without orbit enumeration."""

    normalized = normalize_edges(condition.configuration, edges)
    payload = {
        "identity_version": STEP60_LABELED_IDENTITY_VERSION,
        "configuration": list(condition.configuration.configuration_tuple),
        "nodes": list(condition.configuration.canonical_nodes),
        "normalized_labeled_edges": [list(edge) for edge in normalized],
    }
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return GeneratedStructure(
        topology_id=sha256(serialized.encode("utf-8")).hexdigest(),
        canonical_edges=normalized,
        route=route,  # type: ignore[arg-type]
        seed=seed,
        attempt_index=attempt_index,
        explanation_tags=explanation_tags,
    )


def generate_labeled_root_free_pool(
    condition: GenerationCondition,
    *,
    route: str,
    count: int,
    seed: int,
    maximum_attempt_factor: int = 100,
) -> tuple[GeneratedStructure, ...]:
    """Generate deterministic labeled candidates for scales where orbit enumeration explodes."""

    if route not in {"legal_random", "rule_guided"} or count <= 0:
        raise ValueError("Invalid Step60 labeled pool request.")
    selected: dict[str, GeneratedStructure] = {}
    for attempt_index in range(count * maximum_attempt_factor):
        edges = _construct_root_free_edges(
            condition, route=route, seed=seed, attempt_index=attempt_index
        )
        structure = _labeled_structure(
            condition,
            edges,
            route=route,
            seed=seed,
            attempt_index=attempt_index,
            explanation_tags=(
                "target_free_root_tree",
                "root_incoming_excluded",
                "fixed_node_label_identity",
                route,
            ),
        )
        if len(structure.canonical_edges) != condition.edge_budget or any(
            target == condition.configuration.root_node
            for _, target in structure.canonical_edges
        ):
            raise RuntimeError("Step60 labeled candidate changed its edge contract.")
        if not is_root_reachable(condition.configuration, structure.canonical_edges):
            raise RuntimeError("Step60 labeled candidate lost root reachability.")
        selected.setdefault(structure.topology_id, structure)
        if len(selected) == count:
            return tuple(selected.values())
    raise RuntimeError("Unable to fill the Step60 labeled candidate pool.")


def _mutate_labeled_one_edge(
    condition: GenerationCondition,
    parent: GeneratedStructure,
    *,
    seed: int,
    proposal_index: int,
) -> GeneratedStructure | None:
    root = condition.configuration.root_node
    parent_edges = set(parent.canonical_edges)
    removable = sorted(
        parent_edges,
        key=lambda edge: (_digest(seed, proposal_index, "remove", edge), edge),
    )
    addable = sorted(
        (
            edge
            for edge in generate_allowed_edges(condition.configuration)
            if edge[1] != root and edge not in parent_edges
        ),
        key=lambda edge: (_digest(seed, proposal_index, "add", edge), edge),
    )
    for removed in removable:
        for added in addable:
            edges = tuple((parent_edges - {removed}) | {added})
            if not is_root_reachable(condition.configuration, edges):
                continue
            return _labeled_structure(
                condition,
                edges,
                route="rule_guided",
                seed=seed,
                attempt_index=proposal_index,
                explanation_tags=(
                    "nsga2_one_edge_exchange",
                    "root_incoming_excluded",
                    "fixed_node_label_identity",
                ),
            )
    return None


def run_labeled_root_free_nsga2(
    condition: GenerationCondition,
    *,
    strict_budget: int,
    population_size: int,
    generation_candidate_budget: int,
    seed: int,
    evaluator,
    initial_pool_factory,
) -> RootFreeNSGA2Result:
    """Run exact-budget NSGA-II using the frozen Step60 labeled identity."""

    if strict_budget < 2 or population_size < 2:
        raise ValueError("Strict budget and population size must be at least two.")
    population_size = min(population_size, strict_budget)
    if generation_candidate_budget < strict_budget:
        raise ValueError("Generation budget must cover every strict evaluation.")
    random_count = population_size // 2
    initial = initial_pool_factory("legal_random", random_count, seed) + initial_pool_factory(
        "rule_guided", population_size - random_count, seed
    )
    by_id = {item.topology_id: item for item in initial}
    if len(by_id) != population_size:
        raise RuntimeError("Step60 NSGA-II initialization identities are not unique.")
    evaluated: list[EvaluatedIndividual] = [
        EvaluatedIndividual(
            structure=structure,
            metrics=evaluator(structure),
            evaluation_index=index,
            generation=0,
        )
        for index, structure in enumerate(by_id.values())
    ]
    seen = set(by_id)
    population = _environmental_selection(evaluated, population_size)
    proposal_index = 0
    generation = 1
    generated = len(seen)
    while len(evaluated) < strict_budget:
        target = min(population_size, strict_budget - len(evaluated))
        offspring: list[GeneratedStructure] = []
        while len(offspring) < target and generated < generation_candidate_budget:
            parent_index = int.from_bytes(
                _digest(seed, generation, proposal_index, "parent")[:8], "big"
            ) % len(population)
            child = _mutate_labeled_one_edge(
                condition,
                population[parent_index].structure,
                seed=seed,
                proposal_index=proposal_index,
            )
            proposal_index += 1
            generated += 1
            if child is None or child.topology_id in seen:
                continue
            seen.add(child.topology_id)
            offspring.append(child)
        if len(offspring) < target:
            for fallback_round in range(16):
                fill = initial_pool_factory(
                    "legal_random",
                    target,
                    seed + 10_003 * generation + fallback_round,
                )
                for child in fill:
                    generated += 1
                    if child.topology_id in seen:
                        continue
                    seen.add(child.topology_id)
                    offspring.append(child)
                    if len(offspring) == target:
                        break
                if len(offspring) == target:
                    break
        if len(offspring) != target:
            raise RuntimeError("Step60 NSGA-II exhausted its candidate budget.")
        new_items = [
            EvaluatedIndividual(
                structure=child,
                metrics=evaluator(child),
                evaluation_index=len(evaluated) + index,
                generation=generation,
            )
            for index, child in enumerate(offspring)
        ]
        evaluated.extend(new_items)
        population = _environmental_selection(
            population + tuple(new_items), population_size
        )
        generation += 1
    return RootFreeNSGA2Result(
        condition=condition,
        seed=seed,
        strict_budget=strict_budget,
        generated_candidate_count=generated,
        evaluated=tuple(evaluated),
        archive=nondominated_fronts(evaluated)[0],
        version=STEP60_LABELED_NSGA2_VERSION,
    )


def select_ratio_configurations(
    node_count: int,
) -> tuple[OODAConfiguration, ...]:
    """Choose deterministic configurations nearest four frozen role profiles."""

    if node_count not in NODE_COUNTS:
        raise ValueError("Step60 only preregisters 15 and 20 nodes.")
    candidates = list(iter_ooda_configurations(node_count))
    selected: list[OODAConfiguration] = []
    for target in RATIO_PROFILES:
        chosen = min(
            (item for item in candidates if item not in selected),
            key=lambda item: (
                sum(
                    abs(item.configuration_tuple[index] / node_count - target[index])
                    for index in range(4)
                ),
                item.configuration_tuple,
            ),
        )
        selected.append(chosen)
    return tuple(selected)


def large_scale_conditions() -> tuple[GenerationCondition, ...]:
    return tuple(
        GenerationCondition(node_count, configuration, edge_budget)
        for node_count in NODE_COUNTS
        for configuration in select_ratio_configurations(node_count)
        for edge_budget in EDGE_BUDGETS_BY_SCALE[node_count]
    )


def calibrated_q95_widths(
    node_count: int, base_q95: Sequence[float]
) -> tuple[float, float, float]:
    """Inflate n11 absolute transformed residual q95 by follower-count ratio."""

    if node_count not in NODE_COUNTS or len(base_q95) != 3:
        raise ValueError("Invalid Step60 calibration request.")
    scale = sqrt((node_count - 1) / 10.0)
    result = tuple(float(value) * scale for value in base_q95)
    if any(not np.isfinite(value) or value <= 0.0 for value in result):
        raise ValueError("Calibration widths must be positive and finite.")
    return result  # type: ignore[return-value]


def _step59_residual_q95(root: Path) -> tuple[tuple[float, float, float], int]:
    _verify_manifest(root, "results/logs/step59_eleven_blind_formal_v1_manifest.json")
    path = root / "results/tables/step59_eleven_strict_formal_v1.parquet"
    frame = pd.read_parquet(path)
    selected = (
        frame.loc[frame["predicted_R1"].notna()]
        .sort_values(["topology_id", "condition_id", "seed"], kind="stable")
        .drop_duplicates(["condition_id", "seed", "topology_id"])
    )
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
    q95 = tuple(
        float(value)
        for value in np.quantile(
            np.abs(prediction - truth), CALIBRATION_QUANTILE, axis=0
        )
    )
    return q95, len(selected)  # type: ignore[return-value]


def _condition_id(condition: GenerationCondition) -> str:
    return f"{condition.configuration_id}_M{condition.edge_budget:03d}"


def _candidate_rows(
    condition: GenerationCondition,
    *,
    seed: int,
    model: PerObjectivePredictor,
    calibration_widths: tuple[float, float, float],
) -> list[dict[str, object]]:
    route_batches = {
        route: generate_labeled_root_free_pool(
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
    rankings, predictions = _rank_pool(condition, candidates, model=model, seed=seed)
    positions = {
        method: {
            topology_id: index + 1 for index, topology_id in enumerate(ranking)
        }
        for method, ranking in rankings.items()
    }
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        root_inputs, core_code = edges_to_performance_core(
            condition.configuration, candidate.canonical_edges
        )
        if root_inputs != 0 or core_code.bit_count() != condition.edge_budget:
            raise RuntimeError("Step60 candidate is not a complete root-free core.")
        predicted = predictions[candidate.topology_id]
        row: dict[str, object] = {
            "condition_id": _condition_id(condition),
            "node_count": condition.node_count,
            "configuration_id": condition.configuration_id,
            "configuration_tuple": ",".join(
                map(str, condition.configuration.configuration_tuple)
            ),
            "edge_budget": condition.edge_budget,
            "seed": seed,
            "topology_id": candidate.topology_id,
            "canonical_core_code_hex": format(core_code, "x"),
            "canonical_edges_json": json.dumps(
                [list(edge) for edge in candidate.canonical_edges], separators=(",", ":")
            ),
            "identity_semantics": STEP60_LABELED_IDENTITY_VERSION,
            "source_routes": ",".join(sorted(sources[candidate.topology_id])),
            "predicted_R1": predicted[0],
            "predicted_T_0.02_math": predicted[1],
            "predicted_J_wc": predicted[2],
            "calibrated_abs_transformed_q95_R1": calibration_widths[0],
            "calibrated_abs_transformed_q95_T": calibration_widths[1],
            "calibrated_abs_transformed_q95_J": calibration_widths[2],
            "model_id": model.model_id,
        }
        for method in SHARED_METHODS:
            rank = positions[method][candidate.topology_id]
            row[f"rank__{method}"] = rank
            row[f"selected__{method}"] = rank <= STRICT_PREFIX
        rows.append(row)
    return rows


def preregister_step60(project_root: str | Path) -> dict[str, object]:
    """Freeze n15/n20 identities and rules before any strict target access."""

    root = Path(project_root).resolve()
    checkpoint_root = root / "data/intermediate/step60_large_scale_v1"
    if checkpoint_root.exists() and any(checkpoint_root.rglob("*.json")):
        raise RuntimeError("Step60 strict checkpoints already exist; preregistration is sealed.")
    if (root / "results/tables/step60_large_scale_strict_formal_v1.parquet").exists():
        raise RuntimeError("Step60 strict result already exists before preregistration.")
    protected = {
        "step57": _verify_manifest(
            root, "results/logs/step57_v2_training_data_manifest.json"
        ),
        "step58": _verify_manifest(
            root, "results/logs/step58_predictor_v2_manifest.json"
        ),
        "step58_1": _verify_manifest(
            root, "results/logs/step58_1_per_objective_manifest.json"
        ),
        "step59_reveal": _verify_manifest(
            root, "results/logs/step59_eleven_blind_formal_v1_manifest.json"
        ),
        "step59_gate": _verify_manifest(
            root, "results/logs/step59_completion_gate_manifest.json"
        ),
    }
    model = _load_model(root)
    base_q95, calibration_rows = _step59_residual_q95(root)
    calibration_by_scale = {
        node_count: calibrated_q95_widths(node_count, base_q95)
        for node_count in NODE_COUNTS
    }
    rows: list[dict[str, object]] = []
    for condition in large_scale_conditions():
        for seed in SEEDS_BY_SCALE[condition.node_count]:
            rows.extend(
                _candidate_rows(
                    condition,
                    seed=seed,
                    model=model,
                    calibration_widths=calibration_by_scale[condition.node_count],
                )
            )
    frame = pd.DataFrame(rows).sort_values(
        ["node_count", "condition_id", "seed", "topology_id"], kind="stable"
    ).reset_index(drop=True)
    strict_columns = {
        "single_edge_failure_retention_R1",
        "strict_settling_time_T_0.02_math",
        "worst_case_error_energy_J_wc",
    }
    if strict_columns & set(frame.columns):
        raise RuntimeError("15/20-node truth leaked into Step60 preregistration.")
    candidate_path = (
        root
        / "data/topology_library/step60_large_scale_preregistered_candidates_v1.parquet"
    )
    _write_dataframe_atomic(frame, candidate_path)
    protocol_path = root / "configs/step60_large_scale_protocol_v1.json"
    model_path = (
        root
        / "results/models/step58_1_per_objective_v1/per_objective_predictor.json"
    )
    conditions = large_scale_conditions()
    protocol = {
        "protocol_version": STEP60_PREREG_VERSION,
        "interpretation": "frozen_budget_n15_n20_best_found_extension",
        "node_counts": list(NODE_COUNTS),
        "configuration_selection": {
            "method": "nearest_to_four_frozen_role_ratio_profiles",
            "ratio_profiles": [list(item) for item in RATIO_PROFILES],
            "by_scale": {
                str(node_count): [
                    {
                        "configuration_id": build_configuration_id(configuration),
                        "configuration_tuple": list(configuration.configuration_tuple),
                    }
                    for configuration in select_ratio_configurations(node_count)
                ]
                for node_count in NODE_COUNTS
            },
            "edge_budgets_by_scale": {
                str(key): list(value) for key, value in EDGE_BUDGETS_BY_SCALE.items()
            },
            "condition_count": len(conditions),
        },
        "seeds_by_scale": {
            str(key): list(value) for key, value in SEEDS_BY_SCALE.items()
        },
        "condition_seed_count": sum(
            len(SEEDS_BY_SCALE[condition.node_count]) for condition in conditions
        ),
        "candidate_pool": {
            "routes": ["legal_random", "rule_guided"],
            "pool_size_per_route": POOL_SIZE_PER_ROUTE,
            "root_incoming_edges_allowed": False,
            "candidate_identity_row_count": len(frame),
            "candidate_table_sha256": sha256_file(candidate_path),
            "identity_version": STEP60_LABELED_IDENTITY_VERSION,
            "identity_semantics": "fixed_node_labels_with_normalized_allowed_edge_order",
            "within_role_orbit_deduplication": False,
            "reason": "exact layer-permutation orbit enumeration is not scalable at n15/n20",
        },
        "shared_pool_methods": list(SHARED_METHODS),
        "formal_methods": list(FORMAL_METHODS),
        "strict_prefix_per_method": STRICT_PREFIX,
        "evolution": {
            "algorithm": "root_free_constrained_nsga2",
            "version": STEP60_LABELED_NSGA2_VERSION,
            "strict_budget": STRICT_PREFIX,
            "population_size": NSGA2_POPULATION,
            "generation_candidate_budget": NSGA2_GENERATION_BUDGET,
            "adaptive_strict_labels_fully_charged": True,
        },
        "point_predictor": {
            "model_id": model.model_id,
            "model_sha256": sha256_file(model_path),
            "training_scales": [4, 5, 6, 7],
            "n11_used_for_point_fit_or_selection": False,
            "status": "zero_shot_frozen_before_n11_reveal",
        },
        "uncertainty_calibration": {
            "route": "progressive_history_interval_only",
            "source_scale": 11,
            "source_unique_prediction_count": calibration_rows,
            "absolute_transformed_residual_quantile": CALIBRATION_QUANTILE,
            "base_q95_R1_T_J": list(base_q95),
            "inflation_formula": "base_q95 * sqrt((node_count-1)/10)",
            "widths_by_scale": {
                str(key): list(value) for key, value in calibration_by_scale.items()
            },
            "point_predictions_modified": False,
            "step59_reveal_table_sha256": sha256_file(
                root / "results/tables/step59_eleven_strict_formal_v1.parquet"
            ),
        },
        "strict_evaluator_version": STRICT_CORE_EVALUATOR_VERSION,
        "strict_evaluator_is_final_authority": True,
        "success_criteria": {
            "all_condition_seed_method_budgets_complete": True,
            "point_mean_transformed_rmse_maximum_by_scale": {
                str(key): value for key, value in POINT_RMSE_MAXIMUM_BY_SCALE.items()
            },
            "ml_or_fusion_coverage_noninferior_to_random_by_scale_tolerance": 0.05,
            "at_least_two_positive_objective_spearman_by_scale": True,
            "mean_calibrated_q95_coverage_minimum_by_scale": 0.80,
            "failure_response": "report_without_n15_n20_retuning",
        },
        "global_n15_n20_pareto_claim_allowed": False,
        "universal_winner_claim_allowed": False,
        "weighted_composite_score_allowed": False,
        "n15_n20_labels_available_at_freeze": False,
    }
    write_json_atomic(protocol_path, protocol)
    audit_path = root / "results/logs/step60_large_scale_preregistration_audit.json"
    grouped = frame.groupby(["node_count", "condition_id", "seed"]).size()
    audit = {
        "completion_status": "step60_preregistration_complete",
        "version": STEP60_PREREG_VERSION,
        "condition_count": len(conditions),
        "condition_seed_count": len(grouped),
        "candidate_identity_row_count": len(frame),
        "unique_topology_count": int(frame["topology_id"].nunique()),
        "pool_size_per_condition_seed_minimum": int(grouped.min()),
        "pool_size_per_condition_seed_maximum": int(grouped.max()),
        "strict_label_column_count": len(strict_columns & set(frame.columns)),
        "n15_n20_labels_available_at_freeze": False,
        "point_model_id": model.model_id,
        "point_model_modified_using_n11": False,
        "uncertainty_calibration_uses_n11_progressive_history": True,
        "protected_manifest_counts": protected,
        "global_n15_n20_pareto_claim_allowed": False,
        "weighted_composite_score_used": False,
    }
    write_json_atomic(audit_path, audit)
    sources = (
        root / "results/logs/step59_completion_gate_manifest.json",
        model_path,
        root / "src/ooda_topology/predictor_v2/large_scale_evolution.py",
        root / "src/ooda_topology/predictor_v2/step60.py",
        root / "scripts/freeze_step60_large_scale.py",
        root / "scripts/run_step60_large_scale.py",
        root / "tests/test_step60_large_scale.py",
        root / "docs/STEP60_LARGE_SCALE_EXTENSION.md",
        candidate_path,
        protocol_path,
        audit_path,
    )
    artifacts = {
        path.relative_to(root).as_posix(): sha256_file(path) for path in sources
    }
    manifest_path = root / "results/logs/step60_large_scale_preregistration_manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "manifest_version": "1.0.0",
            "version": STEP60_PREREG_VERSION,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "candidate_table_sha256": sha256_file(candidate_path),
            "n15_n20_labels_available_at_freeze": False,
            "global_n15_n20_pareto_claim_allowed": False,
        },
    )
    return {**audit, "audit_path": str(audit_path), "manifest_path": str(manifest_path)}


def _evaluate_group(
    part: pd.DataFrame,
    *,
    cache: dict[tuple[int, int], CoreObjectiveRecord],
) -> dict[str, object]:
    first = part.iloc[0]
    configuration = _configuration_from_row(first)
    node_count = int(first["node_count"])
    condition = GenerationCondition(node_count, configuration, int(first["edge_budget"]))
    follower_count = node_count - 1
    seed = int(first["seed"])
    selected_mask = np.zeros(len(part), dtype=bool)
    for method in SHARED_METHODS:
        selected_mask |= part[f"selected__{method}"].astype(bool).to_numpy()
    selected = part.loc[selected_mask]
    records: dict[str, CoreObjectiveRecord] = {}

    def evaluate_code(topology_id: str, code: int) -> CoreObjectiveRecord:
        key = (follower_count, code)
        record = cache.get(key)
        if record is None:
            record = evaluate_core_objectives(topology_id, code, follower_count)
            cache[key] = record
        if record.edge_count != condition.edge_budget:
            raise RuntimeError("Step60 strict core edge count changed.")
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
            raise RuntimeError("A Step60 shared strict prefix changed.")
        for row in chosen.to_dict("records"):
            method_rows.append(
                {
                    **row,
                    "method": method,
                    "method_rank": int(row[f"rank__{method}"]),
                    "evaluation_generation": None,
                    "evaluation_index": int(row[f"rank__{method}"]) - 1,
                    **_strict_fields(records[str(row["topology_id"])]),
                }
            )

    def initial_factory(
        route: str, count: int, local_seed: int
    ) -> tuple[GeneratedStructure, ...]:
        return generate_labeled_root_free_pool(
            condition, route=route, count=count, seed=local_seed
        )

    def evaluator(structure: GeneratedStructure) -> StrictObjectiveMetrics:
        root_inputs, code = edges_to_performance_core(
            condition.configuration, structure.canonical_edges
        )
        if root_inputs != 0 or code.bit_count() != condition.edge_budget:
            raise RuntimeError("Step60 evolution violated the root-free contract.")
        return _strict_metrics(evaluate_code(structure.topology_id, code))

    evolution = run_labeled_root_free_nsga2(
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
            raise RuntimeError("Step60 evolution result has a root incoming edge.")
        record = cache[(follower_count, code)]
        method_rows.append(
            {
                "condition_id": str(first["condition_id"]),
                "node_count": node_count,
                "configuration_id": condition.configuration_id,
                "configuration_tuple": str(first["configuration_tuple"]),
                "edge_budget": condition.edge_budget,
                "seed": seed,
                "topology_id": item.structure.topology_id,
                "canonical_core_code_hex": format(code, "x"),
                "canonical_edges_json": json.dumps(
                    [list(edge) for edge in item.structure.canonical_edges],
                    separators=(",", ":"),
                ),
                "identity_semantics": STEP60_LABELED_IDENTITY_VERSION,
                "source_routes": "root_free_nsga2",
                "predicted_R1": None,
                "predicted_T_0.02_math": None,
                "predicted_J_wc": None,
                "calibrated_abs_transformed_q95_R1": None,
                "calibrated_abs_transformed_q95_T": None,
                "calibrated_abs_transformed_q95_J": None,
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
        "node_count": node_count,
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


def _method_summary(strict: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (condition_id, seed), group in strict.groupby(
        ["condition_id", "seed"], sort=True
    ):
        unique = group.sort_values(["topology_id", "method"], kind="stable").drop_duplicates(
            "topology_id"
        )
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
            selected = group.loc[group["method"].eq(method)].drop_duplicates(
                "topology_id"
            )
            if len(selected) != STRICT_PREFIX:
                raise RuntimeError("A Step60 method did not consume its strict budget.")
            method_normalized = _normalized(_costs(selected), union_costs)
            selected_ids = set(selected["topology_id"].astype(str))
            hits = len(selected_ids & front_ids)
            method_hv = hypervolume_3d_minimized(method_normalized)
            rows.append(
                {
                    "condition_id": condition_id,
                    "seed": int(seed),
                    "node_count": int(selected.iloc[0]["node_count"]),
                    "configuration_id": str(selected.iloc[0]["configuration_id"]),
                    "edge_budget": int(selected.iloc[0]["edge_budget"]),
                    "method": method,
                    "strict_budget": STRICT_PREFIX,
                    "joint_union_unique_count": len(unique),
                    "joint_front_count": len(front_ids),
                    "joint_front_hits": hits,
                    "joint_front_precision": hits / STRICT_PREFIX,
                    "joint_front_coverage": hits / len(front_ids),
                    "normalized_hypervolume": method_hv,
                    "normalized_hypervolume_ratio_to_union": (
                        0.0 if union_hv == 0.0 else method_hv / union_hv
                    ),
                    "coverage_indicator_to_joint_front": coverage_indicator(
                        method_normalized, front_normalized
                    ),
                    "additive_epsilon_to_joint_front": additive_epsilon_indicator(
                        method_normalized, front_normalized
                    ),
                    "strict_best_R1": float(
                        selected["single_edge_failure_retention_R1"].max()
                    ),
                    "strict_best_T_0.02_math": float(
                        selected["strict_settling_time_T_0.02_math"].min()
                    ),
                    "strict_best_J_wc": float(
                        selected["worst_case_error_energy_J_wc"].min()
                    ),
                }
            )
    return pd.DataFrame(rows)


def _prediction_diagnostics(strict: pd.DataFrame) -> dict[str, object]:
    result: dict[str, object] = {}
    for node_count, scale_frame in strict.groupby("node_count", sort=True):
        selected = (
            scale_frame.loc[scale_frame["predicted_R1"].notna()]
            .sort_values(["topology_id", "condition_id", "seed"], kind="stable")
            .drop_duplicates(["condition_id", "seed", "topology_id"])
        )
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
        widths = np.column_stack(
            tuple(
                selected[column].to_numpy(float)
                for column in (
                    "calibrated_abs_transformed_q95_R1",
                    "calibrated_abs_transformed_q95_T",
                    "calibrated_abs_transformed_q95_J",
                )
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
                "transformed_rmse": float(
                    np.sqrt(np.mean(np.square(residual[:, index])))
                ),
                "spearman": spearman,
                "calibrated_q95_coverage": float(
                    np.mean(np.abs(residual[:, index]) <= widths[:, index])
                ),
            }
        result[str(int(node_count))] = {
            "strict_unique_prediction_count": len(selected),
            "objectives": metrics,
            "mean_transformed_rmse": float(
                np.mean(
                    [
                        metrics[name]["transformed_rmse"]  # type: ignore[index]
                        for name in OBJECTIVE_NAMES
                    ]
                )
            ),
            "mean_calibrated_q95_coverage": float(
                np.mean(
                    [
                        metrics[name]["calibrated_q95_coverage"]  # type: ignore[index]
                        for name in OBJECTIVE_NAMES
                    ]
                )
            ),
            "positive_spearman_objective_count": positive,
        }
    return result


def _archive(strict: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    archive_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for condition_id, part in strict.groupby("condition_id", sort=True):
        unique = part.sort_values(
            ["topology_id", "seed", "method"], kind="stable"
        ).drop_duplicates("topology_id")
        first = unique.iloc[0]
        node_count = int(first["node_count"])
        row_by_id: dict[str, dict[str, object]] = {}
        records: list[TopologyObjectiveRecord] = []
        for row in unique.to_dict("records"):
            topology_id = str(row["topology_id"])
            records.append(
                TopologyObjectiveRecord(
                    topology_id=topology_id,
                    readable_id=f"{condition_id}_{topology_id[:12]}",
                    node_count=node_count,
                    configuration_id=str(row["configuration_id"]),
                    edge_count=int(row["edge_budget"]),
                    survival_numerator=int(row["single_edge_survive_count"]),
                    survival_denominator=int(row["single_edge_survival_total"]),
                    settling_time=float(row["strict_settling_time_T_0.02_math"]),
                    worst_case_error_energy=float(row["worst_case_error_energy_J_wc"]),
                )
            )
            row_by_id[topology_id] = row
        layers = label_condition_quality_layers(tuple(records))
        core_ids = set(layers.pareto_core_ids)
        near_ids = set(layers.near_pareto_ids)
        high_quality_ids = sorted(core_ids | near_ids)
        high_quality = unique.loc[unique["topology_id"].isin(high_quality_ids)].copy()
        normalized = _normalized(_costs(high_quality), _costs(high_quality))
        balanced_order = sorted(
            range(len(high_quality)),
            key=lambda index: (
                float(np.max(normalized[index])),
                float(normalized[index, 0]),
                float(normalized[index, 1]),
                float(normalized[index, 2]),
                str(high_quality.iloc[index]["topology_id"]),
            ),
        )
        task_ids = {
            str(high_quality.iloc[balanced_order[0]]["topology_id"])
        } if balanced_order else set()
        for topology_id in sorted(core_ids | near_ids):
            archive_rows.append(
                {
                    **row_by_id[topology_id],
                    "quality_layer": (
                        "pareto_core" if topology_id in core_ids else "near_pareto"
                    ),
                    "is_task_representative": topology_id in task_ids,
                    "claim_scope": "n15_n20_best_found_under_frozen_budget",
                }
            )
        summaries.append(
            {
                "condition_id": condition_id,
                "node_count": node_count,
                "strict_union_unique_count": len(records),
                "pareto_core_count": len(core_ids),
                "near_pareto_count": len(near_ids),
                "task_representative_count": len(task_ids),
            }
        )
    return pd.DataFrame(archive_rows), pd.DataFrame(summaries)


def run_step60_strict(
    project_root: str | Path, *, tag: str = "formal_v1"
) -> dict[str, object]:
    """Execute and seal the preregistered 15/20-node strict experiment."""

    started = perf_counter()
    root = Path(project_root).resolve()
    _verify_manifest(
        root, "results/logs/step60_large_scale_preregistration_manifest.json"
    )
    protocol_path = root / "configs/step60_large_scale_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    candidate_path = (
        root
        / "data/topology_library/step60_large_scale_preregistered_candidates_v1.parquet"
    )
    if sha256_file(candidate_path) != protocol["candidate_pool"]["candidate_table_sha256"]:
        raise RuntimeError("Step60 preregistered candidate table changed.")
    candidates = pd.read_parquet(candidate_path)
    groups = list(
        candidates.groupby(["node_count", "condition_id", "seed"], sort=True)
    )
    if len(groups) != int(protocol["condition_seed_count"]):
        raise RuntimeError("Step60 condition-seed coverage changed.")
    checkpoint_root = root / f"data/intermediate/step60_large_scale_v1/{tag}"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    contract = {
        "version": STEP60_REVEAL_VERSION,
        "protocol_sha256": sha256_file(protocol_path),
        "candidate_table_sha256": sha256_file(candidate_path),
        "preregistration_manifest_sha256": sha256_file(
            root / "results/logs/step60_large_scale_preregistration_manifest.json"
        ),
        "strict_evaluator_version": STRICT_CORE_EVALUATOR_VERSION,
        "runner_source_sha256": sha256_file(
            root / "src/ooda_topology/predictor_v2/step60.py"
        ),
    }
    cache: dict[tuple[int, int], CoreObjectiveRecord] = {}
    all_rows: list[dict[str, object]] = []
    computed = resumed = 0
    for index, ((node_count, condition_id, seed), part) in enumerate(groups):
        checkpoint = checkpoint_root / (
            f"{condition_id}_S{int(seed):04d}.json"
        )
        if checkpoint.is_file():
            payload = json.loads(checkpoint.read_text(encoding="utf-8-sig"))
            if (
                payload.get("checkpoint_contract") == contract
                and payload.get("result", {}).get("completion_status") == "complete"
            ):
                result = payload["result"]
                resumed += 1
            else:
                raise RuntimeError("Step60 checkpoint contract mismatch.")
        else:
            result = _evaluate_group(part, cache=cache)
            write_json_atomic(
                checkpoint, {"checkpoint_contract": contract, "result": result}
            )
            computed += 1
        all_rows.extend(result["method_rows"])
        print(
            f"Step60 n{int(node_count)} strict {index + 1}/{len(groups)} "
            f"computed={computed} resumed={resumed}",
            flush=True,
        )
    strict = pd.DataFrame(all_rows).sort_values(
        ["node_count", "condition_id", "seed", "method", "method_rank", "topology_id"],
        kind="stable",
    ).reset_index(drop=True)
    summary = _method_summary(strict)
    prediction = _prediction_diagnostics(strict)
    archive, archive_summary = _archive(strict)
    method_means = (
        summary.groupby(["node_count", "method"], sort=True)[
            ["joint_front_coverage", "normalized_hypervolume_ratio_to_union"]
        ]
        .mean()
        .reset_index()
    )
    per_scale_success: dict[str, dict[str, bool]] = {}
    for node_count in NODE_COUNTS:
        metrics = prediction[str(node_count)]
        means = method_means.loc[method_means["node_count"].eq(node_count)].set_index(
            "method"
        )
        random_coverage = float(means.loc["legal_random", "joint_front_coverage"])
        selected_coverage = max(
            float(means.loc["step58_1_hybrid_ml", "joint_front_coverage"]),
            float(means.loc["step58_1_hybrid_fusion", "joint_front_coverage"]),
        )
        per_scale_success[str(node_count)] = {
            "point_rmse_within_frozen_limit": bool(
                metrics["mean_transformed_rmse"]
                <= POINT_RMSE_MAXIMUM_BY_SCALE[node_count]
            ),
            "ml_or_fusion_coverage_noninferior_to_random": bool(
                selected_coverage >= random_coverage - 0.05
            ),
            "at_least_two_positive_spearman": bool(
                metrics["positive_spearman_objective_count"] >= 2
            ),
            "mean_calibrated_q95_coverage_at_least_0_80": bool(
                metrics["mean_calibrated_q95_coverage"] >= 0.80
            ),
        }
    all_budgets_complete = bool(
        (summary["strict_budget"] == STRICT_PREFIX).all()
        and len(summary) == len(groups) * len(FORMAL_METHODS)
    )
    scientific_success = all_budgets_complete and all(
        all(values.values()) for values in per_scale_success.values()
    )
    output_frames = (
        (strict, root / f"results/tables/step60_large_scale_strict_{tag}.parquet"),
        (
            summary,
            root / f"results/tables/step60_large_scale_method_summary_{tag}.parquet",
        ),
        (
            archive,
            root / f"data/topology_library/step60_large_scale_best_found_{tag}.parquet",
        ),
        (
            archive_summary,
            root / f"results/tables/step60_large_scale_archive_summary_{tag}.parquet",
        ),
    )
    artifact_paths: list[Path] = []
    for frame, parquet_path in output_frames:
        _write_dataframe_atomic(frame, parquet_path)
        csv_path = parquet_path.with_suffix(".csv")
        _write_csv_atomic(frame, csv_path)
        artifact_paths.extend((parquet_path, csv_path))
    audit_path = root / f"results/logs/step60_large_scale_{tag}_audit.json"
    scale_counts = {
        str(node_count): {
            "strict_method_rows": int(strict["node_count"].eq(node_count).sum()),
            "strict_unique_topologies": int(
                strict.loc[strict["node_count"].eq(node_count), "topology_id"].nunique()
            ),
            "archive_rows": int(archive["node_count"].eq(node_count).sum()),
            "pareto_core_rows": int(
                (
                    archive["node_count"].eq(node_count)
                    & archive["quality_layer"].eq("pareto_core")
                ).sum()
            ),
            "near_pareto_rows": int(
                (
                    archive["node_count"].eq(node_count)
                    & archive["quality_layer"].eq("near_pareto")
                ).sum()
            ),
        }
        for node_count in NODE_COUNTS
    }
    audit = {
        "completion_status": "step60_large_scale_complete",
        "version": STEP60_REVEAL_VERSION,
        "elapsed_seconds": perf_counter() - started,
        "condition_count": len(large_scale_conditions()),
        "condition_seed_count": len(groups),
        "method_count": len(FORMAL_METHODS),
        "strict_method_row_count": len(strict),
        "strict_unique_topology_count": int(strict["topology_id"].nunique()),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "prediction_diagnostics_by_scale": prediction,
        "method_mean_metrics_by_scale": method_means.to_dict(orient="records"),
        "all_method_budgets_complete": all_budgets_complete,
        "success_criteria_by_scale": per_scale_success,
        "scientific_success": scientific_success,
        "scale_counts": scale_counts,
        "strict_evaluator_is_final_authority": True,
        "n15_n20_used_for_training_or_tuning_before_reveal": False,
        "post_reveal_n15_n20_retuning_performed": False,
        "point_predictor_modified_using_n11": False,
        "uncertainty_layer_uses_n11_progressive_history": True,
        "claim_scope": "n15_n20_best_found_under_frozen_budget_and_candidate_ranges",
        "global_n15_n20_pareto_claim_allowed": False,
        "weighted_composite_score_used": False,
    }
    write_json_atomic(audit_path, audit)
    artifact_paths.append(audit_path)
    sources = (
        protocol_path,
        candidate_path,
        root / "results/logs/step60_large_scale_preregistration_manifest.json",
        root / "src/ooda_topology/predictor_v2/large_scale_evolution.py",
        root / "src/ooda_topology/predictor_v2/step60.py",
        root / "scripts/run_step60_large_scale.py",
        root / "tests/test_step60_large_scale.py",
        *artifact_paths,
    )
    artifacts = {
        path.relative_to(root).as_posix(): sha256_file(path) for path in sources
    }
    manifest_path = root / f"results/logs/step60_large_scale_{tag}_manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "manifest_version": "1.0.0",
            "version": STEP60_REVEAL_VERSION,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "scientific_success": scientific_success,
            "claim_scope": audit["claim_scope"],
            "global_n15_n20_pareto_claim_allowed": False,
            "weighted_composite_score_used": False,
        },
    )
    return {**audit, "audit_path": str(audit_path), "manifest_path": str(manifest_path)}


__all__ = [
    "EDGE_BUDGETS_BY_SCALE",
    "NODE_COUNTS",
    "SEEDS_BY_SCALE",
    "STEP60_PREREG_VERSION",
    "STEP60_REVEAL_VERSION",
    "calibrated_q95_widths",
    "generate_labeled_root_free_pool",
    "large_scale_conditions",
    "preregister_step60",
    "run_labeled_root_free_nsga2",
    "run_step60_strict",
    "select_ratio_configurations",
]
