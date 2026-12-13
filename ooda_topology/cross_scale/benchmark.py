"""Checkpointed fair ground-truth replay for Step55 baseline routes."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter, process_time
from typing import Final, Sequence

import pandas as pd

from ooda_topology.core import (
    OODAConfiguration,
    build_configuration_id,
    iter_ooda_configurations,
)
from ooda_topology.cross_scale.baselines import (
    compute_rule_feature_records,
    generate_candidate_batch,
    rank_legal_random,
    rank_rule_only,
    rank_step53_historical,
)
from ooda_topology.cross_scale.evolution import run_constrained_nsga2
from ooda_topology.cross_scale.ground_truth import (
    GroundTruthCondition,
    discover_ground_truth_conditions,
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


BASELINE_BENCHMARK_VERSION: Final[str] = "step55-baseline-benchmark-1.1.1"
BASELINE_METHODS: Final[tuple[str, ...]] = (
    "legal_random_generation__random_rank",
    "legal_random_generation__step53_historical_rank",
    "rule_guided_generation__random_rank",
    "rule_guided_generation__rule_only_rank",
    "constrained_binary_nsga2",
)


def _configuration_from_id(node_count: int, configuration_id: str) -> OODAConfiguration:
    matches = tuple(
        configuration
        for configuration in iter_ooda_configurations(node_count)
        if build_configuration_id(configuration) == configuration_id
    )
    if len(matches) != 1:
        raise ValueError("Unable to resolve the formal configuration identity.")
    return matches[0]


def _generation_condition(source: GroundTruthCondition) -> GenerationCondition:
    return GenerationCondition(
        node_count=source.node_count,
        configuration=_configuration_from_id(
            source.node_count,
            source.configuration_id,
        ),
        edge_budget=source.edge_budget,
    )


def _budget_checkpoints(strict_budget: int) -> tuple[int, ...]:
    return tuple(
        sorted({value for value in (1, 5, 10, 20, 50, strict_budget) if value <= strict_budget})
    )


def _evaluate_ranking(
    ranking: Sequence[str],
    *,
    strict_budget: int,
    index,
    truth,
) -> ReplayEvaluation:
    evaluated = index.lookup(tuple(ranking[:strict_budget]))
    return evaluate_compact_ranked_replay(
        truth,
        evaluated,
        strict_budget=strict_budget,
        budget_checkpoints=_budget_checkpoints(strict_budget),
    )


def _method_payload(
    method: str,
    evaluation: ReplayEvaluation,
    *,
    generation_candidates: int,
    ranked_candidates: int,
    attempted_candidates: int,
    wall_seconds: float,
    cpu_seconds: float,
) -> dict[str, object]:
    return {
        "method": method,
        "status": "complete",
        "generation_candidates": generation_candidates,
        "ranked_candidates": ranked_candidates,
        "attempted_candidates": attempted_candidates,
        "strict_evaluations": evaluation.strict_budget,
        "wall_seconds": wall_seconds,
        "cpu_seconds": cpu_seconds,
        "evaluation": asdict(evaluation),
    }


def run_baseline_condition_seed(
    project_root: str | Path,
    source: GroundTruthCondition,
    *,
    seed: int,
    generation_cap: int = 256,
    strict_cap: int = 64,
) -> dict[str, object]:
    """Run all M55.3 baselines on one fixed condition and seed."""

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if generation_cap <= 0 or strict_cap <= 0:
        raise ValueError("Benchmark caps must be positive.")
    condition = _generation_condition(source)
    generation_count = (
        1
        if source.topology_count == 1
        else min(
            generation_cap,
            max(2, (source.topology_count + 1) // 2),
        )
    )
    strict_budget = min(strict_cap, generation_count)
    truth = load_condition_compact_truth(project_root, condition)
    index = load_formal_strict_metric_index(project_root, condition)
    if len({truth.topology_count, index.topology_count, source.topology_count}) != 1:
        raise RuntimeError("Formal truth sources disagree on condition size.")

    random_wall_start, random_cpu_start = perf_counter(), process_time()
    random_batch = generate_candidate_batch(
        condition,
        route="legal_random",
        count=generation_count,
        seed=seed,
    )
    random_generation_wall = perf_counter() - random_wall_start
    random_generation_cpu = process_time() - random_cpu_start

    rule_wall_start, rule_cpu_start = perf_counter(), process_time()
    rule_batch = generate_candidate_batch(
        condition,
        route="rule_guided",
        count=generation_count,
        seed=seed,
    )
    rule_generation_wall = perf_counter() - rule_wall_start
    rule_generation_cpu = process_time() - rule_cpu_start

    random_feature_wall, random_feature_cpu = perf_counter(), process_time()
    random_features = compute_rule_feature_records(condition, random_batch.candidates)
    random_feature_wall = perf_counter() - random_feature_wall
    random_feature_cpu = process_time() - random_feature_cpu
    rule_feature_wall, rule_feature_cpu = perf_counter(), process_time()
    rule_features = compute_rule_feature_records(condition, rule_batch.candidates)
    rule_feature_wall = perf_counter() - rule_feature_wall
    rule_feature_cpu = process_time() - rule_feature_cpu

    method_specs = (
        (
            BASELINE_METHODS[0],
            rank_legal_random(random_batch.candidates, seed=seed),
            random_batch.attempted_count,
            random_generation_wall,
            random_generation_cpu,
        ),
        (
            BASELINE_METHODS[1],
            rank_step53_historical(random_features),
            random_batch.attempted_count,
            random_generation_wall + random_feature_wall,
            random_generation_cpu + random_feature_cpu,
        ),
        (
            BASELINE_METHODS[2],
            rank_legal_random(rule_batch.candidates, seed=seed),
            rule_batch.attempted_count,
            rule_generation_wall,
            rule_generation_cpu,
        ),
        (
            BASELINE_METHODS[3],
            rank_rule_only(rule_features),
            rule_batch.attempted_count,
            rule_generation_wall + rule_feature_wall,
            rule_generation_cpu + rule_feature_cpu,
        ),
    )
    methods: dict[str, dict[str, object]] = {}
    fair_results: dict[str, ReplayEvaluation] = {}
    for method, ranking, attempts, wall_seconds, cpu_seconds in method_specs:
        evaluation = _evaluate_ranking(
            ranking,
            strict_budget=strict_budget,
            index=index,
            truth=truth,
        )
        fair_results[method] = evaluation
        methods[method] = _method_payload(
            method,
            evaluation,
            generation_candidates=generation_count,
            ranked_candidates=len(ranking),
            attempted_candidates=attempts,
            wall_seconds=wall_seconds,
            cpu_seconds=cpu_seconds,
        )

    if strict_budget >= 2:
        evolution_wall_start, evolution_cpu_start = perf_counter(), process_time()

        def evaluator(structures):
            return index.lookup(tuple(item.topology_id for item in structures))

        evolution = run_constrained_nsga2(
            condition,
            strict_budget=strict_budget,
            generation_candidate_budget=generation_count,
            seed=seed,
            evaluator=evaluator,
            population_size=min(20, strict_budget),
        )
        evolution_candidates = tuple(
            StrictEvaluatedCandidate(
                topology_id=item.structure.topology_id,
                metrics=item.metrics,
            )
            for item in evolution.evaluated
        )
        evolution_evaluation = evaluate_compact_ranked_replay(
            truth,
            evolution_candidates,
            strict_budget=strict_budget,
            budget_checkpoints=_budget_checkpoints(strict_budget),
        )
        fair_results[BASELINE_METHODS[4]] = evolution_evaluation
        methods[BASELINE_METHODS[4]] = _method_payload(
            BASELINE_METHODS[4],
            evolution_evaluation,
            generation_candidates=evolution.generated_unique_count,
            ranked_candidates=len(evolution.evaluated),
            attempted_candidates=evolution.generated_unique_count,
            wall_seconds=perf_counter() - evolution_wall_start,
            cpu_seconds=process_time() - evolution_cpu_start,
        )
    else:
        methods[BASELINE_METHODS[4]] = {
            "method": BASELINE_METHODS[4],
            "status": "not_applicable_singleton_condition",
            "generation_candidates": 1,
            "ranked_candidates": 1,
            "attempted_candidates": 1,
            "strict_evaluations": 1,
            "wall_seconds": 0.0,
            "cpu_seconds": 0.0,
            "evaluation": None,
        }
    validate_fair_replay_results(fair_results)
    return {
        "completion_status": "complete",
        "benchmark_version": BASELINE_BENCHMARK_VERSION,
        "condition_id": source.condition_id,
        "node_count": source.node_count,
        "configuration_id": source.configuration_id,
        "edge_budget": source.edge_budget,
        "topology_count": source.topology_count,
        "seed": seed,
        "generation_cap": generation_cap,
        "strict_cap": strict_cap,
        "generation_candidates": generation_count,
        "strict_evaluations": strict_budget,
        "methods": methods,
        "fair_replay_contract_validated": True,
        "strict_evaluator_is_final_authority": True,
        "weighted_composite_score_used": False,
    }


def _flatten_results(payloads: Sequence[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for payload in payloads:
        methods = payload["methods"]
        if not isinstance(methods, dict):
            raise TypeError("Benchmark checkpoint methods are malformed.")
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
        for method_name in BASELINE_METHODS:
            method = methods[method_name]
            if not isinstance(method, dict):
                raise TypeError("Benchmark method payload is malformed.")
            evaluation = method["evaluation"]
            summary = {
                **base,
                "method": method_name,
                "status": method["status"],
                "generation_candidates": method["generation_candidates"],
                "ranked_candidates": method["ranked_candidates"],
                "attempted_candidates": method["attempted_candidates"],
                "strict_evaluations": method["strict_evaluations"],
                "wall_seconds": method["wall_seconds"],
                "cpu_seconds": method["cpu_seconds"],
            }
            if evaluation is None:
                summary_rows.append(summary)
                continue
            if not isinstance(evaluation, dict):
                raise TypeError("Benchmark evaluation payload is malformed.")
            final = evaluation["final"]
            if not isinstance(final, dict):
                raise TypeError("Benchmark final metric payload is malformed.")
            summary_rows.append({**summary, **final})
            for point in evaluation["budget_curve"]:
                curve_rows.append({**base, "method": method_name, **point})
    summary_frame = pd.DataFrame(summary_rows).sort_values(
        ["node_count", "configuration_id", "edge_budget", "seed", "method"],
        kind="stable",
    ).reset_index(drop=True)
    curve_frame = pd.DataFrame(curve_rows).sort_values(
        [
            "node_count",
            "configuration_id",
            "edge_budget",
            "seed",
            "method",
            "strict_evaluations",
        ],
        kind="stable",
    ).reset_index(drop=True)
    return summary_frame, curve_frame


def _failed_condition_payload(
    condition: GroundTruthCondition,
    *,
    seed: int,
    generation_cap: int,
    strict_cap: int,
    error: Exception,
) -> dict[str, object]:
    generation_count = (
        1
        if condition.topology_count == 1
        else min(generation_cap, max(2, (condition.topology_count + 1) // 2))
    )
    method_payloads = {
        method: {
            "method": method,
            "status": "condition_failed",
            "generation_candidates": generation_count,
            "ranked_candidates": 0,
            "attempted_candidates": 0,
            "strict_evaluations": 0,
            "wall_seconds": 0.0,
            "cpu_seconds": 0.0,
            "evaluation": None,
        }
        for method in BASELINE_METHODS
    }
    return {
        "completion_status": "failed",
        "benchmark_version": BASELINE_BENCHMARK_VERSION,
        "condition_id": condition.condition_id,
        "node_count": condition.node_count,
        "configuration_id": condition.configuration_id,
        "edge_budget": condition.edge_budget,
        "topology_count": condition.topology_count,
        "seed": seed,
        "generation_cap": generation_cap,
        "strict_cap": strict_cap,
        "generation_candidates": generation_count,
        "strict_evaluations": 0,
        "methods": method_payloads,
        "fair_replay_contract_validated": False,
        "strict_evaluator_is_final_authority": True,
        "weighted_composite_score_used": False,
        "error_type": type(error).__name__,
        "error_message": str(error),
    }


def run_baseline_benchmark(
    project_root: str | Path,
    *,
    evaluation_scales: Sequence[int] = (6, 7),
    seeds: Sequence[int] = (17, 29, 43),
    generation_cap: int = 256,
    strict_cap: int = 64,
    condition_limit: int | None = None,
    tag: str = "formal",
) -> dict[str, object]:
    """Run or resume a deterministic condition/seed checkpoint grid."""

    root = Path(project_root).resolve()
    if not tag or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in tag):
        raise ValueError("tag must use lowercase letters, digits, underscores, or hyphens.")
    scales = tuple(evaluation_scales)
    seed_tuple = tuple(seeds)
    if not scales or len(scales) != len(set(scales)) or any(scale not in {4, 5, 6, 7} for scale in scales):
        raise ValueError("evaluation_scales must be unique values from 4--7.")
    if not seed_tuple or len(seed_tuple) != len(set(seed_tuple)):
        raise ValueError("seeds must be non-empty and unique.")
    suite_path = root / "configs/step55_progressive_benchmark_suite_v1_1.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8-sig"))
    if suite.get("suite_version") != "step55-progressive-benchmark-suite-1.1.0":
        raise RuntimeError("Unexpected frozen benchmark suite version.")
    if not set(BASELINE_METHODS).issubset(set(suite.get("methods", []))):
        raise RuntimeError("Frozen benchmark suite omits a required baseline.")
    suite_sha256 = sha256_file(suite_path)
    conditions = tuple(
        condition
        for scale in sorted(scales)
        for condition in discover_ground_truth_conditions(root, scale)
    )
    if condition_limit is not None:
        if type(condition_limit) is not int or condition_limit <= 0:
            raise ValueError("condition_limit must be positive when provided.")
        conditions = conditions[:condition_limit]
    checkpoint_root = root / f"data/intermediate/step55_baseline_benchmark_v1/{tag}"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    payloads: list[dict[str, object]] = []
    computed = 0
    resumed = 0
    expected_contract = {
        "benchmark_version": BASELINE_BENCHMARK_VERSION,
        "suite_sha256": suite_sha256,
        "generation_cap": generation_cap,
        "strict_cap": strict_cap,
    }
    total = len(conditions) * len(seed_tuple)
    completed = 0
    for condition in conditions:
        for seed in seed_tuple:
            checkpoint_path = checkpoint_root / f"{condition.condition_id}_S{seed}.json"
            restored: dict[str, object] | None = None
            if checkpoint_path.is_file():
                candidate = json.loads(checkpoint_path.read_text(encoding="utf-8-sig"))
                if (
                    candidate.get("checkpoint_contract") == expected_contract
                    and candidate.get("result", {}).get("completion_status")
                    in {"complete", "failed"}
                ):
                    restored = candidate["result"]
            if restored is None:
                try:
                    result = run_baseline_condition_seed(
                        root,
                        condition,
                        seed=seed,
                        generation_cap=generation_cap,
                        strict_cap=strict_cap,
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    result = _failed_condition_payload(
                        condition,
                        seed=seed,
                        generation_cap=generation_cap,
                        strict_cap=strict_cap,
                        error=error,
                    )
                write_json_atomic(
                    checkpoint_path,
                    {"checkpoint_contract": expected_contract, "result": result},
                )
                computed += 1
            else:
                result = restored
                resumed += 1
            payloads.append(result)
            completed += 1
            print(
                f"Step55 baseline benchmark {completed}/{total} "
                f"computed={computed} resumed={resumed}",
                flush=True,
            )
    summary, curves = _flatten_results(payloads)
    table_root = root / "results/tables"
    summary_path = table_root / f"step55_baseline_benchmark_{tag}_summary.parquet"
    summary_csv_path = table_root / f"step55_baseline_benchmark_{tag}_summary.csv"
    curve_path = table_root / f"step55_baseline_benchmark_{tag}_curves.parquet"
    curve_csv_path = table_root / f"step55_baseline_benchmark_{tag}_curves.csv"
    for frame, path in (
        (summary, summary_path),
        (summary, summary_csv_path),
        (curves, curve_path),
        (curves, curve_csv_path),
    ):
        _write_dataframe_atomic(frame, path)
    full_baseline_grid = (
        scales == (6, 7)
        and seed_tuple == (17, 29, 43)
        and generation_cap == 256
        and strict_cap == 64
        and condition_limit is None
    )
    audit_path = root / f"results/logs/step55_baseline_benchmark_{tag}_audit.json"
    manifest_path = root / f"results/logs/step55_baseline_benchmark_{tag}_manifest.json"
    failed_count = sum(
        payload.get("completion_status") == "failed" for payload in payloads
    )
    audit = {
        "completion_status": (
            "complete_with_failures"
            if failed_count
            else "baseline_complete"
            if full_baseline_grid
            else "pilot_complete"
        ),
        "benchmark_version": BASELINE_BENCHMARK_VERSION,
        "suite_sha256": suite_sha256,
        "full_baseline_grid_executed": full_baseline_grid,
        "all_frozen_suite_methods_executed": False,
        "condition_count": len(conditions),
        "seed_count": len(seed_tuple),
        "condition_seed_count": len(payloads),
        "method_count": len(BASELINE_METHODS),
        "summary_row_count": len(summary),
        "curve_row_count": len(curves),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "failed_condition_seed_count": failed_count,
        "fair_replay_contract_validated": failed_count == 0,
        "strict_evaluator_is_final_authority": True,
        "weighted_composite_score_used": False,
    }
    write_json_atomic(audit_path, audit)
    artifact_paths = (
        "configs/step55_progressive_benchmark_suite_v1_1.json",
        "src/ooda_topology/cross_scale/benchmark.py",
        "src/ooda_topology/cross_scale/baselines.py",
        "src/ooda_topology/cross_scale/evolution.py",
        "src/ooda_topology/cross_scale/strict_lookup.py",
        "tests/test_cross_scale_benchmark.py",
        str(summary_path.relative_to(root)).replace("\\", "/"),
        str(summary_csv_path.relative_to(root)).replace("\\", "/"),
        str(curve_path.relative_to(root)).replace("\\", "/"),
        str(curve_csv_path.relative_to(root)).replace("\\", "/"),
        str(audit_path.relative_to(root)).replace("\\", "/"),
    )
    manifest = {
        "manifest_version": "1.0.0",
        "benchmark_version": BASELINE_BENCHMARK_VERSION,
        "artifact_count": len(artifact_paths),
        "artifacts": {path: sha256_file(root / path) for path in artifact_paths},
        "full_baseline_grid_executed": full_baseline_grid,
        "all_frozen_suite_methods_executed": False,
    }
    write_json_atomic(manifest_path, manifest)
    return {**audit, "audit_path": str(audit_path), "manifest_path": str(manifest_path)}


__all__ = [
    "BASELINE_BENCHMARK_VERSION",
    "BASELINE_METHODS",
    "run_baseline_benchmark",
    "run_baseline_condition_seed",
]
