"""Frozen strict evaluation and confirmatory analysis for Step80 M80.2."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
import pandas as pd

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.step79_analysis import hypervolume_minimized
from ooda_topology.cross_scale.validation import _write_dataframe_atomic
from ooda_topology.reconfiguration.library_first import (
    StrictReconfigurationMetrics,
    evaluate_reconfiguration_strict,
)
from ooda_topology.reconfiguration.protocol import FaultScenario, build_candidate
from ooda_topology.reconfiguration.step80_candidates import FIXED_ROUTER
from ooda_topology.reconfiguration.strict_pilot import (
    _metrics_from_payload,
    _metrics_payload,
    verify_manifest,
)
from ooda_topology.search import sha256_file, write_json_atomic


STEP80_STRICT_VERSION: Final[str] = "step80-m80.2-strict-1.0.0"
CANDIDATE_MANIFEST = Path("results/step80_m80_1_candidate_freeze_v1/manifest.json")
COMPLETION_MANIFEST = Path("results/step80_m80_1_completion_v1/manifest.json")
CANDIDATE_PATH = Path("data/topology_library/step80_m80_1_preregistered_fault_candidates_v1.parquet")
SCENARIO_PATH = Path("results/tables/step80_m80_1_scenarios_v1.parquet")
STRICT_PATH = Path("results/tables/step80_m80_2_strict_v1.parquet")
STRICT_CSV_PATH = Path("results/tables/step80_m80_2_strict_v1.csv")
ANYTIME_PATH = Path("results/tables/step80_m80_2_anytime_v1.parquet")
SUMMARY_PATH = Path("results/tables/step80_m80_2_method_summary_v1.parquet")
EFFECT_PATH = Path("results/tables/step80_m80_2_confirmatory_effects_v1.parquet")
AUDIT_PATH = Path("results/step80_m80_2_strict_v1/strict_audit.json")
MANIFEST_PATH = Path("results/step80_m80_2_strict_v1/manifest.json")
CHECKPOINT_DIRECTORY = Path("results/checkpoints/step80_m80_2_strict_v1")
PREFIXES: Final[tuple[int, ...]] = (8, 16, 32)
REFERENCE: Final[tuple[float, ...]] = (1.1, 1.1, 1.1, 1.1, 1.1)

StrictEvaluator = Callable[[object], StrictReconfigurationMetrics]


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def scenario_map(frame: pd.DataFrame) -> dict[str, FaultScenario]:
    scenarios: dict[str, FaultScenario] = {}
    for row in frame.to_dict(orient="records"):
        counts = tuple(int(value) for value in str(row["configuration_tuple"]).split(","))
        configuration = OODAConfiguration(*counts)
        original_edges = tuple(
            (str(edge[0]), str(edge[1]))
            for edge in json.loads(str(row["original_edges_json"]))
        )
        if row["failure_kind"] == "edge_failure":
            failed = json.loads(str(row["failed_item"]))
            scenario = FaultScenario(
                str(row["scenario_id"]),
                configuration,
                original_edges,
                failed_edges=((str(failed[0]), str(failed[1])),),
            )
        else:
            scenario = FaultScenario(
                str(row["scenario_id"]),
                configuration,
                original_edges,
                failed_nodes=(str(row["failed_item"]),),
            )
        expected = tuple(json.loads(str(row["viable_roots_json"])))
        if scenario.viable_root_candidates != expected:
            raise RuntimeError("Step80 viable root set changed after candidate freeze")
        scenarios[scenario.scenario_id] = scenario
    return scenarios


def evaluate_scenario_seed(
    selected: pd.DataFrame,
    *,
    scenario: FaultScenario,
    checkpoint_path: Path,
    checkpoint_contract: str,
    evaluator: StrictEvaluator = evaluate_reconfiguration_strict,
) -> tuple[dict[str, StrictReconfigurationMetrics], dict[str, float], bool]:
    unique = selected.drop_duplicates("topology_id", keep="first")
    expected = tuple(sorted(unique["topology_id"].astype(str)))
    if checkpoint_path.is_file():
        payload = _read_json(checkpoint_path)
        if payload.get("version") != STEP80_STRICT_VERSION:
            raise RuntimeError("Unexpected Step80 strict checkpoint version")
        if payload.get("checkpoint_contract") != checkpoint_contract:
            raise RuntimeError("Step80 strict checkpoint contract changed")
        metrics = payload.get("metrics_by_topology_id")
        timing = payload.get("wall_seconds_by_topology_id")
        if not isinstance(metrics, Mapping) or not isinstance(timing, Mapping):
            raise ValueError("Step80 checkpoint is incomplete")
        if tuple(sorted(str(value) for value in metrics)) != expected:
            raise RuntimeError("Step80 checkpoint identity coverage changed")
        return (
            {
                str(topology_id): _metrics_from_payload(values)  # type: ignore[arg-type]
                for topology_id, values in metrics.items()
            },
            {str(topology_id): float(value) for topology_id, value in timing.items()},
            True,
        )
    metrics_by_id: dict[str, StrictReconfigurationMetrics] = {}
    timing_by_id: dict[str, float] = {}
    for row in unique.to_dict(orient="records"):
        edges = tuple(
            (str(edge[0]), str(edge[1]))
            for edge in json.loads(str(row["reconstructed_edges_json"]))
        )
        candidate = build_candidate(scenario, str(row["active_root"]), edges)
        if candidate.topology_id != str(row["topology_id"]):
            raise RuntimeError("Step80 frozen candidate identity changed")
        started = perf_counter()
        metrics_by_id[candidate.topology_id] = evaluator(candidate)
        timing_by_id[candidate.topology_id] = perf_counter() - started
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        checkpoint_path,
        {
            "version": STEP80_STRICT_VERSION,
            "checkpoint_contract": checkpoint_contract,
            "topology_count": len(metrics_by_id),
            "metrics_by_topology_id": {
                topology_id: _metrics_payload(metrics_by_id[topology_id])
                for topology_id in sorted(metrics_by_id)
            },
            "wall_seconds_by_topology_id": {
                topology_id: timing_by_id[topology_id]
                for topology_id in sorted(timing_by_id)
            },
        },
    )
    return metrics_by_id, timing_by_id, False


def normalized_five_costs(frame: pd.DataFrame) -> np.ndarray:
    n = frame["node_count"].to_numpy(float)
    survivor_n = frame["surviving_node_count"].to_numpy(float)
    return np.column_stack(
        (
            frame["reconstruction_cost"].to_numpy(float) / (2.0 * n),
            frame["edge_count"].to_numpy(float) / (2.0 * n),
            1.0 - frame["r1"].to_numpy(float),
            frame["settling_time"].to_numpy(float) / (survivor_n / 2.0),
            frame["worst_case_error_energy"].to_numpy(float)
            / (3.0 * survivor_n / 20.0),
        )
    )


def _auc(values: Sequence[float]) -> float:
    if len(values) != 3:
        raise ValueError("Step80 AUC requires B8/B16/B32")
    return float(np.trapezoid(values, np.asarray(PREFIXES, dtype=float)) / 24.0)


def _nondominated_ids(frame: pd.DataFrame) -> set[str]:
    unique = frame.drop_duplicates("topology_id", keep="first")
    costs = normalized_five_costs(unique)
    keep: set[str] = set()
    identities = unique["topology_id"].astype(str).tolist()
    for index, point in enumerate(costs):
        dominated = any(
            np.less_equal(other, point).all() and np.less(other, point).any()
            for other_index, other in enumerate(costs)
            if other_index != index
        )
        if not dominated:
            keep.add(identities[index])
    return keep


def build_anytime_analysis(strict: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "scenario_id",
        "node_count",
        "failure_kind",
        "seed",
        "method",
        "method_rank",
        "topology_id",
        "surviving_node_count",
        "reconstruction_cost",
        "edge_count",
        "r1",
        "settling_time",
        "worst_case_error_energy",
        "strict_wall_seconds",
    }
    if not required <= set(strict):
        raise ValueError(f"Step80 strict table missing {sorted(required - set(strict))}")
    rows: list[dict[str, object]] = []
    keys = ["scenario_id", "node_count", "failure_kind", "seed", "method"]
    for values, group in strict.groupby(keys, sort=True):
        if len(group) != 32 or tuple(sorted(group["method_rank"])) != tuple(range(1, 33)):
            raise ValueError("Step80 strict group is not an exact B32 queue")
        base = dict(zip(keys, values, strict=True))
        for budget in PREFIXES:
            prefix = group.loc[group["method_rank"].le(budget)]
            survivor_n = int(prefix["surviving_node_count"].iloc[0])
            success = (
                prefix["r1"].ge(0.5)
                & prefix["settling_time"].le(survivor_n / 2.0)
                & prefix["worst_case_error_energy"].le(3.0 * survivor_n / 20.0)
            )
            rows.append(
                {
                    **base,
                    "strict_budget": budget,
                    "fixed_reference_hypervolume": hypervolume_minimized(
                        normalized_five_costs(prefix), REFERENCE
                    ),
                    "task_success": int(success.any()),
                    "task_success_count": int(success.sum()),
                    "strict_function_evaluations": int(
                        prefix["strict_function_evaluations"].sum()
                    ),
                    "strict_wall_seconds": float(prefix["strict_wall_seconds"].sum()),
                }
            )
    anytime = pd.DataFrame(rows)
    summaries: list[dict[str, object]] = []
    for values, group in anytime.groupby(keys, sort=True):
        ordered = group.sort_values("strict_budget")
        summaries.append(
            {
                **dict(zip(keys, values, strict=True)),
                "five_objective_hv_auc": _auc(
                    ordered["fixed_reference_hypervolume"].to_numpy(float)
                ),
                "task_success_auc": _auc(ordered["task_success"].to_numpy(float)),
                "hv_b8": float(ordered.iloc[0]["fixed_reference_hypervolume"]),
                "hv_b16": float(ordered.iloc[1]["fixed_reference_hypervolume"]),
                "hv_b32": float(ordered.iloc[2]["fixed_reference_hypervolume"]),
                "task_success_b32": int(ordered.iloc[2]["task_success"]),
                "strict_wall_seconds_b32": float(ordered.iloc[2]["strict_wall_seconds"]),
                "strict_function_evaluations_b32": int(
                    ordered.iloc[2]["strict_function_evaluations"]
                ),
            }
        )
    return anytime, pd.DataFrame(summaries)


def _stratified_bootstrap(
    frame: pd.DataFrame, *, resamples: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    strata = [
        group["difference"].to_numpy(float)
        for _, group in frame.groupby(["node_count", "failure_kind"], sort=True)
    ]
    draws = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sampled = [rng.choice(values, size=len(values), replace=True) for values in strata]
        draws[index] = float(np.concatenate(sampled).mean())
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def confirmatory_analysis(
    summary: pd.DataFrame,
    *,
    resamples: int = 10_000,
    seed: int = 80_001,
) -> tuple[dict[str, object], pd.DataFrame]:
    scenario_method = (
        summary.groupby(
            ["scenario_id", "node_count", "failure_kind", "method"],
            as_index=False,
            sort=True,
        )
        .mean(numeric_only=True)
    )
    pivot = scenario_method.pivot(
        index=["scenario_id", "node_count", "failure_kind"],
        columns="method",
        values="five_objective_hv_auc",
    )
    if pivot.isna().any().any() or len(pivot) != 30:
        raise ValueError("Step80 scenario-level method pairing is incomplete")
    paired = pivot.reset_index()
    effects = pd.DataFrame(
        {
            "scenario_id": paired["scenario_id"],
            "node_count": paired["node_count"],
            "failure_kind": paired["failure_kind"],
            "difference": paired[FIXED_ROUTER] - paired["legal_random_reconfiguration"],
        }
    )
    values = effects["difference"].to_numpy(float)
    lower, upper = _stratified_bootstrap(effects, resamples=resamples, seed=seed)
    node_means = effects.groupby("node_count", sort=True)["difference"].mean()
    route_equal = True
    for failure_kind, routed in {
        "edge_failure": "local_rule",
        "follower_node_failure": "step58_1_fault_ml",
        "root_node_failure": "step61_fault_fusion",
    }.items():
        subset = paired.loc[paired["failure_kind"].eq(failure_kind)]
        route_equal &= bool(np.allclose(subset[FIXED_ROUTER], subset[routed], atol=0.0, rtol=0.0))
    gates = {
        "mean_hv_auc_difference_positive": bool(values.mean() > 0.0),
        "ci95_lower_above_zero": bool(lower > 0.0),
        "positive_node_scale_count_at_least_4": bool((node_means > 0.0).sum() >= 4),
    }
    result = {
        "version": "step80-confirmatory-analysis-1.0.0",
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "confirmatory_unit": "scenario_after_seed_mean",
        "mean_difference": float(values.mean()),
        "median_difference": float(np.median(values)),
        "ci95_lower": lower,
        "ci95_upper": upper,
        "scenario_wins": int((values > 1e-15).sum()),
        "scenario_ties": int((np.abs(values) <= 1e-15).sum()),
        "scenario_losses": int((values < -1e-15).sum()),
        "positive_node_scale_count": int((node_means > 0.0).sum()),
        "fixed_router_exactly_matches_frozen_constituent_routes": route_equal,
        "confirmatory_gates": gates,
        "confirmatory_scientific_success": bool(all(gates.values())),
        "negative_results_retained": True,
    }
    return result, effects


def run_step80_strict(project_root: str | Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    started = perf_counter()
    verify_manifest(root, CANDIDATE_MANIFEST)
    verify_manifest(root, COMPLETION_MANIFEST)
    candidate_manifest_sha = sha256_file(root / CANDIDATE_MANIFEST)
    candidate_table_sha = sha256_file(root / CANDIDATE_PATH)
    candidates = pd.read_parquet(root / CANDIDATE_PATH)
    selected = candidates.loc[candidates["strict_b32"]].copy()
    scenario_frame = pd.read_parquet(root / SCENARIO_PATH)
    selected = selected.merge(
        scenario_frame[["scenario_id", "surviving_node_count"]],
        on="scenario_id",
        how="left",
        validate="many_to_one",
    )
    scenarios = scenario_map(scenario_frame)
    parts: list[pd.DataFrame] = []
    computed = 0
    resumed = 0
    total = selected.groupby(["scenario_id", "seed"]).ngroups
    for position, ((scenario_id, seed), group) in enumerate(
        selected.groupby(["scenario_id", "seed"], sort=True), start=1
    ):
        contracts = tuple(sorted(set(group["pool_contract_sha256"].astype(str))))
        if len(contracts) != 1:
            raise RuntimeError("Step80 scenario-seed has multiple pool contracts")
        contract = sha256(
            (
                f"{STEP80_STRICT_VERSION}|{candidate_manifest_sha}|{candidate_table_sha}|"
                f"{scenario_id}|{seed}|{contracts[0]}"
            ).encode()
        ).hexdigest()
        metrics, timings, was_resumed = evaluate_scenario_seed(
            group,
            scenario=scenarios[str(scenario_id)],
            checkpoint_path=root / CHECKPOINT_DIRECTORY / f"{scenario_id}_{int(seed)}.json",
            checkpoint_contract=contract,
        )
        computed += int(not was_resumed)
        resumed += int(was_resumed)
        payloads = {key: _metrics_payload(value) for key, value in metrics.items()}
        part = group.copy()
        for column in (
            "survival_numerator",
            "survival_denominator",
            "r1",
            "settling_time",
            "worst_case_error_energy",
            "settling_interval_width",
            "strict_function_evaluations",
        ):
            part[column] = part["topology_id"].map(
                {key: value[column] for key, value in payloads.items()}
            )
        part["strict_wall_seconds"] = part["topology_id"].map(timings)
        front = _nondominated_ids(part)
        part["is_union_pareto_b32"] = part["topology_id"].isin(front)
        parts.append(part)
        print(f"M80.2 strict {position}/{total}", flush=True)
    strict = pd.concat(parts, ignore_index=True).sort_values(
        ["node_count", "scenario_id", "seed", "method", "method_rank"],
        kind="stable",
    )
    anytime, summary = build_anytime_analysis(strict)
    inference, effects = confirmatory_analysis(summary)
    coverage_rows: list[dict[str, object]] = []
    for (scenario_id, seed), group in strict.groupby(["scenario_id", "seed"], sort=True):
        front = set(group.loc[group["is_union_pareto_b32"], "topology_id"])
        for method, method_group in group.groupby("method", sort=True):
            coverage_rows.append(
                {
                    "scenario_id": scenario_id,
                    "seed": int(seed),
                    "method": method,
                    "union_pareto_coverage_b32": len(front & set(method_group["topology_id"])) / len(front),
                }
            )
    coverage = pd.DataFrame(coverage_rows)
    summary = summary.merge(coverage, on=["scenario_id", "seed", "method"], how="left")
    _write_dataframe_atomic(strict, root / STRICT_PATH)
    _write_dataframe_atomic(strict, root / STRICT_CSV_PATH)
    _write_dataframe_atomic(anytime, root / ANYTIME_PATH)
    _write_dataframe_atomic(summary, root / SUMMARY_PATH)
    _write_dataframe_atomic(effects, root / EFFECT_PATH)
    numerical = strict[
        ["r1", "settling_time", "worst_case_error_energy", "settling_interval_width", "strict_wall_seconds"]
    ].to_numpy(float)
    groups = strict.groupby(["scenario_id", "seed", "method"])
    correctness = bool(
        len(strict) == 38_400
        and groups.size().min() == groups.size().max() == 32
        and len(scenarios) == 30
        and np.isfinite(numerical).all()
        and (strict["settling_interval_width"] >= 0.0).all()
        and inference["fixed_router_exactly_matches_frozen_constituent_routes"]
    )
    audit = {
        "version": STEP80_STRICT_VERSION,
        "completed_at": pd.Timestamp.utcnow().isoformat(),
        "complete": correctness,
        "elapsed_seconds": perf_counter() - started,
        "scenario_count": len(scenarios),
        "scenario_seed_unit_count": total,
        "strict_method_row_count": len(strict),
        "strict_unique_topology_count": int(strict["topology_id"].nunique()),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "all_numerical_metrics_finite": bool(np.isfinite(numerical).all()),
        "maximum_settling_interval_width": float(strict["settling_interval_width"].max()),
        "confirmatory_inference": inference,
        "mean_method_metrics": {
            str(method): {
                "five_objective_hv_auc": float(group["five_objective_hv_auc"].mean()),
                "task_success_auc": float(group["task_success_auc"].mean()),
                "union_pareto_coverage_b32": float(group["union_pareto_coverage_b32"].mean()),
            }
            for method, group in summary.groupby("method", sort=True)
        },
        "strict_evaluator_is_final_authority": True,
        "roles_reassigned": False,
        "weighted_composite_score_used": False,
        "global_optimum_claim_allowed": False,
        "field_safety_claim_allowed": False,
        "claim_scope": "prospective 10/12/14/16/18-node budgeted best-found fault comparison under frozen B8/B16/B32",
    }
    if not correctness:
        write_json_atomic(root / AUDIT_PATH, audit)
        raise RuntimeError("Step80 strict correctness gate failed")
    write_json_atomic(root / AUDIT_PATH, audit)
    checkpoint_paths = tuple(
        sorted(
            str(path.relative_to(root)).replace("\\", "/")
            for path in (root / CHECKPOINT_DIRECTORY).glob("*.json")
        )
    )
    artifacts = (
        str(CANDIDATE_MANIFEST).replace("\\", "/"),
        "src/ooda_topology/reconfiguration/step80_strict.py",
        "scripts/run_step80_m80_2_strict.py",
        "tests/test_step80_strict.py",
        str(STRICT_PATH).replace("\\", "/"),
        str(STRICT_CSV_PATH).replace("\\", "/"),
        str(ANYTIME_PATH).replace("\\", "/"),
        str(SUMMARY_PATH).replace("\\", "/"),
        str(EFFECT_PATH).replace("\\", "/"),
        str(AUDIT_PATH).replace("\\", "/"),
        *checkpoint_paths,
    )
    manifest = {
        "version": "step80-m80.2-strict-manifest-1.0.0",
        "complete": correctness,
        "artifacts": {path: sha256_file(root / path) for path in artifacts},
        "protected_candidate_manifest_sha256": candidate_manifest_sha,
        "confirmatory_scientific_success": inference["confirmatory_scientific_success"],
        "negative_results_retained": True,
    }
    write_json_atomic(root / MANIFEST_PATH, manifest)
    return audit


__all__ = [
    "ANYTIME_PATH",
    "EFFECT_PATH",
    "MANIFEST_PATH",
    "PREFIXES",
    "REFERENCE",
    "STEP80_STRICT_VERSION",
    "STRICT_PATH",
    "SUMMARY_PATH",
    "build_anytime_analysis",
    "confirmatory_analysis",
    "evaluate_scenario_seed",
    "normalized_five_costs",
    "run_step80_strict",
    "scenario_map",
]
