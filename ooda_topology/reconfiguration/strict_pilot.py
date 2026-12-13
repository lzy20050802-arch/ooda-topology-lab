"""Strict reveal runner for the preregistered Step61 M61.2 pilot."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
import pandas as pd

from ooda_topology.cross_scale.validation import _write_dataframe_atomic
from ooda_topology.reconfiguration.closed_loop import _pareto_crowding_rank
from ooda_topology.reconfiguration.library_first import (
    StrictReconfigurationMetrics,
    evaluate_reconfiguration_strict,
)
from ooda_topology.reconfiguration.pilot import (
    PILOT_METHODS,
    frozen_pilot_scenarios,
)
from ooda_topology.reconfiguration.protocol import (
    ReconfigurationCandidate,
    build_candidate,
)
from ooda_topology.search import sha256_file, write_json_atomic


STEP61_STRICT_PILOT_VERSION: Final[str] = "step61-m61.2-strict-pilot-1.0.0"
PREREG_TABLE_PATH = Path(
    "data/topology_library/step61_m61_2_preregistered_pilot_v1.parquet"
)
PREREG_MANIFEST_PATH = Path(
    "results/logs/step61_m61_2_pilot_preregistration_manifest.json"
)
STRICT_TABLE_PATH = Path("results/tables/step61_m61_2_strict_pilot_v1.parquet")
STRICT_CSV_PATH = Path("results/tables/step61_m61_2_strict_pilot_v1.csv")
SUMMARY_PATH = Path("results/tables/step61_m61_2_method_summary_v1.parquet")
SUMMARY_CSV_PATH = Path("results/tables/step61_m61_2_method_summary_v1.csv")
ARCHIVE_PATH = Path(
    "data/topology_library/step61_m61_2_strict_pilot_best_found_v1.parquet"
)
AUDIT_PATH = Path("results/logs/step61_m61_2_strict_pilot_audit.json")
MANIFEST_PATH = Path("results/logs/step61_m61_2_strict_pilot_manifest.json")
CHECKPOINT_DIRECTORY = Path("results/checkpoints/step61_m61_2_strict_pilot_v1")

StrictEvaluator = Callable[[ReconfigurationCandidate], StrictReconfigurationMetrics]


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def verify_manifest(project_root: Path, relative_path: Path) -> int:
    manifest = _read_json(project_root / relative_path)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError(f"Manifest has no artifacts mapping: {relative_path}")
    mismatches = []
    for relative, expected in artifacts.items():
        path = project_root / str(relative)
        actual = sha256_file(path) if path.is_file() else "missing"
        if actual != str(expected):
            mismatches.append(str(relative))
    if mismatches:
        raise RuntimeError(f"Preregistration authority changed: {mismatches}")
    return len(artifacts)


def _metrics_payload(metrics: StrictReconfigurationMetrics) -> dict[str, object]:
    return {
        "edge_count": metrics.edge_count,
        "survival_numerator": metrics.survival_numerator,
        "survival_denominator": metrics.survival_denominator,
        "r1": metrics.r1,
        "settling_time": metrics.settling_time,
        "worst_case_error_energy": metrics.worst_case_error_energy,
        "settling_interval_width": metrics.settling_interval_width,
        "strict_function_evaluations": metrics.strict_function_evaluations,
    }


def _metrics_from_payload(payload: Mapping[str, object]) -> StrictReconfigurationMetrics:
    return StrictReconfigurationMetrics(
        edge_count=int(payload["edge_count"]),
        survival_numerator=int(payload["survival_numerator"]),
        survival_denominator=int(payload["survival_denominator"]),
        r1=float(payload["r1"]),
        settling_time=float(payload["settling_time"]),
        worst_case_error_energy=float(payload["worst_case_error_energy"]),
        settling_interval_width=float(payload["settling_interval_width"]),
        strict_function_evaluations=int(payload["strict_function_evaluations"]),
    )


def _candidate_from_row(
    scenario_by_id: Mapping[str, object], row: Mapping[str, object]
) -> ReconfigurationCandidate:
    scenario = scenario_by_id[str(row["scenario_id"])]
    edges = tuple(
        (str(edge[0]), str(edge[1]))
        for edge in json.loads(str(row["reconstructed_edges_json"]))
    )
    candidate = build_candidate(scenario, str(row["active_root"]), edges)  # type: ignore[arg-type]
    if candidate.topology_id != str(row["topology_id"]):
        raise RuntimeError("Preregistered candidate identity changed at strict reveal.")
    return candidate


def evaluate_group_with_checkpoint(
    selected: pd.DataFrame,
    *,
    scenario_by_id: Mapping[str, object],
    checkpoint_path: Path,
    checkpoint_contract: str,
    evaluator: StrictEvaluator = evaluate_reconfiguration_strict,
) -> tuple[dict[str, StrictReconfigurationMetrics], bool]:
    """Evaluate unique selected identities or resume an exact-contract checkpoint."""

    unique = selected.drop_duplicates("topology_id", keep="first")
    expected_ids = tuple(sorted(unique["topology_id"].astype(str)))
    if checkpoint_path.is_file():
        payload = _read_json(checkpoint_path)
        if payload.get("checkpoint_contract") != checkpoint_contract:
            raise RuntimeError("Checkpoint contract does not match the preregistration.")
        metrics_payload = payload.get("metrics_by_topology_id")
        if not isinstance(metrics_payload, Mapping):
            raise ValueError("Checkpoint has no metrics mapping.")
        if tuple(sorted(str(value) for value in metrics_payload)) != expected_ids:
            raise RuntimeError("Checkpoint identity coverage changed.")
        return (
            {
                str(topology_id): _metrics_from_payload(values)  # type: ignore[arg-type]
                for topology_id, values in metrics_payload.items()
            },
            True,
        )

    metrics_by_id: dict[str, StrictReconfigurationMetrics] = {}
    for row in unique.to_dict(orient="records"):
        candidate = _candidate_from_row(scenario_by_id, row)
        metrics_by_id[candidate.topology_id] = evaluator(candidate)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        checkpoint_path,
        {
            "version": STEP61_STRICT_PILOT_VERSION,
            "checkpoint_contract": checkpoint_contract,
            "topology_count": len(metrics_by_id),
            "metrics_by_topology_id": {
                topology_id: _metrics_payload(metrics_by_id[topology_id])
                for topology_id in sorted(metrics_by_id)
            },
        },
    )
    return metrics_by_id, False


def _annotate_pareto(frame: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for (_, _), group in frame.groupby(["scenario_id", "seed"], sort=True):
        unique = group.drop_duplicates("topology_id", keep="first").copy()
        costs = np.column_stack(
            (
                unique["reconstruction_cost"].to_numpy(dtype=float),
                unique["edge_count"].to_numpy(dtype=float),
                1.0 - unique["r1"].to_numpy(dtype=float),
                unique["settling_time"].to_numpy(dtype=float),
                unique["worst_case_error_energy"].to_numpy(dtype=float),
            )
        )
        _, layers = _pareto_crowding_rank(
            tuple(unique["topology_id"].astype(str)), costs
        )
        part = group.copy()
        part["strict_pareto_layer"] = part["topology_id"].map(layers).astype(int)
        part["is_union_pareto"] = part["strict_pareto_layer"] == 0
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _method_summary(frame: pd.DataFrame) -> pd.DataFrame:
    group_coverages: list[dict[str, object]] = []
    for (scenario_id, seed), group in frame.groupby(
        ["scenario_id", "seed"], sort=True
    ):
        front_ids = set(group.loc[group["is_union_pareto"], "topology_id"])
        for method in PILOT_METHODS:
            method_ids = set(group.loc[group["method"] == method, "topology_id"])
            group_coverages.append(
                {
                    "scenario_id": scenario_id,
                    "seed": seed,
                    "method": method,
                    "union_front_coverage": len(front_ids.intersection(method_ids))
                    / len(front_ids),
                }
            )
    coverage = pd.DataFrame(group_coverages)
    aggregate = (
        frame.groupby(["failure_kind", "method"], sort=True)
        .agg(
            strict_method_rows=("topology_id", "size"),
            mean_reconstruction_cost=("reconstruction_cost", "mean"),
            mean_edge_count=("edge_count", "mean"),
            mean_r1=("r1", "mean"),
            mean_settling_time=("settling_time", "mean"),
            mean_worst_case_error_energy=("worst_case_error_energy", "mean"),
        )
        .reset_index()
    )
    coverage_mean = (
        coverage.merge(
            frame[["scenario_id", "failure_kind"]].drop_duplicates(),
            on="scenario_id",
            how="left",
        )
        .groupby(["failure_kind", "method"], sort=True)["union_front_coverage"]
        .mean()
        .rename("mean_union_front_coverage")
        .reset_index()
    )
    return aggregate.merge(coverage_mean, on=["failure_kind", "method"], how="left")


def run_strict_pilot(project_root: str | Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    started = perf_counter()
    prereg_count = verify_manifest(root, PREREG_MANIFEST_PATH)
    prereg_manifest_sha = sha256_file(root / PREREG_MANIFEST_PATH)
    prereg_table_sha = sha256_file(root / PREREG_TABLE_PATH)
    frame = pd.read_parquet(root / PREREG_TABLE_PATH)
    selected = frame.loc[frame["strict_selected"]].copy()
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in frozen_pilot_scenarios()
    }
    computed = 0
    resumed = 0
    strict_parts: list[pd.DataFrame] = []
    for (scenario_id, seed), group in selected.groupby(
        ["scenario_id", "seed"], sort=True
    ):
        contract_values = tuple(sorted(set(group["pool_contract_sha256"].astype(str))))
        if len(contract_values) != 1:
            raise RuntimeError("A scenario-seed has multiple preregistered contracts.")
        checkpoint_contract = sha256(
            (
                f"{STEP61_STRICT_PILOT_VERSION}|{prereg_manifest_sha}|"
                f"{prereg_table_sha}|{scenario_id}|{seed}|{contract_values[0]}"
            ).encode()
        ).hexdigest()
        checkpoint_path = (
            root / CHECKPOINT_DIRECTORY / f"{scenario_id}_{int(seed)}.json"
        )
        metrics_by_id, was_resumed = evaluate_group_with_checkpoint(
            group,
            scenario_by_id=scenario_by_id,
            checkpoint_path=checkpoint_path,
            checkpoint_contract=checkpoint_contract,
        )
        resumed += int(was_resumed)
        computed += int(not was_resumed)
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
                {
                    topology_id: _metrics_payload(metrics)[column]
                    for topology_id, metrics in metrics_by_id.items()
                }
            )
        strict_parts.append(part)
    strict = _annotate_pareto(pd.concat(strict_parts, ignore_index=True))
    summary = _method_summary(strict)
    archive = (
        strict.loc[strict["strict_pareto_layer"] <= 1]
        .sort_values(
            [
                "scenario_id",
                "seed",
                "strict_pareto_layer",
                "reconstruction_cost",
                "edge_count",
                "topology_id",
            ],
            kind="stable",
        )
        .drop_duplicates(["scenario_id", "seed", "topology_id"], keep="first")
        .copy()
    )
    archive["quality_layer"] = np.where(
        archive["strict_pareto_layer"] == 0, "pareto_core", "near_pareto"
    )
    archive["evidence_scope"] = "step61_m61_2_small_scale_strict_pilot_best_found"
    archive["global_optimum_claim_allowed"] = False
    _write_dataframe_atomic(strict, root / STRICT_TABLE_PATH)
    _write_dataframe_atomic(strict, root / STRICT_CSV_PATH)
    _write_dataframe_atomic(summary, root / SUMMARY_PATH)
    _write_dataframe_atomic(summary, root / SUMMARY_CSV_PATH)
    _write_dataframe_atomic(archive, root / ARCHIVE_PATH)
    group_counts = strict.groupby(["scenario_id", "seed", "method"]).size()
    numerical_columns = [
        "r1",
        "settling_time",
        "worst_case_error_energy",
        "settling_interval_width",
    ]
    finite = bool(np.isfinite(strict[numerical_columns].to_numpy(dtype=float)).all())
    success = bool(
        len(strict) == 384
        and group_counts.min() == 8
        and group_counts.max() == 8
        and finite
        and (strict["settling_interval_width"] >= 0.0).all()
        and set(strict["method"]) == set(PILOT_METHODS)
    )
    method_metrics = {
        str(row["method"]): {
            "mean_union_front_coverage": float(
                summary.loc[
                    summary["method"] == row["method"],
                    "mean_union_front_coverage",
                ].mean()
            )
        }
        for row in summary[["method"]].drop_duplicates().to_dict(orient="records")
    }
    audit = {
        "completion_status": "step61_m61_2_strict_pilot_complete",
        "version": STEP61_STRICT_PILOT_VERSION,
        "elapsed_seconds": perf_counter() - started,
        "scenario_count": len(frozen_pilot_scenarios()),
        "scenario_seed_count": len(frozen_pilot_scenarios()) * 2,
        "method_count": len(PILOT_METHODS),
        "strict_method_row_count": len(strict),
        "strict_unique_topology_count": int(strict["topology_id"].nunique()),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "strict_budget_minimum": int(group_counts.min()),
        "strict_budget_maximum": int(group_counts.max()),
        "all_numerical_metrics_finite": finite,
        "maximum_settling_interval_width": float(
            strict["settling_interval_width"].max()
        ),
        "archive_row_count": len(archive),
        "pareto_core_row_count": int((archive["quality_layer"] == "pareto_core").sum()),
        "near_pareto_row_count": int((archive["quality_layer"] == "near_pareto").sum()),
        "method_descriptive_metrics": method_metrics,
        "success_criteria": {
            "all_three_failure_kinds_exercised": set(strict["failure_kind"])
            == {"edge_failure", "follower_node_failure", "root_node_failure"},
            "strict_budget_exactly_eight_per_method_group": bool(
                group_counts.min() == group_counts.max() == 8
            ),
            "all_metrics_finite": finite,
            "all_candidates_revalidated_at_reveal": True,
            "checkpoint_contract_bound_to_preregistration": True,
        },
        "scientific_success": success,
        "preregistration_manifest_artifact_count": prereg_count,
        "strict_evaluator_is_final_authority": True,
        "weighted_composite_score_used": False,
        "global_optimum_claim_allowed": False,
        "multi_scale_fault_experiments_complete": False,
        "claim_scope": (
            "M61.2 six-node correctness pilot best-found under frozen candidate "
            "and strict-evaluation caps"
        ),
    }
    if not success or not all(audit["success_criteria"].values()):  # type: ignore[union-attr]
        raise RuntimeError("Step61 M61.2 strict pilot acceptance failed.")
    write_json_atomic(root / AUDIT_PATH, audit)
    checkpoint_paths = tuple(
        sorted(
            str(path.relative_to(root)).replace("\\", "/")
            for path in (root / CHECKPOINT_DIRECTORY).glob("*.json")
        )
    )
    artifacts = (
        str(PREREG_MANIFEST_PATH).replace("\\", "/"),
        "src/ooda_topology/reconfiguration/strict_pilot.py",
        "scripts/run_step61_m61_2_strict_pilot.py",
        "tests/test_step61_m61_2_strict_pilot.py",
        str(STRICT_TABLE_PATH).replace("\\", "/"),
        str(STRICT_CSV_PATH).replace("\\", "/"),
        str(SUMMARY_PATH).replace("\\", "/"),
        str(SUMMARY_CSV_PATH).replace("\\", "/"),
        str(ARCHIVE_PATH).replace("\\", "/"),
        str(AUDIT_PATH).replace("\\", "/"),
        *checkpoint_paths,
    )
    manifest = {
        "manifest_version": "step61-m61.2-strict-pilot-manifest-1.0.0",
        "artifact_count": len(artifacts),
        "artifacts": {path: sha256_file(root / path) for path in artifacts},
        "scientific_success": True,
        "strict_evaluator_is_final_authority": True,
        "global_optimum_claim_allowed": False,
        "multi_scale_fault_experiments_complete": False,
    }
    write_json_atomic(root / MANIFEST_PATH, manifest)
    return audit


__all__ = [
    "STEP61_STRICT_PILOT_VERSION",
    "evaluate_group_with_checkpoint",
    "run_strict_pilot",
    "verify_manifest",
]
