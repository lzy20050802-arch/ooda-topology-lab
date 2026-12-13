"""Build, verify, and seal the machine-readable Step55 protocol contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, Mapping

from ooda_topology.cross_scale.leakage import leakage_policy_payload
from ooda_topology.cross_scale.near_pareto import FROZEN_NEAR_PARETO_POLICY
from ooda_topology.cross_scale.protocol import EvaluationBudget, protocol_payload
from ooda_topology.search import sha256_file, write_json_atomic


STEP55_PROTOCOL_FREEZE_VERSION: Final[str] = "step55-protocol-freeze-1.0.0"

STEP55_SOURCE_ARTIFACTS: Final[tuple[str, ...]] = (
    "scripts/freeze_step55_cross_scale_protocol.py",
    "scripts/validate_step55_near_pareto_ground_truth.py",
    "src/ooda_topology/cross_scale/freeze.py",
    "src/ooda_topology/cross_scale/ground_truth.py",
    "src/ooda_topology/cross_scale/leakage.py",
    "src/ooda_topology/cross_scale/near_pareto.py",
    "src/ooda_topology/cross_scale/protocol.py",
    "src/ooda_topology/cross_scale/validation.py",
    "tests/test_cross_scale_ground_truth.py",
    "tests/test_cross_scale_leakage.py",
    "tests/test_cross_scale_near_pareto.py",
    "tests/test_cross_scale_protocol.py",
)


def _read_json_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected one JSON object: {path}")
    return payload


def _verify_hash_map(project_root: Path, artifacts: Mapping[str, object]) -> None:
    for relative_path, expected_hash in artifacts.items():
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError(f"Invalid expected SHA-256 for {relative_path}.")
        path = project_root / relative_path
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"Protected artifact hash mismatch: {relative_path}")


def _verify_step54(project_root: Path) -> dict[str, str]:
    audit_path = project_root / "results/logs/step54_cross_scale_synthesis_audit.json"
    manifest_path = project_root / "results/logs/step54_cross_scale_synthesis_manifest.json"
    audit = _read_json_object(audit_path)
    manifest = _read_json_object(manifest_path)
    if audit.get("completion_status") != "sealed":
        raise RuntimeError("Step54 is not sealed.")
    if audit.get("global_eight_node_pareto_claim_allowed") is not False:
        raise RuntimeError("Step54 claim boundary changed.")
    if int(audit.get("eight_node_candidate_count", -1)) != 2100:
        raise RuntimeError("Step54 candidate count changed.")
    if int(audit.get("eight_node_candidate_pareto_count", -1)) != 19:
        raise RuntimeError("Step54 candidate-cohort Pareto count changed.")
    manifest_artifacts = manifest.get("artifacts")
    source_hashes = audit.get("source_hashes")
    if not isinstance(manifest_artifacts, dict) or not isinstance(source_hashes, dict):
        raise ValueError("Step54 audit or manifest has an invalid artifact mapping.")
    if int(manifest.get("artifact_count", -1)) != len(manifest_artifacts):
        raise RuntimeError("Step54 manifest artifact count is inconsistent.")
    _verify_hash_map(project_root, manifest_artifacts)
    _verify_hash_map(project_root, source_hashes)
    protected = {
        str(path): str(value)
        for path, value in source_hashes.items()
    }
    protected["results/logs/step54_cross_scale_synthesis_audit.json"] = sha256_file(
        audit_path
    )
    protected["results/logs/step54_cross_scale_synthesis_manifest.json"] = sha256_file(
        manifest_path
    )
    return dict(sorted(protected.items()))


def build_step55_protocol_payload() -> dict[str, object]:
    """Return protocol, near-Pareto, leakage, fairness, and metric contracts."""

    return {
        "freeze_version": STEP55_PROTOCOL_FREEZE_VERSION,
        "protocol": protocol_payload(),
        "near_pareto": FROZEN_NEAR_PARETO_POLICY.to_payload(),
        "leakage": leakage_policy_payload(),
        "default_evaluation_budget": EvaluationBudget().to_payload(),
        "stochastic_experiment_policy": {
            "minimum_seed_count": 5,
            "seed_schedule_must_be_frozen_before_run": True,
            "method_seed_pairing_required": True,
            "report_mean_standard_deviation_and_confidence_interval": True,
        },
        "ground_truth_metrics": {
            "pareto_recall": "strictly_verified_true_pareto_ids_retrieved / true_pareto_ids",
            "near_pareto_recall": "strictly_verified_true_near_ids_retrieved / true_near_ids",
            "top_k_hit_rate": "queries_with_true_target_in_first_k / query_count",
            "ranking": ["spearman", "ndcg_at_k"],
            "regression": ["mae", "rmse", "calibration", "interval_coverage"],
            "set_quality": [
                "hypervolume_gap",
                "additive_epsilon_indicator",
                "coverage_indicator",
            ],
            "strict_budget_efficiency": (
                "quality_curve_against_cumulative_strict_evaluation_count"
            ),
            "task_metrics": [
                "constraint_feasibility_rate",
                "task_best_strict_objectives",
                "task_regret_vector",
            ],
        },
        "set_metric_reference_policy": {
            "same_reference_for_all_methods_in_one_condition": True,
            "reference_and_normalization_frozen_before_method_outcome_comparison": True,
            "held_out_global_truth_may_define_replay_metric_only": True,
            "prospective_or_no_truth_reference_must_use_training_evidence_or_preregistered_bounds": True,
            "report_raw_objective_non_dominated_sets_alongside_scalar_set_metrics": True,
        },
        "no_global_truth_metrics": {
            "forbidden": ["global_pareto_recall", "global_optimum_gap"],
            "required": [
                "joint_pool_non_dominated_contribution",
                "common_reference_hypervolume",
                "task_best_strict_objectives",
                "runtime_and_candidate_counts",
                "multi_seed_stability",
            ],
            "claim_language": "best_found_under_frozen_budget",
        },
        "progressive_replay": [
            {
                "train_scales": [4, 5],
                "evaluation_scale": 6,
                "interpretation": "cross_scale_ground_truth_replay",
            },
            {
                "train_scales": [4, 5, 6],
                "evaluation_scale": 7,
                "interpretation": "cross_scale_ground_truth_replay",
            },
            {
                "train_scales": [4, 5, 6, 7],
                "evaluation_scale": 8,
                "interpretation": "revealed_retrospective_benchmark_only",
            },
        ],
        "prospective_gate": {
            "freeze_before_objective_reveal": [
                "generator",
                "ml_model",
                "feature_schema",
                "budgets",
                "baselines",
                "success_criteria",
                "candidate_identities_or_generation_seeds",
            ],
            "new_scale_selection_pending_compute_and_scientific_value_audit": True,
        },
        "fault_reconfiguration_deferred_until_normal_generator_stable": True,
    }


def _verify_near_validation(project_root: Path) -> tuple[bool, tuple[str, ...]]:
    audit_relative = "results/logs/step55_near_pareto_ground_truth_audit.json"
    manifest_relative = "results/logs/step55_near_pareto_ground_truth_manifest.json"
    audit_path = project_root / audit_relative
    manifest_path = project_root / manifest_relative
    if not audit_path.is_file() and not manifest_path.is_file():
        return False, ()
    if not audit_path.is_file() or not manifest_path.is_file():
        raise RuntimeError("Step55 near-Pareto audit/manifest is incomplete.")
    audit = _read_json_object(audit_path)
    manifest = _read_json_object(manifest_path)
    if (
        audit.get("completion_status") != "complete"
        or audit.get("step55_near_pareto_ground_truth_4_7_complete") is not True
        or audit.get("count_conservation_passed") is not True
        or audit.get("sensitivity_monotonicity_passed") is not True
        or audit.get("formal_ground_truth_master_hashes_verified") is not True
    ):
        raise RuntimeError("Step55 near-Pareto validation gates did not pass.")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Step55 near-Pareto manifest has no artifact mapping.")
    if int(manifest.get("artifact_count", -1)) != len(artifacts):
        raise RuntimeError("Step55 near-Pareto manifest count is inconsistent.")
    _verify_hash_map(project_root, artifacts)
    return True, (audit_relative, manifest_relative)


def freeze_step55_protocol(project_root: str | Path) -> dict[str, object]:
    """Write Step55 protocol/audit/manifest while protecting sealed evidence."""

    return freeze_step55_protocol_release(project_root)


def freeze_step55_protocol_release(
    project_root: str | Path,
    *,
    validation_gates: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Optionally attach completed release-gate evidence to the frozen contract."""

    root = Path(project_root).resolve()
    protected_before = _verify_step54(root)
    near_complete, near_artifacts = _verify_near_validation(root)
    required_gate_names = {
        "focused_pytest",
        "related_regression_pytest",
        "full_pytest",
        "ruff",
    }
    gates = dict(validation_gates or {})
    if set(gates) not in (set(), required_gate_names):
        raise ValueError("validation_gates must be empty or contain all required gates.")
    if any(not isinstance(value, str) or not value for value in gates.values()):
        raise ValueError("Every validation-gate result must be a non-empty string.")
    release_gates_complete = set(gates) == required_gate_names
    release_complete = near_complete and release_gates_complete
    for relative_path in STEP55_SOURCE_ARTIFACTS:
        if not (root / relative_path).is_file():
            raise FileNotFoundError(root / relative_path)

    config_path = root / "configs/step55_cross_scale_protocol_v1.json"
    audit_path = root / "results/logs/step55_cross_scale_protocol_audit.json"
    manifest_path = root / "results/logs/step55_cross_scale_protocol_manifest.json"
    write_json_atomic(config_path, build_step55_protocol_payload())

    protected_after = _verify_step54(root)
    if protected_before != protected_after:
        raise RuntimeError("Protected Step54 evidence changed during Step55 freeze.")
    source_hashes = {
        path: sha256_file(root / path)
        for path in STEP55_SOURCE_ARTIFACTS
    }
    audit = {
        "completion_status": (
            "complete"
            if release_complete
            else "scientific_validation_complete_release_gates_pending"
            if near_complete
            else "protocol_contract_complete_near_validation_pending"
        ),
        "step55_protocol_contract_complete": True,
        "step55_near_pareto_ground_truth_4_7_complete": near_complete,
        "step55_protocol_freeze_complete": release_complete,
        "release_gates_complete": release_gates_complete,
        "validation_gates": gates,
        "freeze_version": STEP55_PROTOCOL_FREEZE_VERSION,
        "protected_step54_hash_count": len(protected_before),
        "protected_step54_hashes_before": protected_before,
        "protected_step54_hashes_after": protected_after,
        "protected_step54_hashes_unchanged": True,
        "source_hashes": source_hashes,
        "global_eight_node_pareto_claim_allowed": False,
        "eight_node_interpretation": "revealed_retrospective_benchmark_only",
        "weighted_composite_score_replaces_pareto": False,
        "strict_evaluator_is_final_authority": True,
        "next_gate": (
            "build_ground_truth_progressive_replay_framework"
            if release_complete
            else "record_focused_regression_full_pytest_and_ruff_gates"
            if near_complete
            else "validate_near_pareto_on_4_to_7_ground_truth"
        ),
    }
    write_json_atomic(audit_path, audit)

    artifact_paths = STEP55_SOURCE_ARTIFACTS + (
        "configs/step55_cross_scale_protocol_v1.json",
        "results/logs/step55_cross_scale_protocol_audit.json",
    ) + near_artifacts
    manifest = {
        "manifest_version": "1.0.0",
        "freeze_version": STEP55_PROTOCOL_FREEZE_VERSION,
        "artifact_count": len(artifact_paths),
        "artifacts": {
            path: sha256_file(root / path)
            for path in artifact_paths
        },
        "protected_step54_hashes_unchanged": True,
        "step55_near_pareto_ground_truth_4_7_complete": near_complete,
        "step55_protocol_freeze_complete": release_complete,
        "release_gates_complete": release_gates_complete,
    }
    write_json_atomic(manifest_path, manifest)
    return {
        "freeze_version": STEP55_PROTOCOL_FREEZE_VERSION,
        "protocol_path": str(config_path),
        "audit_path": str(audit_path),
        "manifest_path": str(manifest_path),
        "artifact_count": len(artifact_paths),
        "protected_step54_hash_count": len(protected_before),
    }


__all__ = [
    "STEP55_PROTOCOL_FREEZE_VERSION",
    "STEP55_SOURCE_ARTIFACTS",
    "build_step55_protocol_payload",
    "freeze_step55_protocol",
    "freeze_step55_protocol_release",
]
