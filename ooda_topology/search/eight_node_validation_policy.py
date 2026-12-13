"""Frozen Step 53 Phase-C validation policy for the eight-node cohort.

Phase C is the final pre-outcome boundary.  It verifies the Phase-B cohort and
freezes exactly how the first eight-node objective reveal will be interpreted.
It does not compute or read R1, strict T_0.02^math, J_wc, Pareto labels, or any
best-topology label.

The policy deliberately inherits the formal four-objective comparison and
numerical tolerance policies already used for the 4--7 node libraries.  It also
pre-registers cost-stratified feature-direction replication and deterministic
selector-versus-diversity comparisons.  Any Pareto set produced later is a
candidate-cohort Pareto set only; no global eight-node Pareto claim is allowed.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from ooda_topology.analysis.pareto import PARETO_POLICY_VERSION
from ooda_topology.metrics import (
    FORMAL_SETTLING_TIME_TOLERANCE,
    NUMERICAL_POLICY_VERSION,
    SETTLING_TIME_ATOL,
    SETTLING_TIME_RTOL,
    WORST_CASE_ERROR_ENERGY_ATOL,
    WORST_CASE_ERROR_ENERGY_RTOL,
)
from ooda_topology.property_discovery.pipeline_utils import (
    atomic_write_json,
    sha256_file,
    validate_artifact_manifest,
)
from ooda_topology.property_discovery.scalability_registry import (
    expected_candidate_names,
    verify_project_inputs as verify_step50_inputs,
)
from ooda_topology.search.eight_node_candidate_cohort import (
    verify_frozen_candidate_cohort,
)


STEP53_PHASE_C_VERSION: Final[str] = "eight-node-validation-policy-1.0.0"
EXPECTED_CANDIDATE_COUNT: Final[int] = 2_100
EXPECTED_CANDIDATE_MEMBERSHIP_SHA256: Final[str] = (
    "917605546f021a48d67f13c7398d34dac7593957587584aead9d24e0b0b42d58"
)
EXPECTED_CANDIDATE_TABLE_SHA256: Final[str] = (
    "0406d275fe83c2bdb3ef5eb681234bd80bc7b588d051150443435b0d4c0aa3b9"
)

CANDIDATE_CODES_RELATIVE_PATH: Final[str] = (
    "data/intermediate/step53_phase_b_candidate_cohort/"
    "eight_node_candidate_core_codes.npy"
)
CANDIDATE_TABLE_RELATIVE_PATH: Final[str] = (
    "results/tables/step53_eight_node_candidate_cohort.csv"
)
PHASE_B_POLICY_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_candidate_cohort_policy.json"
)
PHASE_B_AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_candidate_cohort_audit.json"
)
PHASE_B_MANIFEST_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_candidate_cohort_manifest.json"
)
THEOREM_REGISTER_RELATIVE_PATH: Final[str] = (
    "results/tables/theorem_candidate_register.csv"
)

OBJECTIVE_SPECS: Final[tuple[dict[str, object], ...]] = (
    {
        "objective_id": "communication_cost",
        "field": "core_edge_count",
        "direction": "minimize",
        "comparison": "exact_integer",
    },
    {
        "objective_id": "single_edge_robustness",
        "field": "single_edge_failure_retention_R1",
        "direction": "maximize",
        "comparison": "exact_rational_survive_count_over_edge_count",
    },
    {
        "objective_id": "strict_settling_time",
        "field": "strict_settling_time_T_0.02_math",
        "direction": "minimize",
        "comparison": "frozen_numerical_policy",
        "epsilon": 0.02,
    },
    {
        "objective_id": "worst_case_error_energy",
        "field": "worst_case_error_energy_J_wc",
        "direction": "minimize",
        "comparison": "frozen_numerical_policy",
    },
)

EXPECTED_FEATURE_DIRECTIONS: Final[dict[str, str]] = {
    "follower_out_degree_mean": "lower_in_candidate_pareto",
    "grounded_condition_number_2": "lower_in_candidate_pareto",
    "grounded_inverse_frobenius_per_sqrt_follower": "lower_in_candidate_pareto",
    "grounded_inverse_norm_2": "lower_in_candidate_pareto",
    "grounded_offdiagonal_frobenius_per_sqrt_follower": "lower_in_candidate_pareto",
    "grounded_singular_min": "higher_in_candidate_pareto",
    "grounded_symmetric_part_eigen_min": "higher_in_candidate_pareto",
    "root_distance_max": "lower_in_candidate_pareto",
    "root_distance_mean": "lower_in_candidate_pareto",
    "root_outgoing_edge_share": "higher_in_candidate_pareto",
}

PRIMARY_CONSTRUCTION_CONTROLS: Final[tuple[str, ...]] = (
    "root_outgoing_edge_share",
    "root_distance_max",
    "grounded_offdiagonal_frobenius_per_sqrt_follower",
)

SELECTOR_BASELINE_PLAN: Final[tuple[dict[str, str], ...]] = (
    {"selector": "inverse_frobenius", "baseline": "diversity"},
    {"selector": "condition", "baseline": "diversity"},
    {"selector": "symmetric_certificate", "baseline": "diversity"},
    {"selector": "singular_strength", "baseline": "diversity"},
)

FORBIDDEN_PRE_REVEAL_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "single_edge_failure_retention_R1",
        "strict_settling_time_T_0.02_math",
        "worst_case_error_energy_J_wc",
        "is_candidate_pareto",
        "is_best_candidate",
        "is_node_size_global_pareto",
        "is_node_size_main",
    }
)


@dataclass(frozen=True, slots=True)
class EightNodeValidationPolicy:
    """Machine-readable frozen validation policy for the 2100-member cohort."""

    phase_c_version: str = STEP53_PHASE_C_VERSION
    node_count: int = 8
    follower_count: int = 7
    candidate_count: int = EXPECTED_CANDIDATE_COUNT
    candidate_membership_sha256: str = EXPECTED_CANDIDATE_MEMBERSHIP_SHA256
    candidate_table_sha256: str = EXPECTED_CANDIDATE_TABLE_SHA256
    pareto_policy_version: str = PARETO_POLICY_VERSION
    numerical_policy_version: str = NUMERICAL_POLICY_VERSION
    candidate_pareto_claim_scope: str = "frozen_candidate_cohort_only"
    global_eight_node_pareto_claim_allowed: bool = False
    weighted_composite_score_allowed: bool = False
    objective_access_allowed_during_phase_c: bool = False
    validation_policy_frozen: bool = True

    def __post_init__(self) -> None:
        if self.phase_c_version != STEP53_PHASE_C_VERSION:
            raise ValueError("Unexpected Step53 Phase-C version.")
        if self.node_count != 8 or self.follower_count != 7:
            raise ValueError("Phase C is frozen to the eight-node external validation.")
        if self.candidate_count != EXPECTED_CANDIDATE_COUNT:
            raise ValueError("Frozen Phase-B candidate count changed.")
        if self.candidate_membership_sha256 != EXPECTED_CANDIDATE_MEMBERSHIP_SHA256:
            raise ValueError("Frozen Phase-B candidate membership changed.")
        if self.candidate_table_sha256 != EXPECTED_CANDIDATE_TABLE_SHA256:
            raise ValueError("Frozen Phase-B candidate table changed.")
        if self.pareto_policy_version != PARETO_POLICY_VERSION:
            raise ValueError("Unexpected Pareto policy version.")
        if self.numerical_policy_version != NUMERICAL_POLICY_VERSION:
            raise ValueError("Unexpected numerical policy version.")
        if self.global_eight_node_pareto_claim_allowed:
            raise ValueError("Phase C cannot authorize a global eight-node Pareto claim.")
        if self.weighted_composite_score_allowed:
            raise ValueError("Phase C forbids a tuned weighted composite score.")
        if self.objective_access_allowed_during_phase_c:
            raise ValueError("Phase C must finish before the first objective access.")
        if not self.validation_policy_frozen:
            raise ValueError("Phase C must freeze the validation policy.")

    def to_payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload.update(
            {
                "objectives": list(OBJECTIVE_SPECS),
                "strict_settling_epsilon": 0.02,
                "formal_settling_time_tolerance": FORMAL_SETTLING_TIME_TOLERANCE,
                "settling_time_atol": SETTLING_TIME_ATOL,
                "settling_time_rtol": SETTLING_TIME_RTOL,
                "worst_case_error_energy_atol": WORST_CASE_ERROR_ENERGY_ATOL,
                "worst_case_error_energy_rtol": WORST_CASE_ERROR_ENERGY_RTOL,
                "expected_feature_directions": dict(EXPECTED_FEATURE_DIRECTIONS),
                "primary_construction_controls": list(PRIMARY_CONSTRUCTION_CONTROLS),
                "selector_baseline_plan": list(SELECTOR_BASELINE_PLAN),
                "feature_replication_protocol": {
                    "cost_stratification": "core_edge_count",
                    "within_cost_transform": "average_tie_percentile_rank",
                    "comparison": "candidate_pareto_vs_dominated",
                    "pooled_replication": (
                        "median_cost_stratified_percentile_rank_difference_has_"
                        "the_frozen_expected_direction"
                    ),
                    "informative_edge_layer": (
                        "both_pareto_and_dominated_candidates_exist_and_feature_varies"
                    ),
                    "strict_cross_edge_replication": (
                        "at_least_two_informative_edge_layers_and_every_informative_"
                        "layer_has_the_frozen_expected_direction"
                    ),
                    "no_post_reveal_direction_changes": True,
                },
                "migration_interpretation": {
                    "primary_controls_directionally_supported": (
                        "all_three_primary_controls_show_pooled_replication"
                    ),
                    "primary_controls_strictly_supported": (
                        "all_three_primary_controls_show_strict_cross_edge_replication"
                    ),
                    "all_ten_features_directionally_replicated": (
                        "all_ten_frozen_features_show_pooled_replication"
                    ),
                    "universal_theorem_claim_allowed": False,
                    "global_optimality_claim_allowed": False,
                },
                "selector_comparison_protocol": {
                    "matching_key": "structural_stratum",
                    "structural_stratum_fields": [
                        "core_edge_count",
                        "root_outgoing_edge_count",
                        "root_distance_max",
                    ],
                    "baseline_selector": "diversity",
                    "target_selectors": [
                        item["selector"] for item in SELECTOR_BASELINE_PLAN
                    ],
                    "overlap_rule": (
                        "exclude_a_candidate_from_a_selector_vs_diversity_comparison_"
                        "when_it_carries_both_tags"
                    ),
                    "reporting": "objective_specific_win_tie_loss_no_composite_score",
                },
                "candidate_pareto_protocol": {
                    "label": "is_candidate_cohort_pareto",
                    "objective_count": 4,
                    "use_existing_pareto_and_numerical_policies": True,
                    "claim_scope": "2100_frozen_candidates_only",
                    "global_eight_node_pareto_term_forbidden": True,
                },
                "next_irreversible_boundary": (
                    "first_exact_eight_node_R1_T_0.02_math_J_wc_objective_reveal"
                ),
            }
        )
        return payload


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _verify_theorem_directions(project_root: Path) -> dict[str, str]:
    path = project_root / THEOREM_REGISTER_RELATIVE_PATH
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = _read_csv(path)
    names = {str(row.get("feature_name", "")) for row in rows}
    if names != set(expected_candidate_names()):
        raise RuntimeError("Step50 theorem-candidate identities changed.")
    actual: dict[str, str] = {}
    for row in rows:
        name = str(row["feature_name"])
        if str(row.get("proof_status", "")) != "not_proved":
            raise RuntimeError("A frozen candidate proof_status changed.")
        if str(row.get("direction_locked", "")) != "True":
            raise RuntimeError(f"Frozen direction is no longer locked: {name}")
        expected_holdout = str(row.get("expected_holdout_direction", ""))
        if expected_holdout == "higher_in_pareto":
            actual[name] = "higher_in_candidate_pareto"
        elif expected_holdout == "lower_in_pareto":
            actual[name] = "lower_in_candidate_pareto"
        else:
            raise RuntimeError(f"Unexpected frozen direction for {name}.")
    if actual != EXPECTED_FEATURE_DIRECTIONS:
        raise RuntimeError("Step50 frozen feature directions changed.")
    return actual


def verify_phase_c_inputs(project_root: Path) -> dict[str, object]:
    """Verify all inherited evidence without accessing eight-node objectives."""

    root = project_root.resolve()
    step50 = verify_step50_inputs(root)
    cohort = verify_frozen_candidate_cohort(root)
    directions = _verify_theorem_directions(root)

    if int(cohort["candidate_count"]) != EXPECTED_CANDIDATE_COUNT:
        raise RuntimeError("Phase-B candidate count changed.")
    if str(cohort["candidate_membership_sha256"]).lower() != (
        EXPECTED_CANDIDATE_MEMBERSHIP_SHA256
    ):
        raise RuntimeError("Phase-B candidate membership SHA-256 changed.")

    table_path = root / CANDIDATE_TABLE_RELATIVE_PATH
    codes_path = root / CANDIDATE_CODES_RELATIVE_PATH
    if sha256_file(table_path) != EXPECTED_CANDIDATE_TABLE_SHA256:
        raise RuntimeError("Phase-B candidate table SHA-256 changed.")
    if sha256_file(codes_path) != EXPECTED_CANDIDATE_MEMBERSHIP_SHA256:
        raise RuntimeError("Phase-B candidate membership file changed.")

    audit_path = root / PHASE_B_AUDIT_RELATIVE_PATH
    manifest_path = root / PHASE_B_MANIFEST_RELATIVE_PATH
    policy_path = root / PHASE_B_POLICY_RELATIVE_PATH
    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=root,
        required_artifact_count=6,
    )
    audit = _load_json(audit_path)
    phase_b_policy = _load_json(policy_path)
    if audit.get("candidate_cohort_frozen") is not True:
        raise RuntimeError("Phase-B candidate cohort is not frozen.")
    if audit.get("eight_node_objective_labels_accessed") is not False:
        raise RuntimeError("Phase-B audit reports objective-label access.")
    if audit.get("eight_node_objective_metrics_computed") is not False:
        raise RuntimeError("Phase-B audit reports objective computation.")
    if audit.get("validation_policy_frozen") is not False:
        raise RuntimeError("Phase-B unexpectedly froze the validation policy.")
    if phase_b_policy.get("eight_node_objective_labels_accessed") is not False:
        raise RuntimeError("Phase-B policy reports objective-label access.")
    if phase_b_policy.get("eight_node_objective_metrics_computed") is not False:
        raise RuntimeError("Phase-B policy reports objective computation.")

    return {
        "step50": step50,
        "phase_b": cohort,
        "frozen_feature_directions": directions,
        "phase_b_candidate_table_sha256": sha256_file(table_path),
        "phase_b_candidate_membership_sha256": sha256_file(codes_path),
        "phase_b_audit_sha256": sha256_file(audit_path),
        "phase_b_manifest_sha256": str(manifest["manifest_sha256"]),
        "phase_b_policy_sha256": sha256_file(policy_path),
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
    }


def freeze_validation_policy(
    project_root: Path,
) -> tuple[dict[str, object], dict[str, str]]:
    """Freeze the Phase-C policy and its audit/manifest without target access."""

    root = project_root.resolve()
    inputs = verify_phase_c_inputs(root)
    protected_paths = {
        "candidate_codes": root / CANDIDATE_CODES_RELATIVE_PATH,
        "candidate_table": root / CANDIDATE_TABLE_RELATIVE_PATH,
        "phase_b_policy": root / PHASE_B_POLICY_RELATIVE_PATH,
        "phase_b_audit": root / PHASE_B_AUDIT_RELATIVE_PATH,
        "phase_b_manifest": root / PHASE_B_MANIFEST_RELATIVE_PATH,
        "theorem_register": root / THEOREM_REGISTER_RELATIVE_PATH,
    }
    protected_before = {key: sha256_file(path) for key, path in protected_paths.items()}

    logs_dir = root / "results/logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    policy_path = logs_dir / "step53_eight_node_validation_policy.json"
    audit_path = logs_dir / "step53_eight_node_validation_policy_audit.json"
    manifest_path = logs_dir / "step53_eight_node_validation_policy_manifest.json"

    policy = EightNodeValidationPolicy()
    atomic_write_json(policy.to_payload(), policy_path)

    protected_after = {key: sha256_file(path) for key, path in protected_paths.items()}
    changed = [key for key in protected_paths if protected_before[key] != protected_after[key]]
    if changed:
        raise RuntimeError("Protected pre-reveal evidence changed: " + ", ".join(changed))

    audit_payload: dict[str, object] = {
        "completion_status": "complete",
        "step53_phase_c_validation_policy_complete": True,
        "phase_c_version": STEP53_PHASE_C_VERSION,
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "candidate_membership_sha256": EXPECTED_CANDIDATE_MEMBERSHIP_SHA256,
        "candidate_table_sha256": EXPECTED_CANDIDATE_TABLE_SHA256,
        "validation_policy_frozen": True,
        "objective_definition_count": len(OBJECTIVE_SPECS),
        "frozen_feature_direction_count": len(EXPECTED_FEATURE_DIRECTIONS),
        "primary_construction_control_count": len(PRIMARY_CONSTRUCTION_CONTROLS),
        "selector_baseline_comparison_count": len(SELECTOR_BASELINE_PLAN),
        "pareto_claim_scope": "frozen_candidate_cohort_only",
        "global_eight_node_pareto_claim_allowed": False,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "formal_libraries_modified": False,
        "formal_evidence_modified": False,
        "theorem_candidate_proof_status_modified": False,
        "full_performance_core_count_known": False,
        "formal_eight_node_search_started": False,
        "global_eight_node_production_authorized": False,
        "inputs": inputs,
        "protected_hashes_before": protected_before,
        "protected_hashes_after": protected_after,
        "protected_hashes_unchanged": protected_before == protected_after,
        "next_irreversible_boundary": (
            "first_exact_eight_node_R1_T_0.02_math_J_wc_objective_reveal"
        ),
    }
    atomic_write_json(audit_payload, audit_path)

    artifacts = (policy_path, audit_path)
    manifest_payload: dict[str, object] = {
        "phase_c_version": STEP53_PHASE_C_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": {
            str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
            for path in artifacts
        },
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "candidate_membership_sha256": EXPECTED_CANDIDATE_MEMBERSHIP_SHA256,
        "validation_policy_frozen": True,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "global_eight_node_pareto_claim_allowed": False,
    }
    atomic_write_json(manifest_payload, manifest_path)
    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=root,
        required_artifact_count=2,
    )

    outputs = {
        "policy": str(policy_path),
        "audit": str(audit_path),
        "manifest": str(manifest_path),
    }
    return {
        "phase_c_version": STEP53_PHASE_C_VERSION,
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "candidate_membership_sha256": EXPECTED_CANDIDATE_MEMBERSHIP_SHA256,
        "validation_policy_frozen": True,
        "manifest_sha256": str(manifest["manifest_sha256"]),
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "global_eight_node_pareto_claim_allowed": False,
    }, outputs


__all__ = [
    "EXPECTED_CANDIDATE_COUNT",
    "EXPECTED_CANDIDATE_MEMBERSHIP_SHA256",
    "EXPECTED_CANDIDATE_TABLE_SHA256",
    "EXPECTED_FEATURE_DIRECTIONS",
    "EightNodeValidationPolicy",
    "OBJECTIVE_SPECS",
    "PRIMARY_CONSTRUCTION_CONTROLS",
    "SELECTOR_BASELINE_PLAN",
    "STEP53_PHASE_C_VERSION",
    "freeze_validation_policy",
    "verify_phase_c_inputs",
]
