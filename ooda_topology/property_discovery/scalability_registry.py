"""Integrate Step 49 theorem-candidate resolutions into a scalability registry.

This module does not promote any frozen empirical theorem candidate to proved
status. It verifies the five sealed Step 49 resolution groups, preserves the
frozen candidate register, and materializes a machine-readable registry that
separates exact mathematics, disproved universal ranking claims, recommended
roles, and pending 8-node-and-larger validation.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final


SCALABILITY_REGISTRY_VERSION: Final[str] = "property-scalability-registry-1.0.0"
CONSTRUCTION_POLICY_VERSION: Final[str] = "large-scale-construction-policy-1.0.0"
FROZEN_PROOF_STATUS: Final[str] = "not_proved"
CANDIDATE_REGISTER_RELATIVE_PATH: Final[str] = (
    "results/tables/theorem_candidate_register.csv"
)

RESOLUTION_GROUPS: Final[tuple[dict[str, object], ...]] = (
    {
        "group_id": "step49_part1_symmetric_part",
        "audit_path": "results/logs/symmetric_part_theorem_resolution_audit.json",
        "manifest_path": "results/logs/symmetric_part_theorem_resolution_manifest.json",
        "sealed_field": "symmetric_part_theorem_resolution_sealed",
        "expected_resolution": (
            "proved_sufficient_bounds_but_universal_monotone_ranking_false"
        ),
        "candidates": ("grounded_symmetric_part_eigen_min",),
    },
    {
        "group_id": "step49_part2_singular_inverse",
        "audit_path": "results/logs/singular_inverse_theorem_resolution_audit.json",
        "manifest_path": "results/logs/singular_inverse_theorem_resolution_manifest.json",
        "sealed_field": "singular_inverse_theorem_resolution_sealed",
        "expected_resolution": (
            "exact_reciprocal_identity_and_spd_formula_but_universal_dynamic_ranking_false"
        ),
        "candidates": ("grounded_singular_min", "grounded_inverse_norm_2"),
    },
    {
        "group_id": "step49_part3_condition_frobenius",
        "audit_path": "results/logs/condition_frobenius_theorem_resolution_audit.json",
        "manifest_path": (
            "results/logs/condition_frobenius_theorem_resolution_manifest.json"
        ),
        "sealed_field": "condition_frobenius_theorem_resolution_sealed",
        "expected_resolution": (
            "exact_singular_spectrum_identities_and_recommended_joint_screening_"
            "but_universal_dynamic_ranking_false"
        ),
        "candidates": (
            "grounded_condition_number_2",
            "grounded_inverse_frobenius_per_sqrt_follower",
        ),
    },
    {
        "group_id": "step49_part4_edge_allocation",
        "audit_path": "results/logs/edge_allocation_theorem_resolution_audit.json",
        "manifest_path": "results/logs/edge_allocation_theorem_resolution_manifest.json",
        "sealed_field": "edge_allocation_theorem_resolution_sealed",
        "expected_resolution": (
            "exact_edge_allocation_identities_and_recommended_root_backbone_"
            "redundancy_policy_but_universal_dynamic_ranking_false"
        ),
        "candidates": (
            "root_outgoing_edge_share",
            "follower_out_degree_mean",
            "grounded_offdiagonal_frobenius_per_sqrt_follower",
        ),
    },
    {
        "group_id": "step49_part5_root_distance",
        "audit_path": "results/logs/root_distance_theorem_resolution_audit.json",
        "manifest_path": "results/logs/root_distance_theorem_resolution_manifest.json",
        "sealed_field": "root_distance_theorem_resolution_sealed",
        "expected_resolution": (
            "exact_root_distance_bounds_and_derived_cross_scale_normalization_"
            "with_recommended_depth_control_but_universal_dynamic_ranking_false"
        ),
        "candidates": ("root_distance_mean", "root_distance_max"),
    },
)


@dataclass(frozen=True, slots=True)
class ScalabilityResolution:
    feature_name: str
    resolution_group: str
    exact_mathematical_status: str
    universal_dynamic_ranking: bool
    recommended_stage: str
    recommended_role: str
    construction_priority: int
    dimension_independent_basis: str
    external_large_scale_validation_status: str
    final_decision_authority: str
    frozen_proof_status: str = FROZEN_PROOF_STATUS

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


RESOLUTIONS: Final[tuple[ScalabilityResolution, ...]] = (
    ScalabilityResolution(
        "grounded_symmetric_part_eigen_min",
        "step49_part1_symmetric_part",
        "proved_sufficient_2norm_contraction_settling_energy_and_inverse_bounds_when_positive_not_necessary_for_stability",
        False,
        "formal_certificate",
        "primary_analytic_certificate_when_symmetric_part_is_positive",
        1,
        "lambda_min((Lg+Lg.T)/2)>0 gives dimension-independent norm bounds",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "grounded_singular_min",
        "step49_part2_singular_inverse",
        "exact_reciprocal_partner_of_inverse_2norm_and_exact_SPD_dynamic_formula",
        False,
        "matrix_diagnostic",
        "secondary_singular_spectrum_strength_indicator_not_final_dynamic_rank",
        5,
        "sigma_min(Lg) is defined for arbitrary follower dimension",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "grounded_inverse_norm_2",
        "step49_part2_singular_inverse",
        "exact_identity_inverse_2norm_equals_reciprocal_grounded_singular_min",
        False,
        "matrix_diagnostic",
        "exact_conditioning_strength_companion_not_independent_dynamic_rank",
        6,
        "operator inverse norm identity holds for arbitrary nonsingular Lg",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "grounded_inverse_frobenius_per_sqrt_follower",
        "step49_part3_condition_frobenius",
        "proved_RMS_reciprocal_singular_value_identity_bounds_and_scaling",
        False,
        "fast_matrix_screen",
        "primary_broad_fast_matrix_screening_feature",
        3,
        "normalized RMS reciprocal singular values provide cross-dimension scale",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "grounded_condition_number_2",
        "step49_part3_condition_frobenius",
        "proved_condition_number_singular_value_identity",
        False,
        "secondary_matrix_diagnostic",
        "anisotropy_diagnostic_and_tie_break_only",
        7,
        "sigma_max(Lg)/sigma_min(Lg) is dimension independent as a definition",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "root_outgoing_edge_share",
        "step49_part4_edge_allocation",
        "proved_exact_edge_budget_identity_with_follower_mean_outdegree",
        False,
        "candidate_construction",
        "primary_root_broadcast_backbone_budget_control",
        1,
        "dimensionless root-edge share is directly comparable across graph sizes",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "grounded_offdiagonal_frobenius_per_sqrt_follower",
        "step49_part4_edge_allocation",
        "proved_square_equals_follower_to_follower_edges_per_follower",
        False,
        "candidate_construction",
        "secondary_internal_redundancy_budget_control",
        2,
        "normalized squared feature is follower-internal edge density per follower",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "follower_out_degree_mean",
        "step49_part4_edge_allocation",
        "proved_derived_budget_accounting_not_independent_at_fixed_m_and_q",
        False,
        "accounting_diagnostic",
        "derived_budget_accounting_not_independent",
        9,
        "normalized mean degree has an exact edge-budget relation for arbitrary q",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "root_distance_max",
        "step49_part5_root_distance",
        "proved_root_distance_bounds_and_cross_scale_excess_normalization",
        False,
        "candidate_construction",
        "primary_worst_case_root_depth_constraint",
        1,
        "raw hop depth is operational; normalized excess depth is cross-scale",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
    ScalabilityResolution(
        "root_distance_mean",
        "step49_part5_root_distance",
        "proved_mean_distance_bounds_root_outdegree_lower_bound_and_normalization",
        False,
        "fast_structural_screen",
        "secondary_average_root_depth_screen_and_tie_break",
        4,
        "raw mean hops plus normalized excess mean support cross-scale comparison",
        "pending_8_node_and_larger",
        "exact_R1_strict_T_0.02_math_and_J_wc",
    ),
)


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return data


def _manifest_hash_failures(
    project_root: Path,
    manifest: dict[str, object],
) -> list[str]:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Resolution manifest is missing an artifacts object.")
    failures: list[str] = []
    for recorded_path, expected_hash in artifacts.items():
        artifact_path = Path(str(recorded_path))
        if not artifact_path.is_absolute():
            artifact_path = project_root / artifact_path
        if not artifact_path.is_file():
            failures.append(str(recorded_path))
            continue
        if _sha256(artifact_path) != str(expected_hash).lower():
            failures.append(str(recorded_path))
    return failures


def expected_candidate_names() -> tuple[str, ...]:
    return tuple(item.feature_name for item in RESOLUTIONS)


def validate_static_registry() -> None:
    names = expected_candidate_names()
    if len(names) != 10 or len(set(names)) != 10:
        raise ValueError("The scalability registry must contain ten unique candidates.")
    group_candidates = tuple(
        str(candidate)
        for group in RESOLUTION_GROUPS
        for candidate in tuple(group["candidates"])
    )
    if set(names) != set(group_candidates):
        raise ValueError("Resolution-group coverage does not match registry candidates.")
    for item in RESOLUTIONS:
        if item.frozen_proof_status != FROZEN_PROOF_STATUS:
            raise ValueError("A frozen empirical theorem candidate was promoted.")
        if item.universal_dynamic_ranking:
            raise ValueError("Universal dynamic ranking must remain false.")
        if item.external_large_scale_validation_status != "pending_8_node_and_larger":
            raise ValueError("External large-scale validation must remain pending.")
        if item.final_decision_authority != "exact_R1_strict_T_0.02_math_and_J_wc":
            raise ValueError("Frozen exact decision authority was changed.")


def _read_candidate_register(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_project_inputs(project_root: Path) -> dict[str, object]:
    root = project_root.resolve()
    register_path = root / CANDIDATE_REGISTER_RELATIVE_PATH
    if not register_path.is_file():
        raise FileNotFoundError(register_path)
    register_hash_before = _sha256(register_path)
    register_rows = _read_candidate_register(register_path)
    if len(register_rows) != 10:
        raise ValueError("Expected exactly ten theorem-candidate rows.")
    register_names = [str(row.get("feature_name", "")) for row in register_rows]
    if set(register_names) != set(expected_candidate_names()):
        raise ValueError("Frozen theorem-candidate names do not match Step 50 registry.")
    non_frozen_status = [
        name
        for name, row in zip(register_names, register_rows, strict=True)
        if str(row.get("proof_status", "")) != FROZEN_PROOF_STATUS
    ]
    if non_frozen_status:
        raise ValueError(
            "Frozen theorem-candidate proof status changed: "
            + ", ".join(non_frozen_status)
        )

    group_records: list[dict[str, object]] = []
    all_manifest_failures: list[str] = []
    for group in RESOLUTION_GROUPS:
        audit_path = root / str(group["audit_path"])
        manifest_path = root / str(group["manifest_path"])
        if not audit_path.is_file():
            raise FileNotFoundError(audit_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        audit = _load_json(audit_path)
        manifest = _load_json(manifest_path)
        sealed_field = str(group["sealed_field"])
        if not bool(audit.get(sealed_field)):
            raise ValueError(f"Resolution group is not sealed: {group['group_id']}")
        if not bool(audit.get("all_validation_checks_true")):
            raise ValueError(
                f"Resolution validation is not fully true: {group['group_id']}"
            )
        if not bool(audit.get("all_candidate_proof_status_not_proved")):
            raise ValueError(
                f"Frozen proof-status boundary failed: {group['group_id']}"
            )
        if not bool(audit.get("theorem_candidate_register_hash_unchanged")):
            raise ValueError(
                f"Candidate-register hash boundary failed: {group['group_id']}"
            )
        if str(audit.get("candidate_resolution")) != str(group["expected_resolution"]):
            raise ValueError(
                f"Unexpected candidate resolution: {group['group_id']}"
            )
        failures = _manifest_hash_failures(root, manifest)
        if failures:
            all_manifest_failures.extend(
                f"{group['group_id']}::{failure}" for failure in failures
            )
        group_records.append(
            {
                "group_id": str(group["group_id"]),
                "candidate_count": len(tuple(group["candidates"])),
                "candidate_resolution": str(audit["candidate_resolution"]),
                "manifest_artifact_count": int(manifest.get("artifact_count", 0)),
                "manifest_hash_failure_count": len(failures),
            }
        )
    if all_manifest_failures:
        raise ValueError(
            "Step 49 manifest verification failed: "
            + ", ".join(all_manifest_failures)
        )
    register_hash_after = _sha256(register_path)
    if register_hash_before != register_hash_after:
        raise ValueError("The frozen theorem-candidate register changed during audit.")
    return {
        "step49_resolution_group_count": len(RESOLUTION_GROUPS),
        "step49_resolved_candidate_count": len(expected_candidate_names()),
        "all_step49_resolution_groups_sealed": True,
        "all_step49_manifests_valid": True,
        "all_candidate_proof_status_not_proved": True,
        "theorem_candidate_register_sha256_before": register_hash_before,
        "theorem_candidate_register_sha256_after": register_hash_after,
        "theorem_candidate_register_hash_unchanged": True,
        "resolution_groups": group_records,
    }


def construction_policy() -> dict[str, object]:
    return {
        "policy_version": CONSTRUCTION_POLICY_VERSION,
        "source_registry_version": SCALABILITY_REGISTRY_VERSION,
        "formal_candidate_count": 10,
        "formal_candidate_proof_status": FROZEN_PROOF_STATUS,
        "primary_construction_controls": [
            {
                "feature_name": "root_outgoing_edge_share",
                "role": "root_broadcast_backbone_budget_control",
            },
            {
                "feature_name": "root_distance_max",
                "role": "worst_case_root_depth_hard_or_tiered_constraint",
            },
            {
                "feature_name": (
                    "grounded_offdiagonal_frobenius_per_sqrt_follower"
                ),
                "role": "follower_internal_redundancy_budget_control",
            },
        ],
        "fast_screening_order": [
            "root_distance_mean",
            "grounded_inverse_frobenius_per_sqrt_follower",
            "grounded_condition_number_2",
        ],
        "formal_certificate_order": [
            "grounded_symmetric_part_eigen_min",
            "grounded_singular_min",
            "grounded_inverse_norm_2",
        ],
        "derived_accounting_only": ["follower_out_degree_mean"],
        "cross_scale_derived_diagnostics": [
            "root_distance_mean_excess_normalized",
            "root_distance_max_excess_normalized",
        ],
        "final_exact_decision_authority": [
            "single_edge_failure_retention_R1",
            "strict_settling_time_T_0.02_math",
            "worst_case_error_energy_J_wc",
        ],
        "large_scale_validation_boundary": {
            "eight_node_and_larger_external_validation_required": True,
            "universal_optimal_threshold_claimed": False,
            "universal_dynamic_ranking_claimed": False,
            "retain_multiple_structural_tiers_for_validation": True,
        },
        "eight_node_transition_protocol": [
            "Generate only OODA-legal root-reachable candidates.",
            "Preserve multiple root-backbone, worst-depth, and internal-redundancy tiers.",
            "Apply cheap structural screens before matrix screens.",
            "Use the normalized inverse-Frobenius feature as the primary broad matrix screen.",
            "Use a positive symmetric-part certificate when available, but never require it.",
            "Compute exact R1 and strict dynamic objectives on the retained candidate set.",
            "Do not infer universal thresholds from 4-7 node evidence before 8-node validation.",
        ],
    }


def write_outputs(project_root: Path) -> dict[str, str]:
    validate_static_registry()
    root = project_root.resolve()
    input_audit = verify_project_inputs(root)
    register_path = root / CANDIDATE_REGISTER_RELATIVE_PATH
    register_hash_before = _sha256(register_path)

    tables_dir = root / "results/tables"
    logs_dir = root / "results/logs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    registry_path = tables_dir / "property_scalability_registry.csv"
    summary_path = tables_dir / "step49_candidate_resolution_summary.csv"
    policy_path = logs_dir / "large_scale_construction_policy_v1.json"
    audit_path = logs_dir / "step50_scalability_registry_audit.json"
    manifest_path = logs_dir / "step50_scalability_registry_manifest.json"

    registry_fields = list(RESOLUTIONS[0].to_dict())
    with registry_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=registry_fields)
        writer.writeheader()
        writer.writerows(item.to_dict() for item in RESOLUTIONS)

    group_by_candidate = {
        str(candidate): str(group["expected_resolution"])
        for group in RESOLUTION_GROUPS
        for candidate in tuple(group["candidates"])
    }
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "feature_name",
            "resolution_group",
            "candidate_resolution",
            "frozen_proof_status",
            "universal_dynamic_ranking",
            "external_large_scale_validation_status",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in RESOLUTIONS:
            writer.writerow(
                {
                    "feature_name": item.feature_name,
                    "resolution_group": item.resolution_group,
                    "candidate_resolution": group_by_candidate[item.feature_name],
                    "frozen_proof_status": item.frozen_proof_status,
                    "universal_dynamic_ranking": item.universal_dynamic_ranking,
                    "external_large_scale_validation_status": (
                        item.external_large_scale_validation_status
                    ),
                }
            )

    policy_path.write_text(
        json.dumps(construction_policy(), ensure_ascii=True, indent=2) + "\n",
        encoding="ascii",
    )

    register_hash_after = _sha256(register_path)
    if register_hash_before != register_hash_after:
        raise ValueError("Frozen candidate register changed while writing Step 50 outputs.")

    audit = {
        "completion_status": "complete",
        "step50_scalability_registry_complete": True,
        "registry_version": SCALABILITY_REGISTRY_VERSION,
        "construction_policy_version": CONSTRUCTION_POLICY_VERSION,
        **input_audit,
        "registry_candidate_count": len(RESOLUTIONS),
        "registry_candidate_names": list(expected_candidate_names()),
        "all_registry_universal_dynamic_ranking_false": all(
            not item.universal_dynamic_ranking for item in RESOLUTIONS
        ),
        "external_large_scale_validation_pending_count": sum(
            item.external_large_scale_validation_status
            == "pending_8_node_and_larger"
            for item in RESOLUTIONS
        ),
        "derived_cross_scale_features_are_formal_candidates": False,
        "formal_evidence_modified": False,
        "theorem_candidate_register_modified": False,
        "theorem_candidate_proof_status_modified": False,
        "eight_node_formal_search_started": False,
        "important_boundary": (
            "Step 50 integrates the ten frozen Step 49 candidate resolutions. "
            "It does not promote empirical candidates to proved theorem status, "
            "does not start formal 8-node search, and does not claim universal "
            "dynamic ranking or universal large-scale thresholds."
        ),
    }
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=True, indent=2) + "\n",
        encoding="ascii",
    )

    artifact_paths = (registry_path, summary_path, policy_path, audit_path)
    manifest = {
        "manifest_version": "1.0.0",
        "artifact_count": len(artifact_paths),
        "artifacts": {
            str(path.relative_to(root)).replace("\\", "/"): _sha256(path)
            for path in artifact_paths
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2) + "\n",
        encoding="ascii",
    )

    return {
        "registry_path": str(registry_path),
        "summary_path": str(summary_path),
        "policy_path": str(policy_path),
        "audit_path": str(audit_path),
        "manifest_path": str(manifest_path),
    }
