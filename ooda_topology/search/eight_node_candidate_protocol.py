"""Leakage-safe Step 53 protocol for eight-node candidate construction.

Step 53 begins after the exact Step 52 direct-performance-core prefix through
15 edges has been sealed.  This module freezes what may be used to *construct*
and *screen* eight-node candidates before any eight-node objective label is
read or computed.  The exact objectives R1, strict T_0.02^math, and J_wc remain
locked until a later candidate-cohort manifest is frozen.

The protocol deliberately separates three things:

1. immutable evidence inherited from Step 50 and Step 52;
2. construction/screening information that is allowed before candidate freeze;
3. objective labels that are forbidden before candidate freeze.

No eight-node strict metric is evaluated here, no candidate cohort is generated
here, and no global eight-node Pareto claim is authorized here.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Iterable

from ooda_topology.property_discovery.pipeline_utils import (
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    validate_artifact_manifest,
)
from ooda_topology.property_discovery.scalability_registry import (
    CONSTRUCTION_POLICY_VERSION,
    SCALABILITY_REGISTRY_VERSION,
    construction_policy,
    expected_candidate_names,
    verify_project_inputs as verify_step50_inputs,
)


STEP53_PROTOCOL_VERSION: Final[str] = "eight-node-candidate-protocol-1.0.0"
STEP53_NODE_COUNT: Final[int] = 8
STEP53_FOLLOWER_COUNT: Final[int] = 7
STEP53_SOURCE_EDGE_MIN: Final[int] = 7
STEP53_SOURCE_EDGE_MAX: Final[int] = 15
STEP53_EXACT_PREFIX_COUNTS: Final[tuple[tuple[int, int], ...]] = (
    (7, 115),
    (8, 1_957),
    (9, 20_888),
    (10, 152_923),
    (11, 824_976),
    (12, 3_426_811),
    (13, 11_350_697),
    (14, 30_766_289),
    (15, 69_610_530),
)
STEP53_EXACT_PREFIX_TOTAL: Final[int] = 116_155_186
STEP52_EDGE15_FRONTIER_SHA256: Final[str] = (
    "15130b2483603e9f523ec92ff802217744b1f5b2385b32587273d52e90574b81"
)
STEP52_EDGE15_AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step52_phase_e_v1_6_edge15_expansion_audit.json"
)
STEP52_EDGE15_MANIFEST_RELATIVE_PATH: Final[str] = (
    "results/logs/step52_phase_e_v1_6_edge15_expansion_manifest.json"
)

STEP50_REGISTRY_RELATIVE_PATH: Final[str] = (
    "results/tables/property_scalability_registry.csv"
)
STEP50_POLICY_RELATIVE_PATH: Final[str] = (
    "results/logs/large_scale_construction_policy_v1.json"
)
STEP50_AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step50_scalability_registry_audit.json"
)
STEP50_MANIFEST_RELATIVE_PATH: Final[str] = (
    "results/logs/step50_scalability_registry_manifest.json"
)
THEOREM_REGISTER_RELATIVE_PATH: Final[str] = (
    "results/tables/theorem_candidate_register.csv"
)

PRIMARY_CONSTRUCTION_CONTROLS: Final[tuple[str, ...]] = (
    "root_outgoing_edge_share",
    "root_distance_max",
    "grounded_offdiagonal_frobenius_per_sqrt_follower",
)
FAST_SCREENING_FEATURES: Final[tuple[str, ...]] = (
    "root_distance_mean",
    "grounded_inverse_frobenius_per_sqrt_follower",
    "grounded_condition_number_2",
)
FORMAL_CERTIFICATE_DIAGNOSTICS: Final[tuple[str, ...]] = (
    "grounded_symmetric_part_eigen_min",
    "grounded_singular_min",
    "grounded_inverse_norm_2",
)
DERIVED_ACCOUNTING_FEATURES: Final[tuple[str, ...]] = (
    "follower_out_degree_mean",
)

PRESELECTION_ALWAYS_ALLOWED_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "node_count",
        "follower_count",
        "configuration_id",
        "configuration_tuple",
        "canonical_core_code",
        "core_edge_count",
        "edge_count",
        "root_outgoing_edge_count",
        "follower_to_follower_edge_count",
        "follower_scc_count",
        "is_root_reachable",
        "is_ooda_legal",
        "admissible_configuration_count",
    }
)

PRESELECTION_FORBIDDEN_LABELS: Final[frozenset[str]] = frozenset(
    {
        "single_edge_failure_retention_R1",
        "single_edge_survive_count",
        "single_edge_survival_total",
        "single_edge_survival_rate",
        "effective_single_edge_survive_count",
        "effective_single_edge_survival_total",
        "effective_single_edge_survival_rate",
        "strict_settling_time_T_0.02_math",
        "settling_time_math_eps_0_01",
        "settling_time_math_eps_0_02",
        "settling_time_math_eps_0_05",
        "settling_time_basis_eps_0_02",
        "worst_case_error_energy_J_wc",
        "worst_case_error_energy",
        "is_config_pareto",
        "is_node_size_global_pareto",
        "is_configuration_fastest",
        "is_node_size_main",
        "pareto_rank",
        "pareto_layer",
        "is_candidate_pareto",
        "is_best_candidate",
    }
)


@dataclass(frozen=True, slots=True)
class EightNodeCandidateProtocol:
    """Frozen Step 53 Phase-A construction and leakage boundary."""

    protocol_version: str = STEP53_PROTOCOL_VERSION
    node_count: int = STEP53_NODE_COUNT
    follower_count: int = STEP53_FOLLOWER_COUNT
    source_edge_min: int = STEP53_SOURCE_EDGE_MIN
    source_edge_max: int = STEP53_SOURCE_EDGE_MAX
    source_kind: str = "sealed_exact_direct_performance_core_prefix"
    root_incoming_edges_allowed: bool = False
    require_ooda_legal: bool = True
    require_root_reachable: bool = True
    preserve_every_available_edge_layer: bool = True
    preserve_multiple_structural_tiers: bool = True
    weighted_composite_score_allowed: bool = False
    eight_node_objective_labels_locked_before_candidate_freeze: bool = True
    candidate_cohort_must_be_hashed_before_objective_access: bool = True
    validation_policy_must_be_frozen_before_objective_access: bool = True
    step50_artifacts_read_only: bool = True
    step52_artifacts_read_only: bool = True
    formal_libraries_read_only: bool = True
    global_eight_node_pareto_claim_allowed: bool = False

    def __post_init__(self) -> None:
        if self.protocol_version != STEP53_PROTOCOL_VERSION:
            raise ValueError("Unexpected Step 53 protocol version.")
        if self.node_count != 8 or self.follower_count != 7:
            raise ValueError("Step 53 Phase A is frozen to the eight-node study.")
        if (self.source_edge_min, self.source_edge_max) != (7, 15):
            raise ValueError("The sealed Step 52 exact prefix must remain edges 7--15.")
        if self.root_incoming_edges_allowed:
            raise ValueError("Root-incoming edges must remain excluded from construction.")
        if not self.require_ooda_legal or not self.require_root_reachable:
            raise ValueError("Candidate feasibility requirements cannot be relaxed.")
        if self.weighted_composite_score_allowed:
            raise ValueError("Step 53 Phase A forbids a tuned weighted composite score.")
        if not self.eight_node_objective_labels_locked_before_candidate_freeze:
            raise ValueError("Eight-node objective labels must remain locked.")
        if self.global_eight_node_pareto_claim_allowed:
            raise ValueError("Step 53 Phase A cannot authorize a global Pareto claim.")

    def allowed_preselection_features(self) -> frozenset[str]:
        """Return every frozen feature allowed before candidate-cohort freeze."""

        return frozenset(
            PRIMARY_CONSTRUCTION_CONTROLS
            + FAST_SCREENING_FEATURES
            + FORMAL_CERTIFICATE_DIAGNOSTICS
            + DERIVED_ACCOUNTING_FEATURES
        )

    def assert_preselection_access(self, fields: Iterable[str]) -> None:
        """Reject any preselection request containing a locked eight-node label."""

        requested = frozenset(str(field) for field in fields)
        forbidden = sorted(requested.intersection(PRESELECTION_FORBIDDEN_LABELS))
        if forbidden:
            raise PermissionError(
                "Eight-node objective labels are locked before candidate freeze: "
                + ", ".join(forbidden)
            )
        allowed = self.allowed_preselection_features() | PRESELECTION_ALWAYS_ALLOWED_FIELDS
        unknown = sorted(requested.difference(allowed))
        if unknown:
            raise PermissionError(
                "Unregistered Step 53 preselection fields are forbidden: "
                + ", ".join(unknown)
            )

    def to_payload(self) -> dict[str, object]:
        """Return the stable machine-readable Phase-A protocol payload."""

        payload = asdict(self)
        payload.update(
            {
                "source_exact_prefix_counts": [
                    {"edge_count": edge_count, "direct_core_count": core_count}
                    for edge_count, core_count in STEP53_EXACT_PREFIX_COUNTS
                ],
                "source_exact_prefix_total": STEP53_EXACT_PREFIX_TOTAL,
                "primary_construction_controls": list(PRIMARY_CONSTRUCTION_CONTROLS),
                "fast_screening_features": list(FAST_SCREENING_FEATURES),
                "formal_certificate_diagnostics": list(
                    FORMAL_CERTIFICATE_DIAGNOSTICS
                ),
                "derived_accounting_features": list(DERIVED_ACCOUNTING_FEATURES),
                "preselection_always_allowed_fields": sorted(
                    PRESELECTION_ALWAYS_ALLOWED_FIELDS
                ),
                "preselection_forbidden_labels": sorted(
                    PRESELECTION_FORBIDDEN_LABELS
                ),
                "candidate_construction_commitments": [
                    "Use only OODA-legal root-reachable root-incoming-free cores.",
                    "Use every sealed exact source edge layer from 7 through 15.",
                    "Preserve multiple root-backbone, root-depth, and internal-redundancy tiers.",
                    (
                        "Use only Step 50 frozen features and their frozen roles "
                        "before candidate freeze."
                    ),
                    "Do not tune a weighted composite score from eight-node outcomes.",
                    "Use deterministic tie-breaking for every structural selection decision.",
                    (
                        "Freeze and SHA-256 hash the candidate cohort before any exact "
                        "R1, strict T, or J_wc access."
                    ),
                    "Freeze the validation policy before the first eight-node objective access.",
                ],
                "next_irreversible_boundary": (
                    "candidate_cohort_manifest_frozen_before_any_eight_node_objective_access"
                ),
            }
        )
        return payload


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _verify_step50(project_root: Path) -> dict[str, object]:
    step50_input_audit = verify_step50_inputs(project_root)
    registry_path = project_root / STEP50_REGISTRY_RELATIVE_PATH
    policy_path = project_root / STEP50_POLICY_RELATIVE_PATH
    audit_path = project_root / STEP50_AUDIT_RELATIVE_PATH
    manifest_path = project_root / STEP50_MANIFEST_RELATIVE_PATH
    register_path = project_root / THEOREM_REGISTER_RELATIVE_PATH
    for path in (registry_path, policy_path, audit_path, manifest_path, register_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=project_root,
        required_artifact_count=4,
    )
    audit = _load_json(audit_path)
    if audit.get("step50_scalability_registry_complete") is not True:
        raise RuntimeError("Step 50 scalability registry is not sealed complete.")
    if audit.get("eight_node_formal_search_started") is not False:
        raise RuntimeError("Step 50 unexpectedly reports eight-node formal search access.")
    if audit.get("all_candidate_proof_status_not_proved") is not True:
        raise RuntimeError("Frozen Step 50 proof-status boundary changed.")

    file_policy = _load_json(policy_path)
    if file_policy != construction_policy():
        raise RuntimeError("Sealed Step 50 construction policy differs from source policy.")
    if file_policy.get("policy_version") != CONSTRUCTION_POLICY_VERSION:
        raise RuntimeError("Unexpected Step 50 construction-policy version.")
    if file_policy.get("source_registry_version") != SCALABILITY_REGISTRY_VERSION:
        raise RuntimeError("Unexpected Step 50 scalability-registry version.")

    rows = _read_csv(registry_path)
    if len(rows) != 10:
        raise RuntimeError("Step 50 scalability registry must contain ten rows.")
    names = tuple(str(row["feature_name"]) for row in rows)
    if set(names) != set(expected_candidate_names()):
        raise RuntimeError("Step 50 feature identities changed.")
    if any(str(row["frozen_proof_status"]) != "not_proved" for row in rows):
        raise RuntimeError("A Step 50 candidate was promoted before eight-node validation.")
    if any(
        str(row["external_large_scale_validation_status"])
        != "pending_8_node_and_larger"
        for row in rows
    ):
        raise RuntimeError("Step 50 external-validation status changed prematurely.")

    expected_primary = [
        item["feature_name"] for item in file_policy["primary_construction_controls"]
    ]
    if expected_primary != list(PRIMARY_CONSTRUCTION_CONTROLS):
        raise RuntimeError("Step 53 primary controls do not match sealed Step 50 policy.")
    if list(file_policy["fast_screening_order"]) != list(FAST_SCREENING_FEATURES):
        raise RuntimeError("Step 53 screening order does not match sealed Step 50 policy.")
    if list(file_policy["formal_certificate_order"]) != list(
        FORMAL_CERTIFICATE_DIAGNOSTICS
    ):
        raise RuntimeError("Step 53 certificate order does not match sealed Step 50 policy.")
    if list(file_policy["derived_accounting_only"]) != list(
        DERIVED_ACCOUNTING_FEATURES
    ):
        raise RuntimeError("Step 53 derived-accounting role changed.")

    return {
        "step50_input_audit": step50_input_audit,
        "registry_sha256": sha256_file(registry_path),
        "policy_sha256": sha256_file(policy_path),
        "audit_sha256": sha256_file(audit_path),
        "manifest_sha256": sha256_file(manifest_path),
        "candidate_register_sha256": sha256_file(register_path),
        "manifest_artifact_count": int(manifest["artifact_count"]),
        "registry_candidate_count": len(rows),
    }


def _verify_step52(project_root: Path) -> dict[str, object]:
    audit_path = project_root / STEP52_EDGE15_AUDIT_RELATIVE_PATH
    manifest_path = project_root / STEP52_EDGE15_MANIFEST_RELATIVE_PATH
    for path in (audit_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    audit = _load_json(audit_path)
    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=project_root,
        required_artifact_count=3,
    )
    manifest_payload = manifest.get("payload")
    if not isinstance(manifest_payload, dict):
        raise RuntimeError("Step 52 v1.6 manifest payload is missing.")

    sealed_parent = audit.get("sealed_parent_frontier")
    expansion = audit.get("exact_edge15_expansion")
    status = audit.get("status")
    if not isinstance(sealed_parent, dict) or not isinstance(expansion, dict):
        raise RuntimeError("Step 52 v1.6 audit is missing exact frontier records.")
    if not isinstance(status, dict):
        raise RuntimeError("Step 52 v1.6 audit is missing status fields.")
    if int(sealed_parent.get("code_count", -1)) != 30_766_289:
        raise RuntimeError("Sealed edge14 parent count changed.")
    if int(expansion.get("parent_count", -1)) != 30_766_289:
        raise RuntimeError("Step 52 v1.6 edge14 parent count changed.")
    if int(expansion.get("child_count", -1)) != 69_610_530:
        raise RuntimeError("Sealed edge15 exact count changed.")
    if expansion.get("global_child_uniqueness_verified") is not True:
        raise RuntimeError("Step 52 v1.6 global child uniqueness is not sealed true.")
    if expansion.get("all_chunks_covered") is not True:
        raise RuntimeError("Step 52 v1.6 chunk coverage is not sealed true.")
    frontier_hash = str(expansion.get("child_frontier_sha256", "")).lower()
    if frontier_hash != STEP52_EDGE15_FRONTIER_SHA256:
        raise RuntimeError("Step 52 v1.6 edge15 frontier SHA-256 changed.")

    for edge_count in range(11, 16):
        if status.get(f"full_edge{edge_count}_count_known") is not True:
            raise RuntimeError(f"Step 52 exact edge{edge_count} status is not sealed true.")
    required_false = (
        "full_performance_core_count_known",
        "formal_eight_node_search_started",
        "global_eight_node_production_authorized",
        "global_eight_node_pareto_claim_allowed",
    )
    changed = [key for key in required_false if status.get(key) is not False]
    if changed:
        raise RuntimeError("Step 52 research boundary changed: " + ", ".join(changed))

    frontier_path = Path(str(expansion.get("child_frontier_path", "")))
    if not frontier_path.is_absolute():
        frontier_path = project_root / frontier_path
    if not frontier_path.is_file():
        raise FileNotFoundError(frontier_path)
    if sha256_file(frontier_path) != STEP52_EDGE15_FRONTIER_SHA256:
        raise RuntimeError("Sealed edge15 frontier file hash changed.")

    relative_frontier = str(frontier_path.resolve().relative_to(project_root)).replace(
        "\\", "/"
    )
    manifest_artifacts = manifest_payload.get("artifacts")
    if not isinstance(manifest_artifacts, dict):
        raise RuntimeError("Step 52 v1.6 manifest artifacts are missing.")
    manifest_frontier_hash = str(manifest_artifacts.get(relative_frontier, "")).lower()
    if manifest_frontier_hash != STEP52_EDGE15_FRONTIER_SHA256:
        raise RuntimeError(
            "Step 52 v1.6 manifest does not seal the expected edge15 frontier."
        )

    return {
        "audit_sha256": sha256_file(audit_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_artifact_count": int(manifest["artifact_count"]),
        "edge15_frontier_path": str(frontier_path.resolve()),
        "edge15_frontier_sha256": STEP52_EDGE15_FRONTIER_SHA256,
        "edge15_direct_core_count": 69_610_530,
        "exact_prefix_total": STEP53_EXACT_PREFIX_TOTAL,
        "full_performance_core_count_known": False,
    }


def validate_static_protocol() -> None:
    """Validate constants without reading project artifacts."""

    protocol = EightNodeCandidateProtocol()
    prefix = dict(STEP53_EXACT_PREFIX_COUNTS)
    if tuple(prefix) != tuple(range(7, 16)):
        raise RuntimeError("Step 53 exact source layers must be contiguous edges 7--15.")
    if sum(prefix.values()) != STEP53_EXACT_PREFIX_TOTAL:
        raise RuntimeError("Step 53 exact-prefix cumulative count changed.")
    allowed_features = protocol.allowed_preselection_features()
    if len(allowed_features) != 10:
        raise RuntimeError("Step 53 must inherit exactly ten frozen Step 50 features.")
    if allowed_features != frozenset(expected_candidate_names()):
        raise RuntimeError("Step 53 feature identities differ from frozen Step 50 candidates.")
    if allowed_features.intersection(PRESELECTION_FORBIDDEN_LABELS):
        raise RuntimeError("A forbidden objective label leaked into the preselection feature set.")
    protocol.assert_preselection_access(
        list(allowed_features) + list(PRESELECTION_ALWAYS_ALLOWED_FIELDS)
    )


def verify_project_inputs(project_root: Path) -> dict[str, object]:
    """Verify sealed Step 50 and Step 52 inputs without mutating them."""

    validate_static_protocol()
    root = project_root.resolve()
    step50 = _verify_step50(root)
    step52 = _verify_step52(root)
    return {
        "step50": step50,
        "step52": step52,
        "formal_evidence_modified": False,
        "theorem_candidate_proof_status_modified": False,
        "step50_artifacts_modified": False,
        "step52_artifacts_modified": False,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "candidate_cohort_generated": False,
        "candidate_cohort_frozen": False,
    }


def _write_source_layer_csv(path: Path) -> Path:
    rows = ["edge_count,direct_core_count,source_status"]
    rows.extend(
        f"{edge_count},{direct_core_count},sealed_exact"
        for edge_count, direct_core_count in STEP53_EXACT_PREFIX_COUNTS
    )
    return atomic_write_text("\n".join(rows) + "\n", path)


def write_outputs(project_root: Path) -> dict[str, str]:
    """Write the Step 53 Phase-A protocol, audit, source layers, and manifest."""

    root = project_root.resolve()
    protected_paths = {
        "candidate_register": root / THEOREM_REGISTER_RELATIVE_PATH,
        "step50_registry": root / STEP50_REGISTRY_RELATIVE_PATH,
        "step50_policy": root / STEP50_POLICY_RELATIVE_PATH,
        "step50_audit": root / STEP50_AUDIT_RELATIVE_PATH,
        "step50_manifest": root / STEP50_MANIFEST_RELATIVE_PATH,
        "step52_audit": root / STEP52_EDGE15_AUDIT_RELATIVE_PATH,
        "step52_manifest": root / STEP52_EDGE15_MANIFEST_RELATIVE_PATH,
    }
    protected_before = {
        key: sha256_file(path) for key, path in protected_paths.items()
    }
    input_audit = verify_project_inputs(root)

    logs_dir = root / "results/logs"
    tables_dir = root / "results/tables"
    protocol_path = logs_dir / "step53_eight_node_candidate_protocol.json"
    audit_path = logs_dir / "step53_eight_node_candidate_protocol_audit.json"
    manifest_path = logs_dir / "step53_eight_node_candidate_protocol_manifest.json"
    source_layers_path = tables_dir / "step53_eight_node_candidate_source_layers.csv"

    protocol = EightNodeCandidateProtocol()
    protocol_payload = protocol.to_payload()
    protocol_payload.update(
        {
            "source_step50_registry_sha256": input_audit["step50"]["registry_sha256"],
            "source_step50_policy_sha256": input_audit["step50"]["policy_sha256"],
            "source_step52_edge15_frontier_sha256": STEP52_EDGE15_FRONTIER_SHA256,
            "phase_a_status": {
                "candidate_cohort_generated": False,
                "candidate_cohort_frozen": False,
                "eight_node_objective_labels_accessed": False,
                "eight_node_objective_metrics_computed": False,
                "validation_policy_frozen": False,
                "global_eight_node_pareto_claim_allowed": False,
            },
        }
    )
    atomic_write_json(protocol_payload, protocol_path)
    _write_source_layer_csv(source_layers_path)

    protected_after = {
        key: sha256_file(path) for key, path in protected_paths.items()
    }
    changed = [
        key for key in protected_paths if protected_before[key] != protected_after[key]
    ]
    if changed:
        raise RuntimeError("Protected Step 50/52 artifacts changed: " + ", ".join(changed))

    audit_payload: dict[str, object] = {
        "completion_status": "complete",
        "step53_candidate_protocol_complete": True,
        "protocol_version": STEP53_PROTOCOL_VERSION,
        "node_count": STEP53_NODE_COUNT,
        "follower_count": STEP53_FOLLOWER_COUNT,
        "sealed_exact_source_edge_min": STEP53_SOURCE_EDGE_MIN,
        "sealed_exact_source_edge_max": STEP53_SOURCE_EDGE_MAX,
        "sealed_exact_source_layer_count": len(STEP53_EXACT_PREFIX_COUNTS),
        "sealed_exact_source_core_count": STEP53_EXACT_PREFIX_TOTAL,
        "step50_registry_version": SCALABILITY_REGISTRY_VERSION,
        "step50_policy_version": CONSTRUCTION_POLICY_VERSION,
        "step50_candidate_count": 10,
        "step50_all_candidate_proof_status_not_proved": True,
        "step52_edge15_direct_core_count": 69_610_530,
        "step52_edge15_frontier_sha256": STEP52_EDGE15_FRONTIER_SHA256,
        "full_performance_core_count_known": False,
        "formal_eight_node_search_started": False,
        "global_eight_node_production_authorized": False,
        "global_eight_node_pareto_claim_allowed": False,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "candidate_cohort_generated": False,
        "candidate_cohort_frozen": False,
        "validation_policy_frozen": False,
        "formal_libraries_modified": False,
        "formal_evidence_modified": False,
        "theorem_candidate_proof_status_modified": False,
        "protected_artifact_hashes_before": protected_before,
        "protected_artifact_hashes_after": protected_after,
        "protected_artifacts_unchanged": True,
        "input_audit": input_audit,
        "next_step": (
            "Generate a deterministic structural candidate cohort using only the frozen "
            "Step 50 controls, then freeze its manifest before any R1/T/J_wc access."
        ),
    }
    atomic_write_json(audit_payload, audit_path)

    artifacts = {
        str(protocol_path.relative_to(root)).replace("\\", "/"): sha256_file(protocol_path),
        str(source_layers_path.relative_to(root)).replace("\\", "/"): sha256_file(
            source_layers_path
        ),
        str(audit_path.relative_to(root)).replace("\\", "/"): sha256_file(audit_path),
    }
    manifest_payload: dict[str, object] = {
        "manifest_version": "1.0.0",
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "protocol_version": STEP53_PROTOCOL_VERSION,
        "eight_node_objective_labels_accessed": False,
        "candidate_cohort_frozen": False,
        "global_eight_node_pareto_claim_allowed": False,
    }
    atomic_write_json(manifest_payload, manifest_path)

    return {
        "protocol": str(protocol_path),
        "source_layers": str(source_layers_path),
        "audit": str(audit_path),
        "manifest": str(manifest_path),
    }


__all__ = [
    "DERIVED_ACCOUNTING_FEATURES",
    "EightNodeCandidateProtocol",
    "FAST_SCREENING_FEATURES",
    "FORMAL_CERTIFICATE_DIAGNOSTICS",
    "PRESELECTION_ALWAYS_ALLOWED_FIELDS",
    "PRESELECTION_FORBIDDEN_LABELS",
    "PRIMARY_CONSTRUCTION_CONTROLS",
    "STEP52_EDGE15_FRONTIER_SHA256",
    "STEP53_EXACT_PREFIX_COUNTS",
    "STEP53_EXACT_PREFIX_TOTAL",
    "STEP53_PROTOCOL_VERSION",
    "validate_static_protocol",
    "verify_project_inputs",
    "write_outputs",
]
