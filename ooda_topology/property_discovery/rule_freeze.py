"""Freeze Step 43 property hypotheses before seven-node holdout access.

Step 44 is the irreversible preregistration boundary.  It verifies every Step 43
artifact, freezes candidate identities and directions, preregisters the holdout
matching/evaluation policy, and emits a cryptographic unlock token.  No seven-node
label or target column is read in this stage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Mapping

import numpy as np
import pandas as pd

from ooda_topology.property_discovery.pipeline_utils import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    load_json_object,
    sha256_file,
    sha256_payload,
    stable_frame_records,
    validate_artifact_manifest,
)
from ooda_topology.property_discovery.protocol import (
    PROPERTY_DISCOVERY_PROTOCOL_VERSION,
)


PROPERTY_RULE_FREEZE_VERSION: Final[str] = "property-rule-freeze-1.0.0"
FROZEN_HOLDOUT_POLICY_VERSION: Final[str] = "seven-node-holdout-policy-1.0.0"
EXPECTED_STEP43_FINAL_SELECTED_COUNT: Final[int] = 634
EXPECTED_STEP43_STRICT_THREE_SCALE_COUNT: Final[int] = 71


@dataclass(frozen=True, slots=True)
class FrozenHoldoutPolicy:
    """Preregistered policy used once for the sealed seven-node holdout."""

    policy_version: str = FROZEN_HOLDOUT_POLICY_VERSION
    holdout_node_count: int = 7
    confirmatory_case_category: str = "global_pareto"
    secondary_case_category: str = "configuration_pareto_only"
    ordinary_control_definition: str = "is_config_pareto == False"
    exact_matching_columns: tuple[str, ...] = ("configuration_id", "edge_count")
    controls_per_case: int = 10
    maximum_control_pool_per_stratum: int = 1000
    control_priority: str = "lexicographically smallest full topology_id"
    control_assignment: str = "deterministic balanced circular assignment"
    primary_rule_tier: str = "strict_three_scale"
    secondary_rule_tier: str = "supported_two_or_more_scales"
    minimum_primary_evaluable_fraction: float = 0.80
    minimum_primary_direction_replication_rate: float = 0.65
    direction_replication_null_probability: float = 0.50
    global_direction_sign_test_alpha: float = 0.05
    minimum_positive_median_aligned_effect: float = 0.0
    individual_confirmation_fdr_alpha: float = 0.10
    individual_confirmation_minimum_aligned_rank_biserial: float = 0.10
    fdr_family: str = "primary_confirmatory_rules"
    holdout_execution_count: int = 1

    def __post_init__(self) -> None:
        if self.policy_version != FROZEN_HOLDOUT_POLICY_VERSION:
            raise ValueError("Unexpected frozen holdout policy version.")
        if self.holdout_node_count != 7:
            raise ValueError("The frozen holdout node count must remain seven.")
        if self.confirmatory_case_category != "global_pareto":
            raise ValueError("Global Pareto cases are the frozen confirmatory holdout.")
        if self.secondary_case_category != "configuration_pareto_only":
            raise ValueError("Configuration-only Pareto cases are the secondary holdout.")
        if self.controls_per_case <= 0 or self.maximum_control_pool_per_stratum <= 0:
            raise ValueError("Control counts must be positive.")
        if self.maximum_control_pool_per_stratum < self.controls_per_case:
            raise ValueError("Control-pool capacity cannot be smaller than controls_per_case.")
        fractions = (
            self.minimum_primary_evaluable_fraction,
            self.minimum_primary_direction_replication_rate,
            self.direction_replication_null_probability,
            self.global_direction_sign_test_alpha,
            self.individual_confirmation_fdr_alpha,
        )
        if any(not 0.0 < value <= 1.0 for value in fractions):
            raise ValueError("Frozen holdout fractions must lie in (0, 1].")
        if not 0.0 <= self.individual_confirmation_minimum_aligned_rank_biserial <= 1.0:
            raise ValueError("The aligned rank-biserial threshold must lie in [0, 1].")
        if self.holdout_execution_count != 1:
            raise ValueError("The holdout is preregistered for exactly one execution.")

    def to_payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["exact_matching_columns"] = list(self.exact_matching_columns)
        payload.update(
            {
                "primary_success_rule": (
                    "The seven-node global-Pareto holdout succeeds only when: "
                    "(1) the evaluable fraction of primary rules meets the frozen minimum; "
                    "(2) the predicted-direction replication rate meets the frozen minimum; "
                    "(3) an exact one-sided binomial sign test against probability 0.5 is "
                    "significant at the frozen alpha; and (4) the median aligned "
                    "rank-biserial effect is strictly positive."
                ),
                "individual_confirmation_rule": (
                    "A primary rule is individually confirmed only when its aligned "
                    "rank-biserial effect meets the frozen minimum and its BH-adjusted "
                    "q-value is at most the frozen individual alpha."
                ),
                "anti_tuning_rule": (
                    "No candidate identity, expected direction, threshold, rank, matching "
                    "rule, success criterion, or analysis family may be changed after the "
                    "seven-node labels are first accessed."
                ),
            }
        )
        return payload


@dataclass(frozen=True, slots=True)
class PropertyRuleFreezeResult:
    """Formal Step 44 output paths and conservation counts."""

    freeze_version: str
    frozen_rules_parquet: Path
    frozen_rules_csv: Path
    holdout_policy_json: Path
    frozen_rule_manifest_json: Path
    freeze_summary_csv: Path
    audit_json: Path
    artifact_manifest_json: Path
    frozen_rule_count: int
    primary_rule_count: int
    secondary_rule_count: int
    rule_set_digest: str
    holdout_unlock_token: str

    def __post_init__(self) -> None:
        if self.freeze_version != PROPERTY_RULE_FREEZE_VERSION:
            raise ValueError("Unexpected property-rule freeze version.")
        if self.frozen_rule_count != self.primary_rule_count + self.secondary_rule_count:
            raise ValueError("Frozen rule tier counts do not conserve.")
        if self.primary_rule_count <= 0 or self.secondary_rule_count < 0:
            raise ValueError("Frozen rule tier counts are invalid.")
        if len(self.rule_set_digest) != 64 or len(self.holdout_unlock_token) != 64:
            raise ValueError("Frozen digests must be complete SHA-256 values.")


def _bool_value(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def _validate_step43(project_root: Path) -> dict[str, object]:
    logs = project_root / "results" / "logs"
    audit_path = logs / "property_screening_audit.json"
    manifest_path = logs / "property_screening_manifest.json"
    selected_path = (
        project_root
        / "data"
        / "property_discovery"
        / "property_screening_v1"
        / "selected_property_candidates.parquet"
    )
    policy_path = (
        project_root
        / "data"
        / "property_discovery"
        / "property_screening_v1"
        / "property_screening_policy.json"
    )
    for path in (audit_path, manifest_path, selected_path, policy_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    audit = load_json_object(audit_path)
    required = {
        "completion_status": "complete",
        "property_screening_complete": True,
        "seven_node_holdout_evaluation_started": False,
        "seven_node_holdout_labels_accessed": False,
        "formal_target_columns_read": False,
        "formal_libraries_modified": False,
        "source_artifacts_modified": False,
        "final_selected_count": EXPECTED_STEP43_FINAL_SELECTED_COUNT,
        "strict_three_scale_count": EXPECTED_STEP43_STRICT_THREE_SCALE_COUNT,
    }
    changed = [key for key, value in required.items() if audit.get(key) != value]
    if changed:
        raise RuntimeError(
            "Step 43 audit is not the sealed preregistration source: "
            + ", ".join(changed)
        )
    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=project_root,
        required_artifact_count=11,
    )
    manifest_payload = manifest["payload"]
    if manifest_payload.get("seven_node_holdout_labels_accessed") is not False:
        raise RuntimeError("Step 43 manifest reports seven-node label access.")
    if manifest_payload.get("formal_libraries_modified") is not False:
        raise RuntimeError("Step 43 manifest reports formal-library modification.")
    return {
        "audit_path": audit_path,
        "audit": audit,
        "audit_sha256": sha256_file(audit_path),
        "manifest_path": manifest_path,
        "manifest": manifest,
        "selected_path": selected_path,
        "selected_sha256": sha256_file(selected_path),
        "policy_path": policy_path,
        "policy_sha256": sha256_file(policy_path),
    }


def _required_candidate_columns() -> tuple[str, ...]:
    return (
        "candidate_id",
        "candidate_type",
        "feature_name",
        "family",
        "effect_direction",
        "rank_biserial",
        "sign_consistency",
        "p_value",
        "q_value",
        "stability_tier",
        "strict_three_scale",
        "selected_for_rule_freezing",
        "redundancy_group_id",
        "redundancy_group_size",
        "case_count_valid",
        "nonzero_contrast_count",
        "supporting_scale_count",
        "opposing_scale_count",
        "supporting_category_count",
        "opposing_category_count",
    )


def build_frozen_rule_table(selected: pd.DataFrame) -> pd.DataFrame:
    """Create the deterministic immutable rule registry from Step 43 selections."""

    missing = [column for column in _required_candidate_columns() if column not in selected]
    if missing:
        raise ValueError("Step 43 selected table is missing: " + ", ".join(missing))
    frame = selected.copy()
    if frame["candidate_id"].duplicated().any():
        raise RuntimeError("Selected candidate identities must be unique.")
    if not frame["selected_for_rule_freezing"].map(_bool_value).all():
        raise RuntimeError("The selected table contains a non-freezable candidate.")
    directions = pd.to_numeric(frame["effect_direction"], errors="raise").astype(int)
    if not directions.isin((-1, 1)).all():
        raise RuntimeError("Every frozen rule must have a non-zero discovery direction.")
    frame["effect_direction"] = directions
    frame["expected_holdout_direction"] = np.where(
        directions > 0, "higher_in_pareto", "lower_in_pareto"
    )
    strict = frame["strict_three_scale"].map(_bool_value)
    frame["frozen_rule_tier"] = np.where(
        strict, "primary_confirmatory", "secondary_exploratory"
    )
    frame["holdout_analysis_family"] = np.where(
        strict, "primary_confirmatory_rules", "secondary_exploratory_rules"
    )
    frame["freeze_version"] = PROPERTY_RULE_FREEZE_VERSION
    frame["rule_definition_locked"] = True
    frame["direction_locked"] = True
    frame["thresholds_locked"] = True
    frame["holdout_labels_seen_at_freeze"] = False

    tier_order = frame["frozen_rule_tier"].map(
        {"primary_confirmatory": 0, "secondary_exploratory": 1}
    )
    frame = frame.assign(_tier_order=tier_order)
    frame = frame.sort_values(
        ["_tier_order", "q_value", "candidate_type", "candidate_id"],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).drop(columns="_tier_order")
    frame.insert(0, "frozen_rank", np.arange(1, len(frame) + 1, dtype=int))
    frame["rule_record_digest"] = [
        sha256_payload(record)
        for record in stable_frame_records(
            frame,
            columns=[
                "candidate_id",
                "candidate_type",
                "feature_name",
                "family",
                "effect_direction",
                "rank_biserial",
                "sign_consistency",
                "p_value",
                "q_value",
                "stability_tier",
                "strict_three_scale",
                "redundancy_group_id",
                "frozen_rule_tier",
                "holdout_analysis_family",
            ],
        )
    ]
    return frame.reset_index(drop=True)


def _rule_set_payload(frame: pd.DataFrame) -> list[dict[str, object]]:
    columns = (
        "frozen_rank",
        "candidate_id",
        "candidate_type",
        "feature_name",
        "family",
        "effect_direction",
        "expected_holdout_direction",
        "frozen_rule_tier",
        "holdout_analysis_family",
        "rank_biserial",
        "sign_consistency",
        "q_value",
        "redundancy_group_id",
        "rule_record_digest",
    )
    return stable_frame_records(frame, columns=columns)


def freeze_property_rules(
    project_root: str | Path,
    *,
    artifact_root: str | Path | None = None,
    holdout_policy: FrozenHoldoutPolicy | None = None,
) -> PropertyRuleFreezeResult:
    """Verify Step 43 and freeze all selected rules without holdout access."""

    project_path = Path(project_root).resolve()
    output_root = project_path if artifact_root is None else Path(artifact_root).resolve()
    upstream = _validate_step43(project_path)
    policy = holdout_policy or FrozenHoldoutPolicy()
    selected = pd.read_parquet(upstream["selected_path"])
    frozen = build_frozen_rule_table(selected)

    if len(frozen) != EXPECTED_STEP43_FINAL_SELECTED_COUNT:
        raise RuntimeError("Frozen rule count changed from the sealed Step 43 result.")
    primary_count = int(
        frozen["frozen_rule_tier"].eq("primary_confirmatory").sum()
    )
    if primary_count != EXPECTED_STEP43_STRICT_THREE_SCALE_COUNT:
        raise RuntimeError("Primary rule count changed from the sealed Step 43 result.")
    secondary_count = len(frozen) - primary_count

    rule_set_payload = _rule_set_payload(frozen)
    rule_set_digest = sha256_payload(
        {
            "freeze_version": PROPERTY_RULE_FREEZE_VERSION,
            "rules": rule_set_payload,
        }
    )
    policy_payload = policy.to_payload()
    holdout_policy_digest = sha256_payload(policy_payload)
    unlock_token = sha256_payload(
        {
            "protocol_version": PROPERTY_DISCOVERY_PROTOCOL_VERSION,
            "freeze_version": PROPERTY_RULE_FREEZE_VERSION,
            "rule_set_digest": rule_set_digest,
            "holdout_policy_digest": holdout_policy_digest,
            "step43_manifest_sha256": upstream["manifest"]["manifest_sha256"],
        }
    )

    data_root = output_root / "data" / "property_discovery" / "frozen_rules_v1"
    tables_root = output_root / "results" / "tables"
    logs_root = output_root / "results" / "logs"
    rules_path = atomic_write_parquet(frozen, data_root / "frozen_property_rules.parquet")
    rules_csv_path = atomic_write_csv(
        frozen, tables_root / "frozen_property_rules.csv"
    )
    policy_path = atomic_write_json(
        policy_payload, data_root / "frozen_holdout_policy.json"
    )

    summary = pd.DataFrame(
        [
            {
                "summary_level": "all",
                "summary_value": "all_frozen_rules",
                "rule_count": len(frozen),
            },
            {
                "summary_level": "rule_tier",
                "summary_value": "primary_confirmatory",
                "rule_count": primary_count,
            },
            {
                "summary_level": "rule_tier",
                "summary_value": "secondary_exploratory",
                "rule_count": secondary_count,
            },
            *[
                {
                    "summary_level": "candidate_type",
                    "summary_value": str(candidate_type),
                    "rule_count": int(len(group)),
                }
                for candidate_type, group in frozen.groupby(
                    "candidate_type", sort=True
                )
            ],
        ]
    )
    summary_path = atomic_write_csv(
        summary, tables_root / "property_rule_freeze_summary.csv"
    )

    source_hashes_before = {
        "step43_audit": upstream["audit_sha256"],
        "step43_manifest": upstream["manifest"]["manifest_sha256"],
        "step43_selected": upstream["selected_sha256"],
        "step43_policy": upstream["policy_sha256"],
    }
    source_hashes_after = {
        "step43_audit": sha256_file(upstream["audit_path"]),
        "step43_manifest": sha256_file(upstream["manifest_path"]),
        "step43_selected": sha256_file(upstream["selected_path"]),
        "step43_policy": sha256_file(upstream["policy_path"]),
    }
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("A sealed Step 43 source changed during rule freezing.")

    frozen_manifest_payload: dict[str, object] = {
        "manifest_version": "frozen-property-rule-manifest-1.0.0",
        "freeze_version": PROPERTY_RULE_FREEZE_VERSION,
        "protocol_version": PROPERTY_DISCOVERY_PROTOCOL_VERSION,
        "holdout_policy_version": FROZEN_HOLDOUT_POLICY_VERSION,
        "freeze_status": "immutable",
        "rules_frozen": True,
        "seven_node_holdout_evaluation_started": False,
        "seven_node_holdout_labels_accessed": False,
        "frozen_rule_count": len(frozen),
        "primary_rule_count": primary_count,
        "secondary_rule_count": secondary_count,
        "rule_set_digest": rule_set_digest,
        "holdout_policy_digest": holdout_policy_digest,
        "holdout_unlock_token": unlock_token,
        "source_step43_manifest_sha256": upstream["manifest"]["manifest_sha256"],
        "source_step43_audit_sha256": upstream["audit_sha256"],
        "frozen_rules_sha256": sha256_file(rules_path),
        "frozen_holdout_policy_sha256": sha256_file(policy_path),
        "anti_tuning_rule": policy_payload["anti_tuning_rule"],
    }
    frozen_manifest_path = atomic_write_json(
        frozen_manifest_payload, data_root / "frozen_rule_manifest.json"
    )

    audit_payload: dict[str, object] = {
        "freeze_version": PROPERTY_RULE_FREEZE_VERSION,
        "completion_status": "complete",
        "rules_frozen": True,
        "property_rule_freeze_complete": True,
        "seven_node_holdout_evaluation_started": False,
        "seven_node_holdout_labels_accessed": False,
        "formal_target_columns_read": False,
        "formal_libraries_modified": False,
        "step43_final_selected_count": int(upstream["audit"]["final_selected_count"]),
        "frozen_rule_count": len(frozen),
        "primary_rule_count": primary_count,
        "secondary_rule_count": secondary_count,
        "rule_set_digest": rule_set_digest,
        "holdout_policy_digest": holdout_policy_digest,
        "holdout_unlock_token": unlock_token,
        "source_artifact_sha256_before": source_hashes_before,
        "source_artifact_sha256_after": source_hashes_after,
        "source_artifacts_modified": False,
        "upstream_step43_manifest": {
            key: value
            for key, value in upstream["manifest"].items()
            if key != "payload"
        },
        "research_boundary": (
            "Step 44 preregisters candidate identities, expected directions, ranks, "
            "matching rules, multiplicity families, and holdout success criteria. It "
            "does not inspect any seven-node label or target value."
        ),
    }
    audit_path = atomic_write_json(
        audit_payload, logs_root / "property_rule_freeze_audit.json"
    )

    artifacts = [
        rules_path,
        rules_csv_path,
        policy_path,
        frozen_manifest_path,
        summary_path,
        audit_path,
    ]
    artifact_manifest_payload: Mapping[str, object] = {
        "manifest_version": "property-rule-freeze-artifacts-1.0.0",
        "freeze_version": PROPERTY_RULE_FREEZE_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": {str(path): sha256_file(path) for path in artifacts},
        "rules_frozen": True,
        "seven_node_holdout_labels_accessed": False,
        "formal_libraries_modified": False,
    }
    artifact_manifest_path = atomic_write_json(
        artifact_manifest_payload,
        logs_root / "property_rule_freeze_manifest.json",
    )

    return PropertyRuleFreezeResult(
        freeze_version=PROPERTY_RULE_FREEZE_VERSION,
        frozen_rules_parquet=rules_path,
        frozen_rules_csv=rules_csv_path,
        holdout_policy_json=policy_path,
        frozen_rule_manifest_json=frozen_manifest_path,
        freeze_summary_csv=summary_path,
        audit_json=audit_path,
        artifact_manifest_json=artifact_manifest_path,
        frozen_rule_count=len(frozen),
        primary_rule_count=primary_count,
        secondary_rule_count=secondary_count,
        rule_set_digest=rule_set_digest,
        holdout_unlock_token=unlock_token,
    )


__all__ = [
    "EXPECTED_STEP43_FINAL_SELECTED_COUNT",
    "EXPECTED_STEP43_STRICT_THREE_SCALE_COUNT",
    "FROZEN_HOLDOUT_POLICY_VERSION",
    "PROPERTY_RULE_FREEZE_VERSION",
    "FrozenHoldoutPolicy",
    "PropertyRuleFreezeResult",
    "build_frozen_rule_table",
    "freeze_property_rules",
]
