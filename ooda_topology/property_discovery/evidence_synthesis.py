"""Synthesize discovery, holdout, and counterfactual evidence without overclaiming.

Step 47 creates a research evidence register and proof-obligation roadmap.  It
classifies frozen rules by empirical evidence strength, but deliberately never
promotes an empirical result to a proven theorem.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Mapping

import numpy as np
import pandas as pd

from ooda_topology.property_discovery.pipeline_utils import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_text,
    load_json_object,
    sha256_file,
    validate_artifact_manifest,
)


EVIDENCE_SYNTHESIS_VERSION: Final[str] = "property-evidence-synthesis-1.0.0"
EVIDENCE_POLICY_VERSION: Final[str] = "property-evidence-policy-1.0.0"


@dataclass(frozen=True, slots=True)
class EvidenceSynthesisPolicy:
    """Frozen interpretation thresholds for the evidence register."""

    policy_version: str = EVIDENCE_POLICY_VERSION
    strong_counterfactual_rate: float = 0.65
    moderate_counterfactual_rate: float = 0.55
    minimum_intervention_count: int = 4
    theorem_candidate_types: tuple[str, ...] = ("scalar",)
    theorem_candidate_requirement: str = (
        "primary individually confirmed holdout rule plus same-cost counterfactual "
        "joint dynamic advantage at or above the strong threshold"
    )
    theorem_language_rule: str = (
        "The label theorem_candidate means only that a proof program is justified; "
        "it never means the statement has been proved."
    )

    def __post_init__(self) -> None:
        if self.policy_version != EVIDENCE_POLICY_VERSION:
            raise ValueError("Unexpected evidence-synthesis policy version.")
        for value in (self.strong_counterfactual_rate, self.moderate_counterfactual_rate):
            if not 0.0 <= value <= 1.0:
                raise ValueError("Counterfactual evidence thresholds must lie in [0, 1].")
        if self.strong_counterfactual_rate < self.moderate_counterfactual_rate:
            raise ValueError("Strong counterfactual threshold cannot be smaller.")
        if self.minimum_intervention_count <= 0:
            raise ValueError("minimum_intervention_count must be positive.")

    def to_payload(self) -> dict[str, object]:
        return {
            "policy_version": self.policy_version,
            "strong_counterfactual_rate": self.strong_counterfactual_rate,
            "moderate_counterfactual_rate": self.moderate_counterfactual_rate,
            "minimum_intervention_count": self.minimum_intervention_count,
            "theorem_candidate_types": list(self.theorem_candidate_types),
            "theorem_candidate_requirement": self.theorem_candidate_requirement,
            "theorem_language_rule": self.theorem_language_rule,
        }


@dataclass(frozen=True, slots=True)
class EvidenceSynthesisResult:
    """Step 47 evidence-register outputs."""

    version: str
    evidence_register_parquet: Path
    theorem_candidates_parquet: Path
    evidence_register_csv: Path
    theorem_candidates_csv: Path
    summary_csv: Path
    report_markdown: Path
    policy_json: Path
    audit_json: Path
    manifest_json: Path
    frozen_rule_count: int
    theorem_candidate_count: int
    holdout_replicated_count: int
    counterfactual_supported_count: int

    def __post_init__(self) -> None:
        if self.version != EVIDENCE_SYNTHESIS_VERSION:
            raise ValueError("Unexpected evidence-synthesis version.")
        counts = (
            self.frozen_rule_count,
            self.theorem_candidate_count,
            self.holdout_replicated_count,
            self.counterfactual_supported_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("Evidence-synthesis counts cannot be negative.")
        if self.theorem_candidate_count > self.frozen_rule_count:
            raise ValueError("Theorem candidate count cannot exceed frozen rules.")


def proof_obligation_for_family(family: object, candidate_type: object) -> dict[str, str]:
    """Map a feature family to a transparent mathematical proof program."""

    family_text = str(family).lower()
    candidate_text = str(candidate_type).lower()
    if candidate_text == "motif":
        return {
            "proof_domain": "local-to-global directed graph structure",
            "proof_obligation": (
                "Derive sufficient global reachability or grounded-Laplacian conditions "
                "from the OODA-colored induced motif count or density; identify required "
                "boundary assumptions and construct counterexamples when they fail."
            ),
        }
    if "laplacian" in family_text or "matrix" in family_text or "spectral" in family_text:
        return {
            "proof_domain": "matrix analysis and Lyapunov inequalities",
            "proof_obligation": (
                "Establish an inequality linking the feature to singular-value decay, "
                "the Lyapunov solution eigenvalues, or a certified bound on strict "
                "settling time; state equality and nonnormality conditions."
            ),
        }
    if "path" in family_text or "dominator" in family_text or "root" in family_text:
        return {
            "proof_domain": "directed reachability, cuts, and arborescences",
            "proof_obligation": (
                "Relate the feature to root-to-follower path lengths, edge cuts, or "
                "arborescence multiplicity; determine whether it bounds robustness or "
                "constrains the grounded Laplacian structure."
            ),
        }
    if "degree" in family_text or "edge" in family_text or "ooda" in family_text:
        return {
            "proof_domain": "OODA-constrained directed degree and edge-flow combinatorics",
            "proof_obligation": (
                "Derive extremal bounds under fixed node allocation and edge budget, then "
                "connect the extremal structure to robustness and consensus matrices."
            ),
        }
    return {
        "proof_domain": "directed graph and consensus-system analysis",
        "proof_obligation": (
            "Formulate a scale-normalized statement, identify exact assumptions, prove a "
            "bound or construct a counterexample, and separate correlation from necessity."
        ),
    }


def classify_evidence(
    merged: pd.DataFrame,
    policy: EvidenceSynthesisPolicy,
) -> pd.DataFrame:
    """Classify rules by discovery, holdout, and local intervention evidence."""

    frame = merged.copy()
    bool_columns = (
        "direction_replicated",
        "individually_confirmed",
        "counterfactual_evidence_available",
    )
    for column in bool_columns:
        if column not in frame:
            frame[column] = False
        frame[column] = frame[column].astype("boolean").fillna(False).astype(bool)
    if "intervention_count" not in frame:
        frame["intervention_count"] = 0
    intervention_count = pd.to_numeric(frame["intervention_count"], errors="raise")
    intervention_count = intervention_count.fillna(0.0)
    if bool((intervention_count < 0.0).any()):
        raise ValueError("intervention_count cannot be negative.")
    if bool(((intervention_count % 1.0) != 0.0).any()):
        raise ValueError("intervention_count must contain whole numbers.")
    frame["intervention_count"] = intervention_count.astype("int64")

    if "joint_dynamic_advantage_rate" not in frame:
        frame["joint_dynamic_advantage_rate"] = np.nan
    joint_rate = pd.to_numeric(
        frame["joint_dynamic_advantage_rate"], errors="raise"
    )
    finite_rate = joint_rate.dropna()
    if bool(((finite_rate < 0.0) | (finite_rate > 1.0)).any()):
        raise ValueError("joint_dynamic_advantage_rate must lie in [0, 1].")
    frame["joint_dynamic_advantage_rate"] = joint_rate

    levels: list[str] = []
    for row in frame.itertuples(index=False):
        primary = str(row.frozen_rule_tier) == "primary_confirmatory"
        replicated = bool(row.direction_replicated)
        confirmed = bool(row.individually_confirmed)
        intervention_count = int(row.intervention_count)
        rate_value = getattr(row, "joint_dynamic_advantage_rate", np.nan)
        rate = float(rate_value) if pd.notna(rate_value) else float("nan")
        counterfactual = bool(getattr(row, "counterfactual_evidence_available", False))
        strong = (
            counterfactual
            and intervention_count >= policy.minimum_intervention_count
            and np.isfinite(rate)
            and rate >= policy.strong_counterfactual_rate
        )
        moderate = (
            counterfactual
            and intervention_count >= policy.minimum_intervention_count
            and np.isfinite(rate)
            and rate >= policy.moderate_counterfactual_rate
        )
        if (
            primary
            and confirmed
            and strong
            and str(row.candidate_type) in policy.theorem_candidate_types
        ):
            level = "theorem_candidate_not_proved"
        elif primary and confirmed and strong:
            level = "structural_empirical_rule_strong"
        elif primary and confirmed and moderate:
            level = "structural_empirical_rule_moderate"
        elif primary and confirmed:
            level = "holdout_confirmed_association"
        elif primary and replicated:
            level = "holdout_direction_replicated"
        elif primary:
            level = "primary_rule_not_replicated"
        elif replicated:
            level = "secondary_exploratory_replication"
        else:
            level = "discovery_only_candidate"
        levels.append(level)
    frame["evidence_level"] = levels
    frame["holdout_replicated"] = frame["direction_replicated"]
    frame["counterfactual_supported"] = frame["evidence_level"].isin(
        {
            "theorem_candidate_not_proved",
            "structural_empirical_rule_strong",
            "structural_empirical_rule_moderate",
        }
    )
    obligations = [
        proof_obligation_for_family(family, candidate_type)
        for family, candidate_type in zip(
            frame.get("family", pd.Series([""] * len(frame))),
            frame["candidate_type"],
        )
    ]
    frame["proof_domain"] = [item["proof_domain"] for item in obligations]
    frame["proof_obligation"] = [item["proof_obligation"] for item in obligations]
    frame["proof_status"] = "not_proved"
    return frame


def _load_and_validate_sources(project_root: Path) -> dict[str, object]:
    logs = project_root / "results/logs"
    sources = {
        "step44": (
            logs / "property_rule_freeze_audit.json",
            logs / "property_rule_freeze_manifest.json",
            6,
            "property_rule_freeze_complete",
        ),
        "step45": (
            logs / "seven_node_holdout_audit.json",
            logs / "seven_node_holdout_manifest.json",
            12,
            "seven_node_holdout_complete",
        ),
        "step46": (
            logs / "counterfactual_intervention_audit.json",
            logs / "counterfactual_intervention_manifest.json",
            6,
            "counterfactual_intervention_complete",
        ),
    }
    result: dict[str, object] = {}
    for name, (audit_path, manifest_path, count, completion_key) in sources.items():
        if not audit_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Missing {name} audit or manifest.")
        audit = load_json_object(audit_path)
        if audit.get("completion_status") != "complete" or audit.get(completion_key) is not True:
            raise RuntimeError(f"{name} is not complete.")
        manifest = validate_artifact_manifest(
            manifest_path,
            project_root=project_root,
            required_artifact_count=count,
        )
        result[name] = {
            "audit": audit,
            "audit_path": audit_path,
            "audit_sha256": sha256_file(audit_path),
            "manifest": manifest,
            "manifest_path": manifest_path,
            "manifest_sha256": sha256_file(manifest_path),
        }
    return result


def _markdown_report(register: pd.DataFrame, summary: Mapping[str, int]) -> str:
    level_counts = register["evidence_level"].value_counts().sort_index()
    lines = [
        "# 4—7节点可迁移性质证据综合报告",
        "",
        "## 研究边界",
        "",
        "本报告综合4—6节点发现集、七节点一次性盲测和同成本局部边交换证据。",
        "任何标记为 `theorem_candidate_not_proved` 的性质都**尚未得到数学证明**；",
        "该标记只表示值得进入严格证明或反例构造阶段。",
        "",
        "## 汇总",
        "",
        f"- 冻结规则：{summary['frozen_rule_count']} 项",
        f"- 七节点方向复现：{summary['holdout_replicated_count']} 项",
        f"- 具有反事实支持：{summary['counterfactual_supported_count']} 项",
        f"- 数学定理候选（未证明）：{summary['theorem_candidate_count']} 项",
        "",
        "## 证据等级分布",
        "",
        "| 证据等级 | 数量 |",
        "|---|---:|",
    ]
    lines.extend(f"| `{level}` | {int(count)} |" for level, count in level_counts.items())
    lines.extend(
        [
            "",
            "## 后续证明工作",
            "",
            "1. 对矩阵性质建立奇异值衰减、Lyapunov解或严格收敛时间上界；",
            "2. 对根路径、割集和支配节点性质建立有向图充分条件或必要条件；",
            "3. 对motif性质证明局部结构能够推出的全局条件，并主动搜索反例；",
            "4. 对所有经验规律保留适用节点规模、OODA配置、边预算与反例边界；",
            "5. 只有完整证明通过形式化核查后，才能将“定理候选”改写为定理。",
            "",
        ]
    )
    return "\n".join(lines)


def synthesize_property_evidence(
    project_root: str | Path,
    *,
    artifact_root: str | Path | None = None,
    policy: EvidenceSynthesisPolicy | None = None,
) -> EvidenceSynthesisResult:
    """Build a versioned evidence register and proof-obligation roadmap."""

    project_path = Path(project_root).resolve()
    output_root = project_path if artifact_root is None else Path(artifact_root).resolve()
    selected_policy = EvidenceSynthesisPolicy() if policy is None else policy
    sources = _load_and_validate_sources(project_path)

    frozen_path = (
        project_path
        / "data/property_discovery/frozen_rules_v1/frozen_property_rules.parquet"
    )
    holdout_path = (
        project_path
        / "data/property_discovery/seven_node_holdout_v1"
        / "holdout_rule_statistics.parquet"
    )
    counterfactual_path = (
        project_path
        / "data/property_discovery/counterfactual_interventions_v1"
        / "counterfactual_rule_summary.parquet"
    )
    for path in (frozen_path, holdout_path, counterfactual_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    frozen = pd.read_parquet(frozen_path)
    holdout = pd.read_parquet(holdout_path)
    counterfactual = pd.read_parquet(counterfactual_path)
    holdout_columns = [
        "candidate_id",
        "holdout_rank_biserial",
        "aligned_rank_biserial",
        "holdout_p_value",
        "holdout_q_value",
        "holdout_statistically_tested",
        "direction_replicated",
        "individually_confirmed",
    ]
    merged = frozen.merge(
        holdout[holdout_columns], on="candidate_id", how="left", validate="one_to_one"
    ).merge(
        counterfactual,
        on="candidate_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_counterfactual"),
    )
    if len(merged) != len(frozen):
        raise RuntimeError("Evidence register does not conserve frozen rules.")
    register = classify_evidence(merged, selected_policy)
    theorem_candidates = register.loc[
        register["evidence_level"].astype(str).eq("theorem_candidate_not_proved")
    ].copy()
    summary = {
        "frozen_rule_count": len(register),
        "holdout_replicated_count": int(register["holdout_replicated"].sum()),
        "counterfactual_supported_count": int(register["counterfactual_supported"].sum()),
        "theorem_candidate_count": len(theorem_candidates),
    }

    data_root = output_root / "data/property_discovery/evidence_synthesis_v1"
    tables_root = output_root / "results/tables"
    logs_root = output_root / "results/logs"
    docs_root = output_root / "docs"
    register_path = atomic_write_parquet(
        register.sort_values("frozen_rank", kind="mergesort"),
        data_root / "property_evidence_register.parquet",
    )
    theorem_path = atomic_write_parquet(
        theorem_candidates.sort_values("frozen_rank", kind="mergesort"),
        data_root / "theorem_candidate_register.parquet",
    )
    register_csv = atomic_write_csv(
        register.sort_values("frozen_rank", kind="mergesort"),
        tables_root / "property_evidence_register.csv",
    )
    theorem_csv = atomic_write_csv(
        theorem_candidates.sort_values("frozen_rank", kind="mergesort"),
        tables_root / "theorem_candidate_register.csv",
    )
    summary_csv = atomic_write_csv(
        pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()]),
        tables_root / "property_evidence_synthesis_summary.csv",
    )
    policy_path = atomic_write_json(
        selected_policy.to_payload(), data_root / "evidence_synthesis_policy.json"
    )
    report_path = atomic_write_text(
        _markdown_report(register, summary),
        docs_root / "PROPERTY_EVIDENCE_SYNTHESIS.md",
    )

    source_hashes_before = {
        name: {
            "audit_sha256": payload["audit_sha256"],
            "manifest_sha256": payload["manifest_sha256"],
        }
        for name, payload in sources.items()
    }
    source_hashes_after = {
        name: {
            "audit_sha256": sha256_file(payload["audit_path"]),
            "manifest_sha256": sha256_file(payload["manifest_path"]),
        }
        for name, payload in sources.items()
    }
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("A sealed source stage changed during evidence synthesis.")
    audit_payload: dict[str, object] = {
        "evidence_synthesis_version": EVIDENCE_SYNTHESIS_VERSION,
        "completion_status": "complete",
        **summary,
        "step44_validated": True,
        "step45_validated": True,
        "step46_validated": True,
        "formal_libraries_modified": False,
        "frozen_rules_modified": False,
        "holdout_results_modified": False,
        "counterfactual_results_modified": False,
        "theorem_claimed": False,
        "all_proof_status_not_proved": bool(register["proof_status"].eq("not_proved").all()),
        "source_hashes_before": source_hashes_before,
        "source_hashes_after": source_hashes_after,
        "outputs": {
            "evidence_register_parquet": str(register_path),
            "theorem_candidates_parquet": str(theorem_path),
            "evidence_register_csv": str(register_csv),
            "theorem_candidates_csv": str(theorem_csv),
            "summary_csv": str(summary_csv),
            "report_markdown": str(report_path),
            "policy_json": str(policy_path),
        },
        "property_evidence_synthesis_complete": True,
    }
    audit_path = atomic_write_json(
        audit_payload, logs_root / "property_evidence_synthesis_audit.json"
    )
    artifacts = [
        register_path,
        theorem_path,
        register_csv,
        theorem_csv,
        summary_csv,
        report_path,
        policy_path,
        audit_path,
    ]
    manifest_path = atomic_write_json(
        {
            "manifest_version": "property-evidence-synthesis-manifest-1.0.0",
            "evidence_synthesis_version": EVIDENCE_SYNTHESIS_VERSION,
            "artifact_count": len(artifacts),
            "artifacts": {str(path): sha256_file(path) for path in artifacts},
            "theorem_claimed": False,
            "formal_libraries_modified": False,
        },
        logs_root / "property_evidence_synthesis_manifest.json",
    )
    return EvidenceSynthesisResult(
        version=EVIDENCE_SYNTHESIS_VERSION,
        evidence_register_parquet=register_path,
        theorem_candidates_parquet=theorem_path,
        evidence_register_csv=register_csv,
        theorem_candidates_csv=theorem_csv,
        summary_csv=summary_csv,
        report_markdown=report_path,
        policy_json=policy_path,
        audit_json=audit_path,
        manifest_json=manifest_path,
        frozen_rule_count=summary["frozen_rule_count"],
        theorem_candidate_count=summary["theorem_candidate_count"],
        holdout_replicated_count=summary["holdout_replicated_count"],
        counterfactual_supported_count=summary["counterfactual_supported_count"],
    )


__all__ = [
    "EVIDENCE_POLICY_VERSION",
    "EVIDENCE_SYNTHESIS_VERSION",
    "EvidenceSynthesisPolicy",
    "EvidenceSynthesisResult",
    "classify_evidence",
    "proof_obligation_for_family",
    "synthesize_property_evidence",
]
