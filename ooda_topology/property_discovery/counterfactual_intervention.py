"""Same-cost counterfactual edge-swap validation for replicated graph rules.

Step 46 is an exploratory structural-intervention stage.  It never changes the
frozen rule registry or the seven-node holdout result.  For a deterministic
subset of replicated primary rules, it constructs legal one-edge remove/one-edge
add counterfactuals at the same OODA configuration and edge count, then evaluates
exact robustness, Lyapunov energy, and certified settling time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Final, Iterable, Mapping

import numpy as np
import pandas as pd

from ooda_topology.core import (
    OODAConfiguration,
    build_configuration_id,
    build_topology_matrices,
    generate_allowed_edges,
    iter_ooda_configurations,
)
from ooda_topology.metrics import (
    evaluate_single_edge_robustness,
    evaluate_worst_case_error_energy,
    strict_worst_case_settling_time,
)
from ooda_topology.property_discovery.graph_features import (
    compute_scalar_topology_features,
    enumerate_colored_motif_counts,
)
from ooda_topology.property_discovery.pipeline_utils import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    load_json_object,
    sha256_file,
    sha256_payload,
    validate_artifact_manifest,
)
from ooda_topology.property_discovery.seven_node_holdout import (
    edges_from_canonical_mask,
)


COUNTERFACTUAL_INTERVENTION_VERSION: Final[str] = (
    "counterfactual-intervention-1.0.0"
)
COUNTERFACTUAL_POLICY_VERSION: Final[str] = "counterfactual-policy-1.0.0"
DEFAULT_MAXIMUM_RULE_COUNT: Final[int] = 12
DEFAULT_BASELINES_PER_RULE: Final[int] = 6
SETTLING_THRESHOLD: Final[float] = 0.02
SETTLING_TIME_TOLERANCE: Final[float] = 1e-7
SETTLING_SUBDIVISION_BUDGETS: Final[tuple[int, ...]] = (
    200_000,
    1_000_000,
    5_000_000,
)


@dataclass(frozen=True, slots=True)
class CounterfactualPolicy:
    """Deterministic post-holdout intervention policy."""

    policy_version: str = COUNTERFACTUAL_POLICY_VERSION
    maximum_rule_count: int = DEFAULT_MAXIMUM_RULE_COUNT
    baselines_per_rule: int = DEFAULT_BASELINES_PER_RULE
    intervention: str = "remove one existing edge and add one absent allowed edge"
    fixed_constraints: str = "node count, OODA configuration, edge count, root reachability"
    rule_selection: str = (
        "primary individually confirmed rules first; otherwise direction-replicated "
        "primary rules; deterministic holdout-q/effect/frozen-rank ordering"
    )
    baseline_selection: str = (
        "ordinary controls matched to global-Pareto holdout cases; deterministic "
        "cyclic topology-id allocation by frozen rank"
    )
    aligned_choice: str = (
        "largest discovery-direction-aligned rule-value shift, then smallest canonical mask"
    )
    anti_aligned_choice: str = (
        "smallest discovery-direction-aligned rule-value shift, then smallest canonical mask"
    )
    settling_threshold: float = SETTLING_THRESHOLD
    settling_time_tolerance: float = SETTLING_TIME_TOLERANCE

    def __post_init__(self) -> None:
        if self.policy_version != COUNTERFACTUAL_POLICY_VERSION:
            raise ValueError("Unexpected counterfactual policy version.")
        if self.maximum_rule_count <= 0 or self.baselines_per_rule <= 0:
            raise ValueError("Counterfactual rule and baseline limits must be positive.")
        if not 0.0 < self.settling_threshold < 1.0:
            raise ValueError("Counterfactual settling threshold must lie in (0, 1).")
        if self.settling_time_tolerance <= 0.0:
            raise ValueError("Counterfactual settling tolerance must be positive.")

    def to_payload(self) -> dict[str, object]:
        return {
            field: getattr(self, field)
            for field in self.__dataclass_fields__
        } | {
            "research_boundary": (
                "This stage provides local same-cost counterfactual evidence.  It does "
                "not by itself prove causality, global optimality, or a mathematical theorem."
            )
        }


@dataclass(frozen=True, slots=True)
class CounterfactualInterventionResult:
    """Formal Step 46 result paths and counts."""

    version: str
    interventions_parquet: Path
    rule_summary_parquet: Path
    selected_rules_csv: Path
    summary_csv: Path
    policy_json: Path
    audit_json: Path
    manifest_json: Path
    selected_rule_count: int
    baseline_count: int
    intervention_record_count: int
    rule_with_evidence_count: int

    def __post_init__(self) -> None:
        if self.version != COUNTERFACTUAL_INTERVENTION_VERSION:
            raise ValueError("Unexpected counterfactual version.")
        counts = (
            self.selected_rule_count,
            self.baseline_count,
            self.intervention_record_count,
            self.rule_with_evidence_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("Counterfactual counts cannot be negative.")
        if self.rule_with_evidence_count > self.selected_rule_count:
            raise ValueError("Evidence count cannot exceed selected rules.")


def _configuration_map() -> dict[str, OODAConfiguration]:
    return {
        build_configuration_id(configuration): configuration
        for configuration in iter_ooda_configurations(7)
    }


def _load_step45(project_root: Path) -> dict[str, object]:
    logs = project_root / "results/logs"
    audit_path = logs / "seven_node_holdout_audit.json"
    manifest_path = logs / "seven_node_holdout_manifest.json"
    if not audit_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Step 45 holdout audit/manifest is missing.")
    audit = load_json_object(audit_path)
    required = (
        audit.get("completion_status") == "complete",
        audit.get("holdout_execution_count") == 1,
        audit.get("rules_frozen_before_access") is True,
        audit.get("seven_node_holdout_labels_accessed") is True,
        audit.get("formal_libraries_modified") is False,
        audit.get("source_artifacts_modified") is False,
        audit.get("seven_node_holdout_complete") is True,
    )
    if not all(required):
        raise RuntimeError("Step 45 is not a sealed one-time holdout result.")
    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=project_root,
        required_artifact_count=12,
    )
    paths = audit["outputs"]
    statistics_path = Path(str(paths["rule_statistics_parquet"]))
    controls_path = Path(str(paths["holdout_controls_parquet"]))
    pairs_path = Path(str(paths["holdout_pairs_parquet"]))
    for path in (statistics_path, controls_path, pairs_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    return {
        "audit": audit,
        "audit_path": audit_path,
        "audit_sha256": sha256_file(audit_path),
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "statistics_path": statistics_path,
        "controls_path": controls_path,
        "pairs_path": pairs_path,
    }


def select_counterfactual_rules(
    statistics: pd.DataFrame,
    *,
    maximum_rule_count: int = DEFAULT_MAXIMUM_RULE_COUNT,
) -> pd.DataFrame:
    """Select a deterministic exploratory rule subset after holdout completion."""

    required = {
        "candidate_id",
        "candidate_type",
        "feature_name",
        "effect_direction",
        "frozen_rule_tier",
        "frozen_rank",
        "holdout_q_value",
        "aligned_rank_biserial",
        "direction_replicated",
        "individually_confirmed",
    }
    missing = sorted(required - set(statistics.columns))
    if missing:
        raise ValueError("Holdout statistics missing columns: " + ", ".join(missing))
    primary = statistics.loc[
        statistics["frozen_rule_tier"].astype(str).eq("primary_confirmatory")
    ].copy()
    individually = primary.loc[primary["individually_confirmed"].astype(bool)].copy()
    replicated = primary.loc[primary["direction_replicated"].astype(bool)].copy()
    source = individually if not individually.empty else replicated
    if source.empty:
        source = primary.copy()
    source["_effect_order"] = -pd.to_numeric(
        source["aligned_rank_biserial"], errors="coerce"
    ).fillna(-np.inf)
    source = source.sort_values(
        ["holdout_q_value", "_effect_order", "frozen_rank", "candidate_id"],
        kind="mergesort",
    ).head(maximum_rule_count)
    return source.drop(columns=["_effect_order"]).reset_index(drop=True)


def _rule_value(
    configuration: OODAConfiguration,
    edges: tuple[tuple[str, str], ...],
    rule: Mapping[str, object],
) -> float:
    candidate_type = str(rule["candidate_type"])
    feature_name = str(rule["feature_name"])
    if candidate_type == "scalar":
        return float(compute_scalar_topology_features(configuration, edges)[feature_name])
    if candidate_type == "motif":
        motif_rows, _ = enumerate_colored_motif_counts(configuration, edges)
        values = {
            str(item["motif_id"]): float(item["motif_opportunity_density"])
            for item in motif_rows
        }
        return float(values.get(feature_name, 0.0))
    raise ValueError(f"Unsupported candidate_type: {candidate_type}")


def enumerate_legal_same_cost_swaps(
    configuration: OODAConfiguration,
    edges: Iterable[tuple[str, str]],
) -> tuple[tuple[int, tuple[tuple[str, str], ...], tuple[str, str], tuple[str, str]], ...]:
    """Return all distinct legal root-reachable one-edge swaps."""

    current = tuple(sorted(set(edges)))
    allowed = tuple(generate_allowed_edges(configuration))
    allowed_position = {edge: index for index, edge in enumerate(allowed)}
    current_set = set(current)
    absent = tuple(edge for edge in allowed if edge not in current_set)
    seen: set[int] = set()
    rows: list[
        tuple[int, tuple[tuple[str, str], ...], tuple[str, str], tuple[str, str]]
    ] = []
    for removed in current:
        reduced = current_set - {removed}
        for added in absent:
            candidate = tuple(sorted(reduced | {added}))
            mask = sum(1 << allowed_position[edge] for edge in candidate)
            if mask in seen:
                continue
            try:
                build_topology_matrices(configuration, candidate)
            except ValueError:
                continue
            seen.add(mask)
            rows.append((mask, candidate, removed, added))
    return tuple(sorted(rows, key=lambda item: item[0]))


def choose_aligned_counterfactuals(
    configuration: OODAConfiguration,
    edges: tuple[tuple[str, str], ...],
    rule: Mapping[str, object],
) -> dict[str, object] | None:
    """Choose strongest aligned and anti-aligned legal same-cost swaps."""

    baseline_value = _rule_value(configuration, edges, rule)
    direction = int(rule["effect_direction"])
    candidates: list[dict[str, object]] = []
    for mask, candidate, removed, added in enumerate_legal_same_cost_swaps(
        configuration, edges
    ):
        value = _rule_value(configuration, candidate, rule)
        aligned_shift = direction * (value - baseline_value)
        candidates.append(
            {
                "canonical_mask": mask,
                "edges": candidate,
                "removed_edge": removed,
                "added_edge": added,
                "rule_value": value,
                "aligned_shift": aligned_shift,
            }
        )
    if not candidates:
        return None
    aligned = min(
        candidates,
        key=lambda item: (-float(item["aligned_shift"]), int(item["canonical_mask"])),
    )
    anti = min(
        candidates,
        key=lambda item: (float(item["aligned_shift"]), int(item["canonical_mask"])),
    )
    return {
        "baseline_rule_value": baseline_value,
        "aligned": aligned,
        "anti_aligned": anti,
        "candidate_swap_count": len(candidates),
    }


def _strict_settling_time(
    configuration: OODAConfiguration,
    edges: tuple[tuple[str, str], ...],
) -> tuple[float, int]:
    matrix = build_topology_matrices(configuration, edges).grounded_laplacian
    last_error: RuntimeError | None = None
    for budget in SETTLING_SUBDIVISION_BUDGETS:
        try:
            result = strict_worst_case_settling_time(
                matrix,
                SETTLING_THRESHOLD,
                time_tolerance=SETTLING_TIME_TOLERANCE,
                maximum_subdivisions=budget,
            )
            return float(result.settling_time_upper_bound), budget
        except RuntimeError as error:
            if "maximum_subdivisions" not in str(error):
                raise
            last_error = error
    raise RuntimeError(
        "Counterfactual strict settling-time recovery exhausted."
    ) from last_error


def evaluate_exact_metrics(
    configuration: OODAConfiguration,
    edges: tuple[tuple[str, str], ...],
) -> dict[str, object]:
    """Evaluate formal same-cost counterfactual objectives."""

    robustness = evaluate_single_edge_robustness(configuration, edges)
    energy = evaluate_worst_case_error_energy(configuration, edges)
    settling, budget = _strict_settling_time(configuration, edges)
    return {
        "edge_count": len(edges),
        "single_edge_survive_count": robustness.single_edge_survive_count,
        "single_edge_survival_rate": robustness.single_edge_survival_rate,
        "settling_time_math_eps_0_02": settling,
        "worst_case_error_energy": energy.worst_case_error_energy,
        "settling_subdivision_budget": budget,
    }


def _sign_rate(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    if finite.empty:
        return float("nan")
    return float((finite > 0.0).mean())


def summarize_counterfactual_rules(interventions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate local intervention evidence without claiming causality."""

    rows: list[dict[str, object]] = []
    for candidate_id, group in interventions.groupby("candidate_id", sort=True):
        valid = group.loc[group["intervention_available"].astype(bool)].copy()
        if valid.empty:
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "intervention_count": 0,
                    "median_aligned_feature_shift": np.nan,
                    "robustness_advantage_positive_rate": np.nan,
                    "settling_advantage_positive_rate": np.nan,
                    "energy_advantage_positive_rate": np.nan,
                    "joint_dynamic_advantage_rate": np.nan,
                    "counterfactual_evidence_available": False,
                }
            )
            continue
        rows.append(
            {
                "candidate_id": candidate_id,
                "candidate_type": str(valid.iloc[0]["candidate_type"]),
                "feature_name": str(valid.iloc[0]["feature_name"]),
                "effect_direction": int(valid.iloc[0]["effect_direction"]),
                "frozen_rank": int(valid.iloc[0]["frozen_rank"]),
                "intervention_count": len(valid),
                "median_aligned_feature_shift": float(
                    np.nanmedian(valid["aligned_feature_shift"].astype(float))
                ),
                "robustness_advantage_positive_rate": _sign_rate(
                    valid["robustness_advantage_aligned_vs_anti"]
                ),
                "settling_advantage_positive_rate": _sign_rate(
                    valid["settling_advantage_aligned_vs_anti"]
                ),
                "energy_advantage_positive_rate": _sign_rate(
                    valid["energy_advantage_aligned_vs_anti"]
                ),
                "joint_dynamic_advantage_rate": float(
                    (
                        (valid["settling_advantage_aligned_vs_anti"] > 0.0)
                        & (valid["energy_advantage_aligned_vs_anti"] > 0.0)
                    ).mean()
                ),
                "counterfactual_evidence_available": True,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["frozen_rank", "candidate_id"], kind="mergesort"
    ).reset_index(drop=True)


def run_counterfactual_interventions(
    project_root: str | Path,
    *,
    artifact_root: str | Path | None = None,
    policy: CounterfactualPolicy | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> CounterfactualInterventionResult:
    """Run deterministic same-cost counterfactual edge-swap analysis."""

    project_path = Path(project_root).resolve()
    output_root = project_path if artifact_root is None else Path(artifact_root).resolve()
    selected_policy = CounterfactualPolicy() if policy is None else policy
    step45 = _load_step45(project_path)
    statistics = pd.read_parquet(step45["statistics_path"])
    controls = pd.read_parquet(step45["controls_path"])
    pairs = pd.read_parquet(step45["pairs_path"])
    selected = select_counterfactual_rules(
        statistics,
        maximum_rule_count=selected_policy.maximum_rule_count,
    )
    if selected.empty:
        raise RuntimeError("No replicated primary rule is available for intervention.")

    global_case_ids = set(
        pairs.loc[
            pairs["case_category"].astype(str).eq("global_pareto"),
            "case_topology_id",
        ].astype(str)
    )
    eligible_control_ids = set(
        pairs.loc[
            pairs["case_topology_id"].astype(str).isin(global_case_ids),
            "control_topology_id",
        ].astype(str)
    )
    baselines = controls.loc[
        controls["topology_id"].astype(str).isin(eligible_control_ids)
    ].sort_values("topology_id", kind="mergesort").drop_duplicates("topology_id")
    if baselines.empty:
        raise RuntimeError("No ordinary global-Pareto-matched control is available.")

    configurations = _configuration_map()
    metric_cache: dict[tuple[str, int], dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    total = len(selected) * min(selected_policy.baselines_per_rule, len(baselines))
    completed = 0
    for rule in selected.to_dict(orient="records"):
        count = min(selected_policy.baselines_per_rule, len(baselines))
        start = (int(rule["frozen_rank"]) - 1) % len(baselines)
        chosen_indices = [(start + offset) % len(baselines) for offset in range(count)]
        for baseline in baselines.iloc[chosen_indices].to_dict(orient="records"):
            configuration = configurations[str(baseline["configuration_id"])]
            baseline_edges = edges_from_canonical_mask(
                configuration, int(baseline["canonical_mask"])
            )
            choice = choose_aligned_counterfactuals(configuration, baseline_edges, rule)
            record: dict[str, object] = {
                "intervention_id": "CF7_" + sha256_payload(
                    {
                        "candidate_id": rule["candidate_id"],
                        "baseline_topology_id": baseline["topology_id"],
                        "policy_version": selected_policy.policy_version,
                    }
                ),
                "candidate_id": str(rule["candidate_id"]),
                "candidate_type": str(rule["candidate_type"]),
                "feature_name": str(rule["feature_name"]),
                "effect_direction": int(rule["effect_direction"]),
                "frozen_rank": int(rule["frozen_rank"]),
                "baseline_topology_id": str(baseline["topology_id"]),
                "configuration_id": str(baseline["configuration_id"]),
                "edge_count": int(baseline["edge_count"]),
                "intervention_available": choice is not None,
            }
            if choice is not None:
                aligned = choice["aligned"]
                anti = choice["anti_aligned"]
                edge_sets = {
                    "baseline": (int(baseline["canonical_mask"]), baseline_edges),
                    "aligned": (int(aligned["canonical_mask"]), aligned["edges"]),
                    "anti": (int(anti["canonical_mask"]), anti["edges"]),
                }
                metrics: dict[str, dict[str, object]] = {}
                for label, (mask, edges) in edge_sets.items():
                    key = (str(baseline["configuration_id"]), mask)
                    if key not in metric_cache:
                        metric_cache[key] = evaluate_exact_metrics(configuration, edges)
                    metrics[label] = metric_cache[key]
                record.update(
                    {
                        "candidate_swap_count": int(choice["candidate_swap_count"]),
                        "baseline_rule_value": float(choice["baseline_rule_value"]),
                        "aligned_rule_value": float(aligned["rule_value"]),
                        "anti_rule_value": float(anti["rule_value"]),
                        "aligned_feature_shift": float(aligned["aligned_shift"]),
                        "anti_aligned_feature_shift": float(anti["aligned_shift"]),
                        "aligned_canonical_mask": int(aligned["canonical_mask"]),
                        "anti_canonical_mask": int(anti["canonical_mask"]),
                        "aligned_removed_edge": "->".join(aligned["removed_edge"]),
                        "aligned_added_edge": "->".join(aligned["added_edge"]),
                        "anti_removed_edge": "->".join(anti["removed_edge"]),
                        "anti_added_edge": "->".join(anti["added_edge"]),
                        "baseline_single_edge_survival_rate": metrics[
                            "baseline"
                        ]["single_edge_survival_rate"],
                        "aligned_single_edge_survival_rate": metrics["aligned"][
                            "single_edge_survival_rate"
                        ],
                        "anti_single_edge_survival_rate": metrics["anti"][
                            "single_edge_survival_rate"
                        ],
                        "baseline_settling_time": metrics["baseline"][
                            "settling_time_math_eps_0_02"
                        ],
                        "aligned_settling_time": metrics["aligned"][
                            "settling_time_math_eps_0_02"
                        ],
                        "anti_settling_time": metrics["anti"][
                            "settling_time_math_eps_0_02"
                        ],
                        "baseline_worst_case_error_energy": metrics["baseline"][
                            "worst_case_error_energy"
                        ],
                        "aligned_worst_case_error_energy": metrics["aligned"][
                            "worst_case_error_energy"
                        ],
                        "anti_worst_case_error_energy": metrics["anti"][
                            "worst_case_error_energy"
                        ],
                        "robustness_advantage_aligned_vs_anti": (
                            float(
                                metrics["aligned"]["single_edge_survival_rate"]
                            )
                            - float(metrics["anti"]["single_edge_survival_rate"])
                        ),
                        "settling_advantage_aligned_vs_anti": (
                            float(
                                metrics["anti"][
                                    "settling_time_math_eps_0_02"
                                ]
                            )
                            - float(
                                metrics["aligned"][
                                    "settling_time_math_eps_0_02"
                                ]
                            )
                        ),
                        "energy_advantage_aligned_vs_anti": (
                            float(metrics["anti"]["worst_case_error_energy"])
                            - float(
                                metrics["aligned"]["worst_case_error_energy"]
                            )
                        ),
                    }
                )
            rows.append(record)
            completed += 1
            if progress_callback is not None:
                progress_callback(
                    f"[counterfactual] interventions={completed}/{total} "
                    f"rule={rule['candidate_id']} baseline={baseline['topology_id']}"
                )

    interventions = pd.DataFrame(rows)
    analyzed_baseline_count = int(
        interventions["baseline_topology_id"].astype(str).nunique()
    )
    rule_summary = summarize_counterfactual_rules(interventions)
    data_root = output_root / "data/property_discovery/counterfactual_interventions_v1"
    tables_root = output_root / "results/tables"
    logs_root = output_root / "results/logs"
    interventions_path = atomic_write_parquet(
        interventions.sort_values(["frozen_rank", "baseline_topology_id"], kind="mergesort"),
        data_root / "counterfactual_interventions.parquet",
    )
    rule_summary_path = atomic_write_parquet(
        rule_summary, data_root / "counterfactual_rule_summary.parquet"
    )
    selected_path = atomic_write_csv(
        selected.sort_values("frozen_rank", kind="mergesort"),
        tables_root / "counterfactual_selected_rules.csv",
    )
    summary_frame = pd.DataFrame(
        [
            {"metric": "selected_rule_count", "value": len(selected)},
            {"metric": "baseline_count", "value": analyzed_baseline_count},
            {"metric": "intervention_record_count", "value": len(interventions)},
            {
                "metric": "rule_with_evidence_count",
                "value": int(
                    rule_summary["counterfactual_evidence_available"]
                    .astype(bool)
                    .sum()
                ),
            },
        ]
    )
    summary_path = atomic_write_csv(
        summary_frame, tables_root / "counterfactual_intervention_summary.csv"
    )
    policy_path = atomic_write_json(
        selected_policy.to_payload(), data_root / "counterfactual_policy.json"
    )
    source_hashes_after = {
        "step45_audit_sha256": sha256_file(step45["audit_path"]),
        "step45_manifest_sha256": sha256_file(step45["manifest_path"]),
    }
    source_hashes_before = {
        "step45_audit_sha256": step45["audit_sha256"],
        "step45_manifest_sha256": step45["manifest_sha256"],
    }
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("Step 45 artifacts changed during counterfactual analysis.")
    audit_payload: dict[str, object] = {
        "counterfactual_version": COUNTERFACTUAL_INTERVENTION_VERSION,
        "completion_status": "complete",
        "step45_holdout_complete": True,
        "frozen_rules_modified": False,
        "seven_node_holdout_results_modified": False,
        "formal_libraries_modified": False,
        "selected_rule_count": len(selected),
        "baseline_count": analyzed_baseline_count,
        "intervention_record_count": len(interventions),
        "intervention_available_count": int(
            interventions["intervention_available"].astype(bool).sum()
        ),
        "rule_with_evidence_count": int(
            rule_summary["counterfactual_evidence_available"].astype(bool).sum()
        ),
        "source_hashes_before": source_hashes_before,
        "source_hashes_after": source_hashes_after,
        "outputs": {
            "interventions_parquet": str(interventions_path),
            "rule_summary_parquet": str(rule_summary_path),
            "selected_rules_csv": str(selected_path),
            "summary_csv": str(summary_path),
            "policy_json": str(policy_path),
        },
        "counterfactual_intervention_complete": True,
        "research_boundary": (
            "Results are local same-cost edge-swap evidence.  They must not be "
            "described as causal proof or global optimality."
        ),
    }
    audit_path = atomic_write_json(
        audit_payload, logs_root / "counterfactual_intervention_audit.json"
    )
    artifacts = [
        interventions_path,
        rule_summary_path,
        selected_path,
        summary_path,
        policy_path,
        audit_path,
    ]
    manifest_path = atomic_write_json(
        {
            "manifest_version": "counterfactual-intervention-manifest-1.0.0",
            "counterfactual_version": COUNTERFACTUAL_INTERVENTION_VERSION,
            "artifact_count": len(artifacts),
            "artifacts": {str(path): sha256_file(path) for path in artifacts},
            "formal_libraries_modified": False,
            "frozen_rules_modified": False,
            "seven_node_holdout_results_modified": False,
        },
        logs_root / "counterfactual_intervention_manifest.json",
    )
    return CounterfactualInterventionResult(
        version=COUNTERFACTUAL_INTERVENTION_VERSION,
        interventions_parquet=interventions_path,
        rule_summary_parquet=rule_summary_path,
        selected_rules_csv=selected_path,
        summary_csv=summary_path,
        policy_json=policy_path,
        audit_json=audit_path,
        manifest_json=manifest_path,
        selected_rule_count=len(selected),
        baseline_count=analyzed_baseline_count,
        intervention_record_count=len(interventions),
        rule_with_evidence_count=int(
            rule_summary["counterfactual_evidence_available"].astype(bool).sum()
        ),
    )


__all__ = [
    "COUNTERFACTUAL_INTERVENTION_VERSION",
    "COUNTERFACTUAL_POLICY_VERSION",
    "CounterfactualInterventionResult",
    "CounterfactualPolicy",
    "choose_aligned_counterfactuals",
    "enumerate_legal_same_cost_swaps",
    "evaluate_exact_metrics",
    "run_counterfactual_interventions",
    "select_counterfactual_rules",
    "summarize_counterfactual_rules",
]
