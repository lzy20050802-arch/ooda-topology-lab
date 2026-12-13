"""One-time seven-node holdout evaluation under the frozen Step 44 rules."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Final, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from ooda_topology.core import (
    OODAConfiguration,
    build_configuration_id,
    format_readable_topology_id,
    generate_allowed_edges,
    iter_ooda_configurations,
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
    normalize_topology_id,
    sha256_file,
    sha256_payload,
    validate_artifact_manifest,
)
from ooda_topology.property_discovery.property_screening import (
    aggregate_case_control_contrasts,
    benjamini_hochberg,
    paired_effect_summary,
)
from ooda_topology.property_discovery.protocol import (
    TARGET_AND_LABEL_COLUMNS,
    PropertyDiscoveryPhase,
    PropertyDiscoveryProtocol,
)
from ooda_topology.property_discovery.rule_freeze import (
    FROZEN_HOLDOUT_POLICY_VERSION,
    PROPERTY_RULE_FREEZE_VERSION,
    FrozenHoldoutPolicy,
)
from ooda_topology.property_discovery.source_audit import inspect_library_source


SEVEN_NODE_HOLDOUT_VERSION: Final[str] = "seven-node-holdout-1.0.0"
HOLDOUT_MASTER_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "configuration_id",
    "topology_ordinal",
    "canonical_mask",
    "edge_count",
    "is_config_pareto",
    "is_node_size_global_pareto",
)
HOLDOUT_CASE_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "readable_id",
    "node_count",
    "configuration_id",
    "observe_count",
    "orient_count",
    "decide_count",
    "act_count",
    "edge_count",
    "canonical_mask",
    "case_category",
    "matched_control_count",
    "is_exactly_matched",
)
HOLDOUT_PAIR_COLUMNS: Final[tuple[str, ...]] = (
    "pair_id",
    "case_topology_id",
    "control_topology_id",
    "case_category",
    "node_count",
    "configuration_id",
    "edge_count",
    "exact_node_count_match",
    "exact_configuration_match",
    "exact_edge_count_match",
)


@dataclass(frozen=True, slots=True)
class SevenNodeHoldoutResult:
    """Formal one-time holdout outputs and preregistered success result."""

    holdout_version: str
    holdout_cases_parquet: Path
    holdout_controls_parquet: Path
    holdout_pairs_parquet: Path
    holdout_cohort_parquet: Path
    holdout_feature_matrix_parquet: Path
    rule_statistics_parquet: Path
    category_effects_parquet: Path
    primary_rules_csv: Path
    holdout_summary_csv: Path
    unmatched_cases_csv: Path
    access_lock_json: Path
    audit_json: Path
    manifest_json: Path
    matched_case_count: int
    unmatched_case_count: int
    unique_control_count: int
    pair_count: int
    frozen_rule_count: int
    primary_rule_count: int
    evaluable_primary_rule_count: int
    replicated_primary_rule_count: int
    primary_direction_replication_rate: float
    primary_success: bool
    execution_status: str = "computed"

    def __post_init__(self) -> None:
        if self.holdout_version != SEVEN_NODE_HOLDOUT_VERSION:
            raise ValueError("Unexpected seven-node holdout version.")
        counts = (
            self.matched_case_count,
            self.unmatched_case_count,
            self.unique_control_count,
            self.pair_count,
            self.frozen_rule_count,
            self.primary_rule_count,
            self.evaluable_primary_rule_count,
            self.replicated_primary_rule_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("Holdout counts cannot be negative.")
        if self.replicated_primary_rule_count > self.evaluable_primary_rule_count:
            raise ValueError("Replicated primary rules cannot exceed evaluable rules.")
        if not 0.0 <= self.primary_direction_replication_rate <= 1.0:
            raise ValueError("Direction replication rate must lie in [0, 1].")
        if self.execution_status not in {"computed", "resumed_complete"}:
            raise ValueError("Unexpected holdout execution status.")


def _require_pyarrow() -> tuple[object, object, object]:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.dataset as ds
    except ImportError as exc:  # pragma: no cover - local dependency contract
        raise RuntimeError("PyArrow is required for seven-node holdout evaluation.") from exc
    return pa, pc, ds


def _configuration_map() -> dict[str, OODAConfiguration]:
    return {
        build_configuration_id(configuration): configuration
        for configuration in iter_ooda_configurations(7)
    }


def edges_from_canonical_mask(
    configuration: OODAConfiguration,
    canonical_mask: int,
) -> tuple[tuple[str, str], ...]:
    """Expand a stable seven-node canonical edge mask."""

    allowed = generate_allowed_edges(configuration)
    mask = int(canonical_mask)
    if mask < 0 or mask >> len(allowed):
        raise ValueError("canonical_mask contains an out-of-range edge bit.")
    return tuple(edge for index, edge in enumerate(allowed) if mask & (1 << index))


def _directory_inventory_digest(path: Path) -> str:
    records = [
        {
            "path": str(file.relative_to(path)),
            "size": int(file.stat().st_size),
            "mtime_ns": int(file.stat().st_mtime_ns),
        }
        for file in sorted(path.rglob("*.parquet"))
    ]
    if not records:
        raise RuntimeError(f"No Parquet files found under {path}.")
    return sha256_payload(records)


def _load_frozen_contract(project_root: Path) -> dict[str, object]:
    data_root = project_root / "data/property_discovery/frozen_rules_v1"
    rules_path = data_root / "frozen_property_rules.parquet"
    policy_path = data_root / "frozen_holdout_policy.json"
    frozen_manifest_path = data_root / "frozen_rule_manifest.json"
    artifact_manifest_path = project_root / "results/logs/property_rule_freeze_manifest.json"
    audit_path = project_root / "results/logs/property_rule_freeze_audit.json"
    for path in (
        rules_path,
        policy_path,
        frozen_manifest_path,
        artifact_manifest_path,
        audit_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    artifact_manifest = validate_artifact_manifest(
        artifact_manifest_path, project_root=project_root, required_artifact_count=6
    )
    audit = load_json_object(audit_path)
    frozen_manifest = load_json_object(frozen_manifest_path)
    policy_payload = load_json_object(policy_path)
    required_audit = (
        audit.get("completion_status") == "complete",
        audit.get("rules_frozen") is True,
        audit.get("property_rule_freeze_complete") is True,
        audit.get("seven_node_holdout_evaluation_started") is False,
        audit.get("seven_node_holdout_labels_accessed") is False,
        audit.get("formal_libraries_modified") is False,
    )
    if not all(required_audit):
        raise RuntimeError("Step 44 audit is not a sealed holdout prerequisite.")
    if frozen_manifest.get("freeze_version") != PROPERTY_RULE_FREEZE_VERSION:
        raise RuntimeError("Frozen rule-manifest version changed.")
    if frozen_manifest.get("rules_frozen") is not True:
        raise RuntimeError("Frozen rule manifest does not unlock holdout access.")
    if frozen_manifest.get("seven_node_holdout_labels_accessed") is not False:
        raise RuntimeError("Frozen manifest unexpectedly reports holdout label access.")
    if policy_payload.get("policy_version") != FROZEN_HOLDOUT_POLICY_VERSION:
        raise RuntimeError("Frozen holdout policy version changed.")
    if sha256_file(rules_path) != frozen_manifest.get("frozen_rules_sha256"):
        raise RuntimeError("Frozen rule table hash does not match its immutable manifest.")
    if sha256_file(policy_path) != frozen_manifest.get("frozen_holdout_policy_sha256"):
        raise RuntimeError("Frozen holdout policy hash changed.")

    policy_fields = {
        field: policy_payload[field]
        for field in FrozenHoldoutPolicy.__dataclass_fields__
        if field in policy_payload
    }
    if "exact_matching_columns" in policy_fields:
        policy_fields["exact_matching_columns"] = tuple(
            policy_fields["exact_matching_columns"]
        )
    policy = FrozenHoldoutPolicy(**policy_fields)
    rules = pd.read_parquet(rules_path)
    if len(rules) != int(frozen_manifest["frozen_rule_count"]):
        raise RuntimeError("Frozen rule count changed after preregistration.")
    return {
        "rules": rules,
        "policy": policy,
        "rules_path": rules_path,
        "policy_path": policy_path,
        "frozen_manifest_path": frozen_manifest_path,
        "frozen_manifest": frozen_manifest,
        "artifact_manifest": artifact_manifest,
        "audit_path": audit_path,
        "audit": audit,
    }


def _existing_complete_result(project_root: Path) -> SevenNodeHoldoutResult | None:
    audit_path = project_root / "results/logs/seven_node_holdout_audit.json"
    manifest_path = project_root / "results/logs/seven_node_holdout_manifest.json"
    if not audit_path.is_file() or not manifest_path.is_file():
        return None
    audit = load_json_object(audit_path)
    if audit.get("seven_node_holdout_complete") is not True:
        return None
    validate_artifact_manifest(manifest_path, project_root=project_root)
    paths = audit["outputs"]
    return SevenNodeHoldoutResult(
        holdout_version=str(audit["holdout_version"]),
        holdout_cases_parquet=Path(str(paths["holdout_cases_parquet"])),
        holdout_controls_parquet=Path(str(paths["holdout_controls_parquet"])),
        holdout_pairs_parquet=Path(str(paths["holdout_pairs_parquet"])),
        holdout_cohort_parquet=Path(str(paths["holdout_cohort_parquet"])),
        holdout_feature_matrix_parquet=Path(str(paths["holdout_feature_matrix_parquet"])),
        rule_statistics_parquet=Path(str(paths["rule_statistics_parquet"])),
        category_effects_parquet=Path(str(paths["category_effects_parquet"])),
        primary_rules_csv=Path(str(paths["primary_rules_csv"])),
        holdout_summary_csv=Path(str(paths["holdout_summary_csv"])),
        unmatched_cases_csv=Path(str(paths["unmatched_cases_csv"])),
        access_lock_json=Path(str(paths["access_lock_json"])),
        audit_json=audit_path,
        manifest_json=manifest_path,
        matched_case_count=int(audit["matched_case_count"]),
        unmatched_case_count=int(audit["unmatched_case_count"]),
        unique_control_count=int(audit["unique_control_count"]),
        pair_count=int(audit["pair_count"]),
        frozen_rule_count=int(audit["frozen_rule_count"]),
        primary_rule_count=int(audit["primary_rule_count"]),
        evaluable_primary_rule_count=int(audit["evaluable_primary_rule_count"]),
        replicated_primary_rule_count=int(audit["replicated_primary_rule_count"]),
        primary_direction_replication_rate=float(
            audit["primary_direction_replication_rate"]
        ),
        primary_success=bool(audit["primary_success"]),
        execution_status="resumed_complete",
    )


def _selected_case_rows(project_root: Path) -> pd.DataFrame:
    _, _, ds = _require_pyarrow()
    selected_root = project_root / "data/topology_library/node_count=7/pareto_topologies"
    dataset = ds.dataset(selected_root, format="parquet")
    columns = [
        "topology_id",
        "readable_id",
        "configuration_id",
        "canonical_mask",
        "edge_count",
        "is_config_pareto",
        "is_node_size_global_pareto",
    ]
    frame = dataset.to_table(columns=columns).to_pandas()
    frame["topology_id"] = frame["topology_id"].map(normalize_topology_id)
    frame = frame.loc[frame["is_config_pareto"].astype(bool)].copy()
    frame["case_category"] = np.where(
        frame["is_node_size_global_pareto"].astype(bool),
        "global_pareto",
        "configuration_pareto_only",
    )
    if frame["topology_id"].duplicated().any():
        raise RuntimeError("Seven-node selected topology identities are not unique.")
    return frame.sort_values(
        ["configuration_id", "edge_count", "case_category", "topology_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def _smallest_ordinary_controls(
    stratum_path: Path,
    *,
    pool_size: int,
) -> pd.DataFrame:
    pa, pc, ds = _require_pyarrow()
    dataset = ds.dataset(stratum_path, format="parquet")
    columns = list(HOLDOUT_MASTER_COLUMNS)
    current = None
    scanner = dataset.scanner(columns=columns, batch_size=262_144)
    for batch in scanner.to_batches():
        table = pa.Table.from_batches([batch])
        ordinary = table.filter(pc.invert(table["is_config_pareto"]))
        if ordinary.num_rows == 0:
            continue
        indices = pc.sort_indices(ordinary, sort_keys=[("topology_id", "ascending")])
        candidate = ordinary.take(indices.slice(0, min(pool_size, ordinary.num_rows)))
        if current is None:
            current = candidate
        else:
            current = pa.concat_tables([current, candidate])
            merged_indices = pc.sort_indices(
                current, sort_keys=[("topology_id", "ascending")]
            )
            current = current.take(
                merged_indices.slice(0, min(pool_size, current.num_rows))
            )
    if current is None:
        return pd.DataFrame(columns=columns)
    frame = current.to_pandas()
    frame["topology_id"] = frame["topology_id"].map(normalize_topology_id)
    return frame.sort_values("topology_id", kind="mergesort").drop_duplicates(
        "topology_id"
    )


def build_holdout_matching(
    project_root: Path,
    policy: FrozenHoldoutPolicy,
    *,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build exact seven-node cases, controls, pairs, and unmatched cases."""

    cases = _selected_case_rows(project_root)
    configurations = _configuration_map()
    for column in ("observe_count", "orient_count", "decide_count", "act_count"):
        cases[column] = 0
    for configuration_id, configuration in configurations.items():
        mask = cases["configuration_id"].astype(str).eq(configuration_id)
        counts = configuration.configuration_tuple
        cases.loc[mask, [
            "observe_count", "orient_count", "decide_count", "act_count"
        ]] = counts
    cases["node_count"] = 7
    cases["matched_control_count"] = 0
    cases["is_exactly_matched"] = False

    control_frames: list[pd.DataFrame] = []
    pair_rows: list[dict[str, object]] = []
    matched_case_ids: set[str] = set()
    strata = list(cases.groupby(["configuration_id", "edge_count"], sort=True))
    for position, ((configuration_id, edge_count), group) in enumerate(strata, start=1):
        stratum_path = (
            project_root
            / "data/topology_library/node_count=7/topology_master"
            / f"configuration_id={configuration_id}"
            / f"edge_count={int(edge_count):02d}"
        )
        if not stratum_path.is_dir():
            raise FileNotFoundError(stratum_path)
        pool_size = min(
            policy.maximum_control_pool_per_stratum,
            max(policy.controls_per_case, len(group) * policy.controls_per_case),
        )
        controls = _smallest_ordinary_controls(stratum_path, pool_size=pool_size)
        if not controls.empty:
            configuration = configurations[str(configuration_id)]
            controls["readable_id"] = [
                format_readable_topology_id(configuration, int(value))
                for value in controls["topology_ordinal"]
            ]
            controls["node_count"] = 7
            counts = configuration.configuration_tuple
            controls["observe_count"] = counts[0]
            controls["orient_count"] = counts[1]
            controls["decide_count"] = counts[2]
            controls["act_count"] = counts[3]
            control_frames.append(controls)
            control_ids = controls["topology_id"].astype(str).tolist()
            ordered_cases = group.sort_values(
                ["case_category", "topology_id"], kind="mergesort"
            )
            for case_position, case in enumerate(ordered_cases.itertuples(index=False)):
                count = min(policy.controls_per_case, len(control_ids))
                if count == 0:
                    continue
                start = (case_position * policy.controls_per_case) % len(control_ids)
                selected_ids = [
                    control_ids[(start + offset) % len(control_ids)]
                    for offset in range(count)
                ]
                selected_ids = list(dict.fromkeys(selected_ids))
                for rank, control_id in enumerate(selected_ids, start=1):
                    pair_payload = {
                        "case_topology_id": str(case.topology_id),
                        "control_topology_id": control_id,
                        "rank": rank,
                        "policy_version": policy.policy_version,
                    }
                    pair_rows.append(
                        {
                            "pair_id": "H7P_" + sha256_payload(pair_payload),
                            "case_topology_id": str(case.topology_id),
                            "control_topology_id": control_id,
                            "case_category": str(case.case_category),
                            "node_count": 7,
                            "configuration_id": str(configuration_id),
                            "edge_count": int(edge_count),
                            "exact_node_count_match": True,
                            "exact_configuration_match": True,
                            "exact_edge_count_match": True,
                        }
                    )
                matched_case_ids.add(str(case.topology_id))
                cases.loc[
                    cases["topology_id"].astype(str).eq(str(case.topology_id)),
                    ["matched_control_count", "is_exactly_matched"],
                ] = [len(selected_ids), True]
        if progress_callback is not None:
            progress_callback(
                f"[holdout matching] strata={position}/{len(strata)} "
                f"configuration={configuration_id} edge_count={int(edge_count)} "
                f"cases={len(group)} controls={len(controls)}"
            )

    controls = (
        pd.concat(control_frames, ignore_index=True)
        if control_frames
        else pd.DataFrame()
    )
    if not controls.empty:
        controls = controls.sort_values(
            ["configuration_id", "edge_count", "topology_id"], kind="mergesort"
        ).drop_duplicates("topology_id")
    pairs = pd.DataFrame(pair_rows, columns=list(HOLDOUT_PAIR_COLUMNS))
    matched = cases.loc[cases["topology_id"].isin(matched_case_ids)].copy()
    unmatched = cases.loc[~cases["topology_id"].isin(matched_case_ids)].copy()
    if pairs.empty or matched.empty or controls.empty:
        raise RuntimeError("The seven-node holdout matching produced no exact pairs.")
    if not pairs[
        [
            "exact_node_count_match",
            "exact_configuration_match",
            "exact_edge_count_match",
        ]
    ].astype(bool).all(axis=None):
        raise RuntimeError("A seven-node holdout pair is not exactly matched.")
    if set(pairs["case_topology_id"]) != set(matched["topology_id"]):
        raise RuntimeError("Holdout pair-to-case coverage is incomplete.")
    return (
        matched.sort_values(
            ["case_category", "configuration_id", "edge_count", "topology_id"],
            kind="mergesort",
        ).reset_index(drop=True),
        controls.reset_index(drop=True),
        pairs.sort_values("pair_id", kind="mergesort").reset_index(drop=True),
        unmatched.reset_index(drop=True),
    )


def _role_capacity(configuration: OODAConfiguration) -> dict[str, int]:
    return {
        "ROOT": 1,
        "OBS_FOLLOWER": configuration.observe - 1,
        "ORI": configuration.orient,
        "DEC": configuration.decide,
        "ACT": configuration.act,
    }


def _motif_possible(configuration: OODAConfiguration, labels_json: object) -> bool:
    if labels_json is None or (isinstance(labels_json, float) and math.isnan(labels_json)):
        return True
    labels = json.loads(str(labels_json))
    required = Counter(str(value) for value in labels)
    capacity = _role_capacity(configuration)
    return all(capacity.get(label, 0) >= count for label, count in required.items())


def materialize_holdout_features(
    cohort: pd.DataFrame,
    frozen_rules: pd.DataFrame,
    *,
    progress_callback: Callable[[str], None] | None = None,
    progress_interval: int = 250,
) -> pd.DataFrame:
    """Compute exactly the preregistered scalar and motif rule values."""

    configurations = _configuration_map()
    rule_ids = frozen_rules["candidate_id"].astype(str).tolist()
    scalar_rules = frozen_rules.loc[
        frozen_rules["candidate_type"].astype(str).eq("scalar")
    ]
    motif_rules = frozen_rules.loc[
        frozen_rules["candidate_type"].astype(str).eq("motif")
    ]
    scalar_lookup = {
        str(row.candidate_id): str(row.feature_name)
        for row in scalar_rules.itertuples(index=False)
    }
    motif_lookup = {
        str(row.candidate_id): str(row.feature_name)
        for row in motif_rules.itertuples(index=False)
    }
    motif_labels = {
        str(row.candidate_id): getattr(row, "node_labels_json", None)
        for row in motif_rules.itertuples(index=False)
    }
    rows: list[dict[str, object]] = []
    total = len(cohort)
    for position, row in enumerate(cohort.itertuples(index=False), start=1):
        configuration = configurations[str(row.configuration_id)]
        edges = edges_from_canonical_mask(configuration, int(row.canonical_mask))
        scalar = compute_scalar_topology_features(configuration, edges)
        motif_rows, _ = enumerate_colored_motif_counts(configuration, edges)
        motif_values = {
            str(item["motif_id"]): float(item["motif_opportunity_density"])
            for item in motif_rows
        }
        record: dict[str, object] = {
            "topology_id": str(row.topology_id),
            "readable_id": str(row.readable_id),
            "node_count": 7,
            "configuration_id": str(row.configuration_id),
            "edge_count": int(row.edge_count),
            "dataset_role": str(row.dataset_role),
        }
        for candidate_id, feature_name in scalar_lookup.items():
            record[candidate_id] = float(scalar[feature_name])
        for candidate_id, motif_id in motif_lookup.items():
            if not _motif_possible(configuration, motif_labels[candidate_id]):
                record[candidate_id] = np.nan
            else:
                record[candidate_id] = float(motif_values.get(motif_id, 0.0))
        if set(rule_ids) - set(record):
            raise RuntimeError("A frozen rule value was not materialized.")
        rows.append(record)
        if progress_callback is not None and (
            position % progress_interval == 0 or position == total
        ):
            progress_callback(
                f"[holdout features] topologies={position}/{total} rules={len(rule_ids)}"
            )
    return pd.DataFrame(rows)


def _rule_statistics(
    features: pd.DataFrame,
    cases: pd.DataFrame,
    pairs: pd.DataFrame,
    frozen_rules: pd.DataFrame,
    policy: FrozenHoldoutPolicy,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    topology_ids = features["topology_id"].astype(str).tolist()
    rule_ids = frozen_rules["candidate_id"].astype(str).tolist()
    matrix = features[rule_ids].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    ordered_cases = cases.sort_values("topology_id", kind="mergesort").reset_index(drop=True)
    contrasts, case_values, control_means = aggregate_case_control_contrasts(
        matrix,
        topology_ids=topology_ids,
        cases=ordered_cases,
        pairs=pairs,
    )
    categories = ordered_cases["case_category"].astype(str).to_numpy()
    rows: list[dict[str, object]] = []
    category_rows: list[dict[str, object]] = []
    for position, rule in enumerate(frozen_rules.itertuples(index=False)):
        values = contrasts[:, position]
        pooled = paired_effect_summary(
            values,
            total_case_count=len(ordered_cases),
            minimum_valid_cases=10,
            minimum_nonzero_contrasts=5,
        )
        category_summaries: dict[str, dict[str, object]] = {}
        for category in (
            policy.confirmatory_case_category,
            policy.secondary_case_category,
        ):
            mask = categories == category
            summary = paired_effect_summary(
                values[mask],
                total_case_count=int(mask.sum()),
                minimum_valid_cases=10,
                minimum_nonzero_contrasts=5,
            )
            category_summaries[category] = summary
            category_rows.append(
                {
                    "candidate_id": str(rule.candidate_id),
                    "candidate_type": str(rule.candidate_type),
                    "frozen_rule_tier": str(rule.frozen_rule_tier),
                    "case_category": category,
                    **summary,
                }
            )
        primary = category_summaries[policy.confirmatory_case_category]
        discovery_direction = int(rule.effect_direction)
        holdout_effect = float(primary["rank_biserial"])
        aligned = discovery_direction * holdout_effect
        frozen_record = frozen_rules.iloc[position].to_dict()
        rows.append(
            {
                **frozen_record,
                "pooled_rank_biserial": float(pooled["rank_biserial"]),
                "pooled_p_value": float(pooled["p_value"]),
                "confirmatory_case_count_valid": int(primary["case_count_valid"]),
                "confirmatory_nonzero_contrast_count": int(
                    primary["nonzero_contrast_count"]
                ),
                "holdout_rank_biserial": holdout_effect,
                "holdout_p_value": float(primary["p_value"]),
                "holdout_statistically_tested": bool(primary["statistically_tested"]),
                "aligned_rank_biserial": aligned,
                "direction_replicated": bool(
                    primary["statistically_tested"] and aligned > 0.0
                ),
                "holdout_case_value_mean": float(
                    np.nanmean(
                        case_values[categories == policy.confirmatory_case_category, position]
                    )
                ),
                "holdout_control_mean": float(
                    np.nanmean(
                        control_means[
                            categories == policy.confirmatory_case_category, position
                        ]
                    )
                ),
            }
        )
    statistics_frame = pd.DataFrame(rows)
    statistics_frame["holdout_q_value"] = 1.0
    for family in ("primary_confirmatory_rules", "secondary_exploratory_rules"):
        mask = statistics_frame["holdout_analysis_family"].astype(str).eq(family)
        tested = mask & statistics_frame["holdout_statistically_tested"].astype(bool)
        if tested.any():
            statistics_frame.loc[tested, "holdout_q_value"] = benjamini_hochberg(
                statistics_frame.loc[tested, "holdout_p_value"].astype(float).to_numpy()
            )
    statistics_frame["individually_confirmed"] = (
        statistics_frame["frozen_rule_tier"].astype(str).eq("primary_confirmatory")
        & statistics_frame["holdout_statistically_tested"].astype(bool)
        & (
            statistics_frame["aligned_rank_biserial"].astype(float)
            >= policy.individual_confirmation_minimum_aligned_rank_biserial
        )
        & (
            statistics_frame["holdout_q_value"].astype(float)
            <= policy.individual_confirmation_fdr_alpha
        )
    )

    primary_mask = statistics_frame["frozen_rule_tier"].astype(str).eq(
        "primary_confirmatory"
    )
    primary = statistics_frame.loc[primary_mask]
    evaluable = primary.loc[primary["holdout_statistically_tested"].astype(bool)]
    replicated = evaluable.loc[evaluable["direction_replicated"].astype(bool)]
    evaluable_fraction = len(evaluable) / max(len(primary), 1)
    replication_rate = len(replicated) / max(len(evaluable), 1)
    sign_test_p = (
        float(
            stats.binomtest(
                len(replicated),
                len(evaluable),
                p=policy.direction_replication_null_probability,
                alternative="greater",
            ).pvalue
        )
        if len(evaluable)
        else 1.0
    )
    median_aligned = (
        float(np.nanmedian(evaluable["aligned_rank_biserial"].astype(float)))
        if len(evaluable)
        else float("nan")
    )
    primary_success = bool(
        evaluable_fraction >= policy.minimum_primary_evaluable_fraction
        and replication_rate >= policy.minimum_primary_direction_replication_rate
        and sign_test_p <= policy.global_direction_sign_test_alpha
        and median_aligned > policy.minimum_positive_median_aligned_effect
    )
    summary = {
        "primary_rule_count": int(len(primary)),
        "evaluable_primary_rule_count": int(len(evaluable)),
        "replicated_primary_rule_count": int(len(replicated)),
        "individually_confirmed_primary_rule_count": int(
            primary["individually_confirmed"].astype(bool).sum()
        ),
        "primary_evaluable_fraction": float(evaluable_fraction),
        "primary_direction_replication_rate": float(replication_rate),
        "primary_direction_sign_test_p_value": float(sign_test_p),
        "primary_median_aligned_rank_biserial": median_aligned,
        "primary_success": primary_success,
    }
    return statistics_frame, pd.DataFrame(category_rows), summary


def evaluate_seven_node_holdout(
    project_root: str | Path,
    *,
    artifact_root: str | Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> SevenNodeHoldoutResult:
    """Execute or validate the single preregistered seven-node holdout."""

    project_path = Path(project_root).resolve()
    output_root = project_path if artifact_root is None else Path(artifact_root).resolve()
    if output_root == project_path:
        existing = _existing_complete_result(project_path)
        if existing is not None:
            return existing

    frozen = _load_frozen_contract(project_path)
    policy: FrozenHoldoutPolicy = frozen["policy"]
    rules: pd.DataFrame = frozen["rules"]
    protocol = PropertyDiscoveryProtocol()
    protocol.assert_access(
        node_count=7,
        phase=PropertyDiscoveryPhase.HOLDOUT_EVALUATION,
        columns=TARGET_AND_LABEL_COLUMNS,
        rules_frozen=True,
    )
    source_inventory = inspect_library_source(project_path, node_count=7)
    if not (
        source_inventory.metrics_complete
        and source_inventory.pareto_complete
        and source_inventory.schema_complete
        and source_inventory.count_contract_complete
    ):
        raise RuntimeError("The sealed seven-node formal library contract failed.")

    data_root = output_root / "data/property_discovery/seven_node_holdout_v1"
    tables_root = output_root / "results/tables"
    logs_root = output_root / "results/logs"
    access_lock_path = data_root / "HOLDOUT_ACCESS_LOCK.json"
    unlock_token = str(frozen["frozen_manifest"]["holdout_unlock_token"])
    lock_payload = {
        "lock_version": "seven-node-holdout-access-lock-1.0.0",
        "holdout_version": SEVEN_NODE_HOLDOUT_VERSION,
        "holdout_unlock_token": unlock_token,
        "rule_set_digest": frozen["frozen_manifest"]["rule_set_digest"],
        "holdout_policy_digest": frozen["frozen_manifest"]["holdout_policy_digest"],
        "rules_frozen": True,
        "seven_node_holdout_evaluation_started": True,
        "anti_tuning_rule": frozen["frozen_manifest"]["anti_tuning_rule"],
    }
    if access_lock_path.is_file():
        existing_lock = load_json_object(access_lock_path)
        if existing_lock != lock_payload:
            raise RuntimeError("A different seven-node holdout access lock already exists.")
    else:
        atomic_write_json(lock_payload, access_lock_path)

    formal_manifest_path = project_path / "results/logs/seven_node_formal_library_manifest.json"
    formal_audit_path = project_path / "results/logs/seven_node_formal_library_pareto.json"
    pareto_root = project_path / "data/topology_library/node_count=7/pareto_topologies"
    master_root = project_path / "data/topology_library/node_count=7/topology_master"
    source_state_before = {
        "formal_manifest_sha256": sha256_file(formal_manifest_path),
        "formal_audit_sha256": sha256_file(formal_audit_path),
        "pareto_inventory_digest": _directory_inventory_digest(pareto_root),
        "master_inventory_digest": _directory_inventory_digest(master_root),
    }

    cases, controls, pairs, unmatched = build_holdout_matching(
        project_path, policy, progress_callback=progress_callback
    )
    case_cohort = cases.copy()
    case_cohort["dataset_role"] = "holdout_case"
    control_cohort = controls.copy()
    control_cohort["dataset_role"] = "ordinary_control"
    common_columns = [
        "topology_id",
        "readable_id",
        "node_count",
        "configuration_id",
        "observe_count",
        "orient_count",
        "decide_count",
        "act_count",
        "edge_count",
        "canonical_mask",
        "dataset_role",
    ]
    cohort = pd.concat(
        [case_cohort[common_columns], control_cohort[common_columns]],
        ignore_index=True,
    ).drop_duplicates("topology_id")
    cohort = cohort.sort_values(
        ["dataset_role", "configuration_id", "edge_count", "topology_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    features = materialize_holdout_features(
        cohort, rules, progress_callback=progress_callback
    )
    rule_statistics, category_effects, primary_summary = _rule_statistics(
        features, cases, pairs, rules, policy
    )

    cases_path = atomic_write_parquet(cases, data_root / "holdout_cases.parquet")
    controls_path = atomic_write_parquet(
        controls, data_root / "holdout_controls.parquet"
    )
    pairs_path = atomic_write_parquet(pairs, data_root / "holdout_pairs.parquet")
    cohort_path = atomic_write_parquet(cohort, data_root / "holdout_cohort.parquet")
    features_path = atomic_write_parquet(
        features, data_root / "holdout_feature_matrix.parquet"
    )
    statistics_path = atomic_write_parquet(
        rule_statistics.sort_values("frozen_rank", kind="mergesort"),
        data_root / "holdout_rule_statistics.parquet",
    )
    category_path = atomic_write_parquet(
        category_effects.sort_values(
            ["frozen_rule_tier", "candidate_id", "case_category"],
            kind="mergesort",
        ),
        data_root / "holdout_category_effects.parquet",
    )
    primary_csv_path = atomic_write_csv(
        rule_statistics.loc[
            rule_statistics["frozen_rule_tier"].astype(str).eq(
                "primary_confirmatory"
            )
        ].sort_values("frozen_rank", kind="mergesort"),
        tables_root / "seven_node_holdout_primary_rules.csv",
    )
    summary_frame = pd.DataFrame(
        [
            {"metric": key, "value": value}
            for key, value in {
                "matched_case_count": len(cases),
                "unmatched_case_count": len(unmatched),
                "unique_control_count": controls["topology_id"].nunique(),
                "pair_count": len(pairs),
                "frozen_rule_count": len(rules),
                **primary_summary,
            }.items()
        ]
    )
    summary_path = atomic_write_csv(
        summary_frame, tables_root / "seven_node_holdout_summary.csv"
    )
    unmatched_path = atomic_write_csv(
        unmatched, tables_root / "seven_node_holdout_unmatched_cases.csv"
    )

    source_state_after = {
        "formal_manifest_sha256": sha256_file(formal_manifest_path),
        "formal_audit_sha256": sha256_file(formal_audit_path),
        "pareto_inventory_digest": _directory_inventory_digest(pareto_root),
        "master_inventory_digest": _directory_inventory_digest(master_root),
    }
    if source_state_before != source_state_after:
        raise RuntimeError("The sealed seven-node formal library changed during holdout.")

    outputs = {
        "holdout_cases_parquet": str(cases_path),
        "holdout_controls_parquet": str(controls_path),
        "holdout_pairs_parquet": str(pairs_path),
        "holdout_cohort_parquet": str(cohort_path),
        "holdout_feature_matrix_parquet": str(features_path),
        "rule_statistics_parquet": str(statistics_path),
        "category_effects_parquet": str(category_path),
        "primary_rules_csv": str(primary_csv_path),
        "holdout_summary_csv": str(summary_path),
        "unmatched_cases_csv": str(unmatched_path),
        "access_lock_json": str(access_lock_path),
    }
    audit_payload: dict[str, object] = {
        "holdout_version": SEVEN_NODE_HOLDOUT_VERSION,
        "completion_status": "complete",
        "holdout_execution_count": 1,
        "rules_frozen_before_access": True,
        "seven_node_holdout_evaluation_started": True,
        "seven_node_holdout_labels_accessed": True,
        "formal_target_columns_read": True,
        "formal_libraries_read_only": True,
        "formal_libraries_modified": False,
        "holdout_unlock_token": unlock_token,
        "rule_set_digest": frozen["frozen_manifest"]["rule_set_digest"],
        "holdout_policy_digest": frozen["frozen_manifest"]["holdout_policy_digest"],
        "matched_case_count": len(cases),
        "unmatched_case_count": len(unmatched),
        "unique_control_count": int(controls["topology_id"].nunique()),
        "pair_count": len(pairs),
        "frozen_rule_count": len(rules),
        **primary_summary,
        "source_state_before": source_state_before,
        "source_state_after": source_state_after,
        "source_artifacts_modified": False,
        "outputs": outputs,
        "seven_node_holdout_complete": True,
        "research_boundary": (
            "This is the single preregistered seven-node evaluation. Primary success "
            "is determined only by the frozen primary rule family and frozen global-"
            "Pareto criteria. Secondary results are exploratory and cannot retroactively "
            "change discovery thresholds or candidate directions."
        ),
    }
    audit_path = atomic_write_json(
        audit_payload, logs_root / "seven_node_holdout_audit.json"
    )
    artifact_paths = [
        cases_path,
        controls_path,
        pairs_path,
        cohort_path,
        features_path,
        statistics_path,
        category_path,
        primary_csv_path,
        summary_path,
        unmatched_path,
        access_lock_path,
        audit_path,
    ]
    manifest_payload: Mapping[str, object] = {
        "manifest_version": "seven-node-holdout-manifest-1.0.0",
        "holdout_version": SEVEN_NODE_HOLDOUT_VERSION,
        "artifact_count": len(artifact_paths),
        "artifacts": {str(path): sha256_file(path) for path in artifact_paths},
        "holdout_execution_count": 1,
        "rules_frozen_before_access": True,
        "seven_node_holdout_labels_accessed": True,
        "formal_libraries_modified": False,
    }
    manifest_path = atomic_write_json(
        manifest_payload, logs_root / "seven_node_holdout_manifest.json"
    )

    return SevenNodeHoldoutResult(
        holdout_version=SEVEN_NODE_HOLDOUT_VERSION,
        holdout_cases_parquet=cases_path,
        holdout_controls_parquet=controls_path,
        holdout_pairs_parquet=pairs_path,
        holdout_cohort_parquet=cohort_path,
        holdout_feature_matrix_parquet=features_path,
        rule_statistics_parquet=statistics_path,
        category_effects_parquet=category_path,
        primary_rules_csv=primary_csv_path,
        holdout_summary_csv=summary_path,
        unmatched_cases_csv=unmatched_path,
        access_lock_json=access_lock_path,
        audit_json=audit_path,
        manifest_json=manifest_path,
        matched_case_count=len(cases),
        unmatched_case_count=len(unmatched),
        unique_control_count=int(controls["topology_id"].nunique()),
        pair_count=len(pairs),
        frozen_rule_count=len(rules),
        primary_rule_count=int(primary_summary["primary_rule_count"]),
        evaluable_primary_rule_count=int(
            primary_summary["evaluable_primary_rule_count"]
        ),
        replicated_primary_rule_count=int(
            primary_summary["replicated_primary_rule_count"]
        ),
        primary_direction_replication_rate=float(
            primary_summary["primary_direction_replication_rate"]
        ),
        primary_success=bool(primary_summary["primary_success"]),
    )


__all__ = [
    "HOLDOUT_CASE_COLUMNS",
    "HOLDOUT_MASTER_COLUMNS",
    "HOLDOUT_PAIR_COLUMNS",
    "SEVEN_NODE_HOLDOUT_VERSION",
    "SevenNodeHoldoutResult",
    "build_holdout_matching",
    "edges_from_canonical_mask",
    "evaluate_seven_node_holdout",
    "materialize_holdout_features",
]
