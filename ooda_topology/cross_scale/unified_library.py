"""Seal the Step55 4--9 layered library without flattening evidence scopes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, Mapping

import numpy as np
import pandas as pd

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.library_query import select_task_representative_ids
from ooda_topology.cross_scale.protocol import (
    TaskPreset,
    TaskProfile,
    is_full_sha256,
)
from ooda_topology.property_discovery.graph_features import (
    compute_scalar_topology_features,
)
from ooda_topology.search import sha256_file, write_json_atomic
from ooda_topology.cross_scale.validation import _write_dataframe_atomic


UNIFIED_LIBRARY_VERSION: Final[str] = "step55-unified-library-1.0.1"
UNIFIED_LIBRARY_SCHEMA_VERSION: Final[str] = "step55-unified-library-schema-1.0.0"
UNIFIED_LIBRARY_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step55_unified_4_9_v1/layered_topologies.parquet"
)
UNIFIED_INDEX_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step55_unified_4_9_v1/condition_index.parquet"
)

RULE_FEATURES: Final[tuple[str, ...]] = (
    "root_outgoing_edge_share",
    "root_distance_max",
    "grounded_offdiagonal_frobenius_per_sqrt_follower",
    "root_distance_mean",
    "grounded_inverse_frobenius_per_sqrt_follower",
    "grounded_condition_number_2",
    "grounded_symmetric_part_eigen_min",
    "grounded_singular_min",
    "grounded_inverse_norm_2",
    "follower_out_degree_mean",
)

SOURCE_MANIFESTS: Final[tuple[str, ...]] = (
    "results/logs/step55_compact_replay_truth_manifest.json",
    "results/logs/step55_eight_node_retrospective_formal_v1_0_3_manifest.json",
    "results/logs/step55_nine_node_prospective_formal_v1_manifest.json",
    "results/logs/step54_cross_scale_synthesis_manifest.json",
)


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _verify_manifest(root: Path, relative_path: str) -> str:
    path = root / relative_path
    payload = _read_json(path)
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        raise RuntimeError(f"Manifest artifact mapping is missing: {relative_path}")
    if int(payload.get("artifact_count", -1)) != len(artifacts):
        raise RuntimeError(f"Manifest artifact count changed: {relative_path}")
    for artifact, expected_sha256 in artifacts.items():
        artifact_path = root / str(artifact)
        if (
            not artifact_path.is_file()
            or sha256_file(artifact_path) != str(expected_sha256)
        ):
            raise RuntimeError(f"Manifest artifact mismatch: {artifact}")
    return sha256_file(path)


def _configuration_tuple_map(node_counts: tuple[int, ...]) -> dict[str, str]:
    from ooda_topology.core import build_configuration_id, iter_ooda_configurations

    return {
        build_configuration_id(configuration): ",".join(
            str(value) for value in configuration.configuration_tuple
        )
        for node_count in node_counts
        for configuration in iter_ooda_configurations(node_count)
    }


def _base_columns(frame: pd.DataFrame) -> pd.DataFrame:
    columns = (
        "topology_id",
        "node_count",
        "configuration_id",
        "configuration_tuple",
        "edge_budget",
        "quality_layer",
        "survival_numerator",
        "survival_denominator",
        "settling_time",
        "worst_case_error_energy",
        "canonical_edges_json",
        "source_route",
        "source_seed",
        "source_archive",
        "evidence_scope",
        "claim_scope",
        "global_pareto_claim_allowed",
        "task_representative_presets",
        "strict_metrics_authoritative",
        "schema_version",
    )
    result = frame.loc[:, list(columns)].copy()
    result["node_count"] = result["node_count"].astype("int64")
    result["edge_budget"] = result["edge_budget"].astype("int64")
    result["survival_numerator"] = result["survival_numerator"].astype("int64")
    result["survival_denominator"] = result["survival_denominator"].astype("int64")
    result["source_seed"] = result["source_seed"].astype("Int64")
    return result


def _exact_rows(root: Path) -> pd.DataFrame:
    source = pd.read_parquet(
        root
        / "data/topology_library/step55_compact_replay_truth_v1/high_quality_topologies.parquet"
    )
    tuples = _configuration_tuple_map((4, 5, 6, 7))
    result = source.copy()
    result["configuration_tuple"] = result["configuration_id"].map(tuples)
    result["canonical_edges_json"] = pd.NA
    result["source_route"] = "complete_enumeration"
    result["source_seed"] = pd.NA
    result["source_archive"] = "step55_compact_replay_truth_v1"
    result["evidence_scope"] = "exact_complete_condition_ground_truth"
    result["claim_scope"] = "global_within_fixed_condition"
    result["global_pareto_claim_allowed"] = True
    result["task_representative_presets"] = ""
    result["strict_metrics_authoritative"] = True
    result["schema_version"] = UNIFIED_LIBRARY_SCHEMA_VERSION
    return _base_columns(result)


def _eight_rows(root: Path) -> pd.DataFrame:
    source = pd.read_parquet(
        root
        / "data/topology_library/step55_eight_node_retrospective_v1/"
        "step55_eight_node_best_found_formal_v1_0_3.parquet"
    )
    result = source.rename(
        columns={
            "single_edge_survive_count": "survival_numerator",
            "single_edge_survival_total": "survival_denominator",
            "strict_settling_time_T_0.02_math": "settling_time",
            "worst_case_error_energy_J_wc": "worst_case_error_energy",
            "seed": "source_seed",
        }
    )
    result["source_archive"] = "step55_eight_node_retrospective_v1_0_3"
    result["evidence_scope"] = "retrospective_strict_union_best_found"
    result["claim_scope"] = "retrospective_best_found_under_declared_budget"
    result["global_pareto_claim_allowed"] = False
    result["strict_metrics_authoritative"] = True
    result["schema_version"] = UNIFIED_LIBRARY_SCHEMA_VERSION
    return _base_columns(result)


def _nine_rows(root: Path) -> pd.DataFrame:
    source = pd.read_parquet(
        root / "data/topology_library/step55_nine_node_best_found_formal_v1.parquet"
    )
    result = source.rename(
        columns={
            "single_edge_survive_count": "survival_numerator",
            "single_edge_survival_total": "survival_denominator",
            "strict_settling_time_T_0.02_math": "settling_time",
            "worst_case_error_energy_J_wc": "worst_case_error_energy",
            "seed": "source_seed",
        }
    )
    result["source_route"] = "prospective_shared_pool"
    result["source_archive"] = "step55_nine_node_prospective_formal_v1"
    result["evidence_scope"] = "prospective_strict_union_best_found"
    result["claim_scope"] = "prospective_best_found_under_frozen_budget"
    result["global_pareto_claim_allowed"] = False
    result["task_representative_presets"] = ""
    result["strict_metrics_authoritative"] = True
    result["schema_version"] = UNIFIED_LIBRARY_SCHEMA_VERSION
    return _base_columns(result)


def _annotate_preset_representatives(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    tags: dict[str, list[str]] = {str(value): [] for value in result["topology_id"]}
    keys = ("node_count", "configuration_id", "edge_budget")
    for _, group in result.groupby(list(keys), sort=True):
        for preset in TaskPreset:
            ids = select_task_representative_ids(group, TaskProfile(preset))
            for topology_id in ids:
                tags[topology_id].append(preset.value)
    result["task_representative_presets"] = result["topology_id"].map(
        lambda topology_id: "|".join(tags[str(topology_id)])
    )
    return result


def build_unified_library(root: Path) -> pd.DataFrame:
    """Harmonize sealed exact and budget-limited archives with explicit scope."""

    frame = pd.concat(
        (_exact_rows(root), _eight_rows(root), _nine_rows(root)),
        ignore_index=True,
    )
    frame = _annotate_preset_representatives(frame)
    if frame["topology_id"].duplicated().any():
        raise RuntimeError("Unified library contains duplicate formal identities.")
    if not frame["topology_id"].map(is_full_sha256).all():
        raise RuntimeError("Unified library contains an invalid formal identity.")
    if not (frame["survival_denominator"] == frame["edge_budget"]).all():
        raise RuntimeError("Unified library contains an invalid exact R1 denominator.")
    if set(frame["node_count"].unique()) != set(range(4, 10)):
        raise RuntimeError("Unified library does not cover every scale from 4 through 9.")
    return frame.sort_values(
        ["node_count", "configuration_id", "edge_budget", "quality_layer", "topology_id"],
        kind="stable",
    ).reset_index(drop=True)


def _condition_index(root: Path, library: pd.DataFrame) -> pd.DataFrame:
    exact_index = pd.read_parquet(
        root / "data/topology_library/step55_compact_replay_truth_v1/condition_index.parquet"
    )
    exact_counts = exact_index.rename(columns={"topology_count": "source_topology_count"})[
        ["node_count", "configuration_id", "edge_budget", "source_topology_count"]
    ]
    eight = pd.read_parquet(
        root
        / "results/tables/step55_eight_node_retrospective_conditions_formal_v1_0_3.parquet"
    )
    eight_counts = eight.rename(
        columns={"union_strict_candidate_count": "source_topology_count"}
    )[["configuration_id", "edge_budget", "source_topology_count"]]
    eight_counts.insert(0, "node_count", 8)
    nine = pd.read_csv(
        root / "results/tables/step55_nine_node_prospective_conditions_formal_v1.csv"
    )
    extracted = nine["condition_id"].str.extract(
        r"^(?P<configuration_id>N9_C\d+)_M(?P<edge_budget>\d+)$"
    )
    nine_counts = pd.DataFrame(
        {
            "node_count": 9,
            "configuration_id": extracted["configuration_id"],
            "edge_budget": extracted["edge_budget"].astype(int),
            "source_topology_count": nine["strict_unique_topology_count"].astype(int),
        }
    )
    source_counts = pd.concat((exact_counts, eight_counts, nine_counts), ignore_index=True)
    grouped = (
        library.groupby(
            [
                "node_count",
                "configuration_id",
                "configuration_tuple",
                "edge_budget",
                "evidence_scope",
                "claim_scope",
                "global_pareto_claim_allowed",
            ],
            sort=True,
            dropna=False,
        )
        .agg(
            archived_topology_count=("topology_id", "size"),
            pareto_core_count=("quality_layer", lambda values: int((values == "pareto_core").sum())),
            near_pareto_count=("quality_layer", lambda values: int((values == "near_pareto").sum())),
            task_representative_count=(
                "task_representative_presets",
                lambda values: int((values.astype(str).str.len() > 0).sum()),
            ),
        )
        .reset_index()
    )
    result = grouped.merge(
        source_counts,
        on=["node_count", "configuration_id", "edge_budget"],
        validate="one_to_one",
    )
    result["strict_metrics_authoritative"] = True
    result["schema_version"] = UNIFIED_LIBRARY_SCHEMA_VERSION
    return result.sort_values(
        ["node_count", "configuration_id", "edge_budget"], kind="stable"
    ).reset_index(drop=True)


def _configuration(value: str) -> OODAConfiguration:
    parts = tuple(int(part) for part in value.split(","))
    if len(parts) != 4:
        raise ValueError(f"Malformed configuration tuple: {value}")
    return OODAConfiguration(*parts)


def _feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        edges = tuple(tuple(edge) for edge in json.loads(str(row.canonical_edges_json)))
        values = compute_scalar_topology_features(
            _configuration(str(row.configuration_tuple)), edges
        )
        records.append(
            {
                "topology_id": str(row.topology_id),
                **{feature: float(values[feature]) for feature in RULE_FEATURES},
            }
        )
    return pd.DataFrame(records)


def _scale_rule_summary(
    archive: pd.DataFrame,
    expected: Mapping[str, str],
    node_count: int,
) -> pd.DataFrame:
    selected = archive.loc[archive["node_count"] == node_count].copy()
    if selected["canonical_edges_json"].isna().any():
        raise RuntimeError("Rule update requires explicit archived edges.")
    selected = selected.merge(_feature_frame(selected), on="topology_id", validate="one_to_one")
    keys = ["configuration_id", "edge_budget"]
    output: list[dict[str, object]] = []
    for feature in RULE_FEATURES:
        signals: list[float] = []
        for _, group in selected.groupby(keys, sort=True):
            if set(group["quality_layer"]) != {"pareto_core", "near_pareto"}:
                continue
            ranks = group[feature].rank(method="average", pct=True)
            core = ranks[group["quality_layer"] == "pareto_core"]
            near = ranks[group["quality_layer"] == "near_pareto"]
            raw = float(core.median() - near.median())
            direction = str(expected[feature])
            signal = raw if direction.startswith("higher") else -raw
            signals.append(signal)
        positive = sum(value > 0.0 for value in signals)
        negative = sum(value < 0.0 for value in signals)
        tied = sum(value == 0.0 for value in signals)
        informative = positive + negative
        nonzero_signals = [value for value in signals if value != 0.0]
        output.append(
            {
                "feature_name": feature,
                "node_count": node_count,
                "expected_direction": expected[feature],
                "eligible_condition_count": len(signals),
                "informative_condition_count": informative,
                "expected_direction_condition_count": positive,
                "non_supporting_condition_count": negative,
                "tied_condition_count": tied,
                "direction_support_fraction": (
                    float(positive / informative) if informative else np.nan
                ),
                "median_directional_percentile_contrast": (
                    float(np.median(nonzero_signals)) if nonzero_signals else np.nan
                ),
                "comparison_scope": "pareto_core_vs_near_within_best_found_archive",
                "rule_class": "empirical_rule",
            }
        )
    return pd.DataFrame(output)


def build_rule_update(root: Path, library: pd.DataFrame) -> pd.DataFrame:
    """Update ten normalized controls, retaining failures and conditionality."""

    prior = pd.read_csv(root / "results/tables/step54_feature_replication_summary.csv")
    expected = dict(zip(prior["feature_name"], prior["expected_direction"], strict=True))
    if set(expected) != set(RULE_FEATURES):
        raise RuntimeError("Frozen Step50 rule feature set changed.")
    details = pd.concat(
        (
            _scale_rule_summary(library, expected, 8),
            _scale_rule_summary(library, expected, 9),
        ),
        ignore_index=True,
    )
    pivot = details.pivot(index="feature_name", columns="node_count")
    rows: list[dict[str, object]] = []
    prior_by_feature = prior.set_index("feature_name")
    for feature in RULE_FEATURES:
        support8 = float(pivot.loc[feature, ("direction_support_fraction", 8)])
        support9 = float(pivot.loc[feature, ("direction_support_fraction", 9)])
        median8 = float(
            pivot.loc[feature, ("median_directional_percentile_contrast", 8)]
        )
        median9 = float(
            pivot.loc[feature, ("median_directional_percentile_contrast", 9)]
        )
        informative8 = int(pivot.loc[feature, ("informative_condition_count", 8)])
        informative9 = int(pivot.loc[feature, ("informative_condition_count", 9)])
        scale8_supports = informative8 > 0 and support8 > 0.5 and median8 > 0.0
        scale9_supports = informative9 > 0 and support9 > 0.5 and median9 > 0.0
        scale8_fails = informative8 > 0 and support8 < 0.5 and median8 < 0.0
        scale9_fails = informative9 > 0 and support9 < 0.5 and median9 < 0.0
        if scale8_supports and scale9_supports:
            status = "stable_empirical_across_8_9_archives"
        elif scale8_fails and scale9_fails:
            status = "failed_empirical_across_8_9_archives"
        else:
            status = "conditional_empirical_across_8_9_archives"
        old = prior_by_feature.loc[feature]
        rows.append(
            {
                "feature_name": feature,
                "expected_direction": expected[feature],
                "step54_replication_class": str(old["replication_class"]),
                "n8_eligible_condition_count": int(
                    pivot.loc[feature, ("eligible_condition_count", 8)]
                ),
                "n8_informative_condition_count": informative8,
                "n8_direction_support_fraction": support8,
                "n8_median_directional_percentile_contrast": median8,
                "n8_non_supporting_condition_count": int(
                    pivot.loc[feature, ("non_supporting_condition_count", 8)]
                ),
                "n8_tied_condition_count": int(
                    pivot.loc[feature, ("tied_condition_count", 8)]
                ),
                "n9_eligible_condition_count": int(
                    pivot.loc[feature, ("eligible_condition_count", 9)]
                ),
                "n9_informative_condition_count": informative9,
                "n9_direction_support_fraction": support9,
                "n9_median_directional_percentile_contrast": median9,
                "n9_non_supporting_condition_count": int(
                    pivot.loc[feature, ("non_supporting_condition_count", 9)]
                ),
                "n9_tied_condition_count": int(
                    pivot.loc[feature, ("tied_condition_count", 9)]
                ),
                "updated_status": status,
                "rule_class": "empirical_rule",
                "comparison_scope": "core_vs_near_in_budget_limited_best_found_archives",
                "universal_theorem_claim_allowed": False,
            }
        )
    return pd.DataFrame(rows)


def run_unified_library_materialization(project_root: str | Path) -> dict[str, object]:
    """Verify sources, materialize the 4--9 library, and seal its rule update."""

    root = Path(project_root).resolve()
    source_chain = {path: _verify_manifest(root, path) for path in SOURCE_MANIFESTS}
    library = build_unified_library(root)
    condition_index = _condition_index(root, library)
    rule_update = build_rule_update(root, library)

    library_path = root / UNIFIED_LIBRARY_RELATIVE_PATH
    index_path = root / UNIFIED_INDEX_RELATIVE_PATH
    library_csv = root / "results/tables/step55_unified_4_9_layered_topologies.csv"
    index_csv = root / "results/tables/step55_unified_4_9_condition_index.csv"
    rule_parquet = root / "results/tables/step55_cross_scale_rule_update_formal_v1.parquet"
    rule_csv = root / "results/tables/step55_cross_scale_rule_update_formal_v1.csv"
    for frame, path in (
        (library, library_path),
        (condition_index, index_path),
        (library, library_csv),
        (condition_index, index_csv),
        (rule_update, rule_parquet),
        (rule_update, rule_csv),
    ):
        _write_dataframe_atomic(frame, path)

    source_chain_after = {path: _verify_manifest(root, path) for path in SOURCE_MANIFESTS}
    if source_chain != source_chain_after:
        raise RuntimeError("Protected source chain changed during unified materialization.")

    scale_summary = (
        library.groupby(["node_count", "evidence_scope", "claim_scope"], sort=True)
        .agg(
            topology_count=("topology_id", "size"),
            condition_count=(
                "configuration_id",
                lambda values: int(
                    library.loc[values.index, ["configuration_id", "edge_budget"]]
                    .drop_duplicates()
                    .shape[0]
                ),
            ),
            pareto_core_count=("quality_layer", lambda values: int((values == "pareto_core").sum())),
            near_pareto_count=("quality_layer", lambda values: int((values == "near_pareto").sum())),
        )
        .reset_index()
        .to_dict("records")
    )
    audit_path = root / "results/logs/step55_unified_4_9_library_formal_v1_audit.json"
    manifest_path = root / "results/logs/step55_unified_4_9_library_formal_v1_manifest.json"
    audit = {
        "completion_status": "complete",
        "version": UNIFIED_LIBRARY_VERSION,
        "schema_version": UNIFIED_LIBRARY_SCHEMA_VERSION,
        "source_chain_before": source_chain,
        "source_chain_after": source_chain_after,
        "source_chain_unchanged": True,
        "scale_summary": scale_summary,
        "condition_count": len(condition_index),
        "topology_count": len(library),
        "formal_topology_identity_is_full_sha256": True,
        "strict_metrics_are_final_authority": True,
        "permanent_weighted_composite_score_used": False,
        "exact_scope_node_counts": [4, 5, 6, 7],
        "retrospective_scope_node_counts": [8],
        "prospective_scope_node_counts": [9],
        "global_pareto_claim_allowed_node_counts": [4, 5, 6, 7],
        "global_pareto_claim_forbidden_node_counts": [8, 9],
        "rule_update_scope": "core_vs_near_in_budget_limited_best_found_archives",
        "rule_update_is_universal_theorem": False,
        "cross_scope_numeric_quality_comparison_allowed": False,
    }
    write_json_atomic(audit_path, audit)
    artifacts = (
        "src/ooda_topology/cross_scale/__init__.py",
        "src/ooda_topology/cross_scale/unified_library.py",
        "src/ooda_topology/cross_scale/library_query.py",
        "scripts/materialize_step55_unified_library.py",
        "tests/test_cross_scale_unified_library.py",
        "tests/test_cross_scale_library_query.py",
        UNIFIED_LIBRARY_RELATIVE_PATH,
        UNIFIED_INDEX_RELATIVE_PATH,
        "results/tables/step55_unified_4_9_layered_topologies.csv",
        "results/tables/step55_unified_4_9_condition_index.csv",
        "results/tables/step55_cross_scale_rule_update_formal_v1.parquet",
        "results/tables/step55_cross_scale_rule_update_formal_v1.csv",
        "results/logs/step55_unified_4_9_library_formal_v1_0_0_rejected_audit.json",
        "results/logs/step55_unified_4_9_library_formal_v1_audit.json",
    )
    manifest = {
        "manifest_version": "1.0.0",
        "version": UNIFIED_LIBRARY_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": {path: sha256_file(root / path) for path in artifacts},
        "source_chain_unchanged": True,
        "evidence_scopes_flattened": False,
        "global_pareto_claim_forbidden_node_counts": [8, 9],
    }
    write_json_atomic(manifest_path, manifest)
    return {
        "version": UNIFIED_LIBRARY_VERSION,
        "topology_count": len(library),
        "condition_count": len(condition_index),
        "audit_path": str(audit_path),
        "manifest_path": str(manifest_path),
    }


__all__ = [
    "RULE_FEATURES",
    "SOURCE_MANIFESTS",
    "UNIFIED_INDEX_RELATIVE_PATH",
    "UNIFIED_LIBRARY_RELATIVE_PATH",
    "UNIFIED_LIBRARY_SCHEMA_VERSION",
    "UNIFIED_LIBRARY_VERSION",
    "build_rule_update",
    "build_unified_library",
    "run_unified_library_materialization",
]
