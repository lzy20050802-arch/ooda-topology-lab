"""Leakage-safe cross-scale screening of Step 42 property candidates.

Step 43 uses the sealed Step 41 exact matching and Step 42 target-free feature
language.  The statistical unit is one matched case topology: each case feature is
contrasted with the mean feature value of its exact matched ordinary controls.  This
avoids treating repeated controls or multiple controls per case as independent
replicates.

Seven-node holdout labels are never read.  The module screens properties only in the
4--6 discovery environments, controls false discovery rate, checks node-scale and
case-category direction stability, and groups redundant selected candidates.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Final, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ooda_topology.property_discovery.protocol import DISCOVERY_NODE_COUNTS


PROPERTY_SCREENING_VERSION: Final[str] = "property-screening-1.0.0"
PROPERTY_SCREENING_POLICY_VERSION: Final[str] = "property-screening-policy-1.0.0"

CASE_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "readable_id",
    "node_count",
    "configuration_id",
    "observe_count",
    "orient_count",
    "decide_count",
    "act_count",
    "case_category",
    "matched_control_count",
    "is_exactly_matched",
)
PAIR_COLUMNS: Final[tuple[str, ...]] = (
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
SCALAR_IDENTIFIER_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "readable_id",
    "node_count",
    "configuration_id",
)
MOTIF_COUNT_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "motif_id",
    "motif_size",
    "motif_count",
    "motif_opportunity_count",
    "motif_opportunity_density",
)
MOTIF_CATALOG_COLUMNS: Final[tuple[str, ...]] = (
    "motif_id",
    "motif_size",
    "canonical_signature",
    "node_labels_json",
    "edge_count",
    "has_root",
    "weakly_connected",
    "graph_support_count",
    "total_occurrence_count",
)


@dataclass(frozen=True, slots=True)
class PropertyScreeningPolicy:
    """Frozen selection and stability policy for Step 43."""

    policy_version: str = PROPERTY_SCREENING_POLICY_VERSION
    fdr_alpha: float = 0.05
    minimum_absolute_rank_biserial: float = 0.15
    minimum_sign_consistency: float = 0.60
    minimum_global_valid_cases: int = 10
    minimum_global_nonzero_contrasts: int = 5
    minimum_scale_valid_cases: int = 5
    minimum_scale_nonzero_contrasts: int = 3
    minimum_category_valid_cases: int = 10
    minimum_category_nonzero_contrasts: int = 3
    minimum_supporting_scales: int = 2
    minimum_supporting_categories: int = 2
    minimum_motif_graph_support: int = 10
    minimum_motif_possible_cases: int = 5
    zero_tolerance: float = 1.0e-12
    redundancy_absolute_spearman: float = 0.95
    maximum_correlation_candidates: int = 1000
    control_aggregation: str = "mean"
    scalar_fdr_family: str = "scalar"
    motif_fdr_family: str = "motif"

    def __post_init__(self) -> None:
        if self.policy_version != PROPERTY_SCREENING_POLICY_VERSION:
            raise ValueError("Unexpected property-screening policy version.")
        if not 0.0 < self.fdr_alpha < 1.0:
            raise ValueError("fdr_alpha must be in (0, 1).")
        if not 0.0 <= self.minimum_absolute_rank_biserial <= 1.0:
            raise ValueError("minimum_absolute_rank_biserial must be in [0, 1].")
        if not 0.5 <= self.minimum_sign_consistency <= 1.0:
            raise ValueError("minimum_sign_consistency must be in [0.5, 1].")
        integer_fields = (
            self.minimum_global_valid_cases,
            self.minimum_global_nonzero_contrasts,
            self.minimum_scale_valid_cases,
            self.minimum_scale_nonzero_contrasts,
            self.minimum_category_valid_cases,
            self.minimum_category_nonzero_contrasts,
            self.minimum_supporting_scales,
            self.minimum_supporting_categories,
            self.minimum_motif_graph_support,
            self.minimum_motif_possible_cases,
            self.maximum_correlation_candidates,
        )
        if any(type(value) is not int or value <= 0 for value in integer_fields):
            raise ValueError("All integer screening thresholds must be positive.")
        if self.zero_tolerance < 0.0:
            raise ValueError("zero_tolerance cannot be negative.")
        if not 0.0 <= self.redundancy_absolute_spearman <= 1.0:
            raise ValueError("redundancy_absolute_spearman must be in [0, 1].")
        if self.control_aggregation != "mean":
            raise ValueError("Step 43 freezes mean aggregation over exact controls.")

    def to_payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload.update(
            {
                "analysis_unit": "matched case topology",
                "case_contrast": (
                    "case feature minus the arithmetic mean over its exact matched "
                    "ordinary controls"
                ),
                "primary_effect": "paired rank-biserial correlation",
                "primary_test": "two-sided Wilcoxon signed-rank normal approximation",
                "multiple_testing": (
                    "Benjamini-Hochberg FDR applied separately to scalar and motif "
                    "candidate families"
                ),
                "scale_stability": (
                    "at least two eligible node scales support the pooled direction, "
                    "with no eligible opposing scale"
                ),
                "category_stability": (
                    "at least two eligible case categories support the pooled direction, "
                    "with no eligible opposing category"
                ),
                "strict_three_scale_tier": (
                    "all 4, 5, and 6 node environments are eligible and support the "
                    "same pooled direction"
                ),
                "seven_node_holdout_access": "forbidden",
            }
        )
        return payload


@dataclass(frozen=True, slots=True)
class PropertyScreeningResult:
    """Formal outputs and conservation counts for Step 43."""

    screening_version: str
    scalar_statistics_parquet: Path
    motif_statistics_parquet: Path
    node_scale_effects_parquet: Path
    case_category_effects_parquet: Path
    selected_candidates_parquet: Path
    redundancy_groups_parquet: Path
    policy_json: Path
    selected_candidates_csv: Path
    screening_summary_csv: Path
    unmatched_cases_csv: Path
    audit_json: Path
    manifest_json: Path
    matched_case_count: int
    unmatched_case_count: int
    scalar_candidate_count: int
    motif_candidate_count: int
    provisional_selected_count: int
    final_selected_count: int
    strict_three_scale_count: int

    def __post_init__(self) -> None:
        if self.screening_version != PROPERTY_SCREENING_VERSION:
            raise ValueError("Unexpected property-screening result version.")
        counts = (
            self.matched_case_count,
            self.unmatched_case_count,
            self.scalar_candidate_count,
            self.motif_candidate_count,
            self.provisional_selected_count,
            self.final_selected_count,
            self.strict_three_scale_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("Screening result counts cannot be negative.")
        if self.final_selected_count > self.provisional_selected_count:
            raise ValueError("Final selected count cannot exceed provisional count.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(text: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return destination


def _atomic_write_json(payload: Mapping[str, object], destination: Path) -> Path:
    return _atomic_write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        destination,
    )


def _atomic_write_csv(
    frame: pd.DataFrame,
    destination: Path,
    *,
    columns: Sequence[str] | None = None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    resolved_columns = list(frame.columns if columns is None else columns)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=resolved_columns)
            writer.writeheader()
            for row in frame.reindex(columns=resolved_columns).to_dict("records"):
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return destination


def _atomic_write_parquet(frame: pd.DataFrame, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".parquet.tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink(missing_ok=True)
    try:
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def _normalize_topology_id(value: object) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        resolved = bytes(value).hex()
    else:
        resolved = str(value)
    if len(resolved) != 64:
        raise ValueError("topology_id must be a complete SHA-256 digest.")
    return resolved


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _validate_manifest(path: Path) -> dict[str, object]:
    payload = _read_json(path)
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise RuntimeError(f"Manifest has no artifact mapping: {path}")
    failures: list[str] = []
    for raw_path, raw_digest in artifacts.items():
        artifact = Path(str(raw_path))
        if not artifact.is_file():
            failures.append(f"missing:{artifact}")
            continue
        actual = _sha256_file(artifact)
        if actual.lower() != str(raw_digest).lower():
            failures.append(f"hash:{artifact}")
    if failures:
        raise RuntimeError(
            "Upstream manifest validation failed: " + ", ".join(failures[:5])
        )
    return {
        "manifest_path": str(path),
        "manifest_sha256": _sha256_file(path),
        "artifact_count": len(artifacts),
        "all_hashes_valid": True,
    }


def _validate_upstream_contracts(project_root: Path) -> dict[str, object]:
    logs = project_root / "results" / "logs"
    step41_audit_path = logs / "property_discovery_matched_dataset_audit.json"
    step41_manifest_path = logs / "property_discovery_matched_dataset_manifest.json"
    step42_audit_path = logs / "property_candidate_extraction_audit.json"
    step42_manifest_path = logs / "property_candidate_extraction_manifest.json"

    step41 = _read_json(step41_audit_path)
    step42 = _read_json(step42_audit_path)
    step41_ok = (
        step41.get("completion_status") == "complete"
        and step41.get("holdout_labels_accessed") is False
        and step41.get("formal_libraries_modified") is False
    )
    step42_ok = (
        step42.get("completion_status") == "complete"
        and step42.get("property_candidate_extraction_complete") is True
        and step42.get("seven_node_holdout_labels_accessed") is False
        and step42.get("formal_target_columns_read") is False
        and step42.get("formal_libraries_modified") is False
        and step42.get("feature_label_leakage_check_passed") is True
    )
    if not step41_ok:
        raise RuntimeError("Step 41 matched cohort is not sealed and leakage-safe.")
    if not step42_ok:
        raise RuntimeError("Step 42 candidate library is not sealed and leakage-safe.")
    return {
        "step41_audit_path": str(step41_audit_path),
        "step41_audit_sha256": _sha256_file(step41_audit_path),
        "step41_manifest": _validate_manifest(step41_manifest_path),
        "step42_audit_path": str(step42_audit_path),
        "step42_audit_sha256": _sha256_file(step42_audit_path),
        "step42_manifest": _validate_manifest(step42_manifest_path),
    }


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Return deterministic Benjamini-Hochberg adjusted q-values."""

    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1:
        raise ValueError("p_values must be one-dimensional.")
    if values.size == 0:
        return np.asarray([], dtype=float)
    clipped = np.clip(np.where(np.isfinite(values), values, 1.0), 0.0, 1.0)
    order = np.argsort(clipped, kind="mergesort")
    ranked = clipped[order]
    adjusted = ranked * values.size / np.arange(1, values.size + 1, dtype=float)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def paired_rank_biserial(values: Sequence[float], *, zero_tolerance: float = 0.0) -> float:
    """Compute matched-pairs rank-biserial correlation in [-1, 1]."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    array = array[np.abs(array) > zero_tolerance]
    if array.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(array), method="average")
    positive = float(ranks[array > 0.0].sum())
    negative = float(ranks[array < 0.0].sum())
    denominator = positive + negative
    return 0.0 if denominator == 0.0 else (positive - negative) / denominator


def paired_effect_summary(
    values: Sequence[float],
    *,
    total_case_count: int | None = None,
    minimum_valid_cases: int = 1,
    minimum_nonzero_contrasts: int = 1,
    zero_tolerance: float = 1.0e-12,
) -> dict[str, object]:
    """Summarize one case-level matched contrast vector."""

    array = np.asarray(values, dtype=float)
    total = int(array.size if total_case_count is None else total_case_count)
    finite = array[np.isfinite(array)]
    nonzero = finite[np.abs(finite) > zero_tolerance]
    positive_count = int((nonzero > 0.0).sum())
    negative_count = int((nonzero < 0.0).sum())
    zero_count = int(finite.size - nonzero.size)
    sign_consistency = (
        max(positive_count, negative_count) / nonzero.size if nonzero.size else 0.0
    )
    rank_biserial = paired_rank_biserial(
        finite, zero_tolerance=zero_tolerance
    )
    direction = 1 if rank_biserial > 0.0 else -1 if rank_biserial < 0.0 else 0
    tested = (
        finite.size >= minimum_valid_cases
        and nonzero.size >= minimum_nonzero_contrasts
    )
    p_value = 1.0
    if tested:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = stats.wilcoxon(
                nonzero,
                zero_method="wilcox",
                correction=False,
                alternative="two-sided",
                method="approx",
            )
        p_value = float(result.pvalue) if np.isfinite(result.pvalue) else 1.0
    return {
        "case_count_total": total,
        "case_count_valid": int(finite.size),
        "case_coverage": float(finite.size / total) if total else 0.0,
        "nonzero_contrast_count": int(nonzero.size),
        "positive_contrast_count": positive_count,
        "negative_contrast_count": negative_count,
        "zero_contrast_count": zero_count,
        "mean_contrast": float(np.mean(finite)) if finite.size else math.nan,
        "median_contrast": float(np.median(finite)) if finite.size else math.nan,
        "mean_absolute_contrast": (
            float(np.mean(np.abs(finite))) if finite.size else math.nan
        ),
        "sign_consistency": float(sign_consistency),
        "rank_biserial": float(rank_biserial),
        "effect_direction": direction,
        "p_value": p_value,
        "statistically_tested": bool(tested),
    }


def aggregate_case_control_contrasts(
    feature_matrix: np.ndarray,
    *,
    topology_ids: Sequence[str],
    cases: pd.DataFrame,
    pairs: pd.DataFrame,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return case minus mean-control contrasts without pair pseudo-replication."""

    matrix = np.asarray(feature_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != len(topology_ids):
        raise ValueError("feature_matrix and topology_ids are inconsistent.")
    topology_index = {
        str(topology_id): position
        for position, topology_id in enumerate(topology_ids)
    }
    case_ids = cases["topology_id"].astype(str).tolist()
    case_index = {topology_id: position for position, topology_id in enumerate(case_ids)}
    try:
        case_rows = np.asarray(
            [topology_index[topology_id] for topology_id in case_ids], dtype=np.int64
        )
    except KeyError as error:
        raise ValueError(f"Case topology is missing from feature matrix: {error}") from error

    control_sums = np.zeros((len(case_ids), matrix.shape[1]), dtype=float)
    control_counts = np.zeros((len(case_ids), matrix.shape[1]), dtype=np.int32)
    pair_case_positions = np.asarray(
        [case_index[str(value)] for value in pairs["case_topology_id"]], dtype=np.int64
    )
    try:
        pair_control_rows = np.asarray(
            [topology_index[str(value)] for value in pairs["control_topology_id"]],
            dtype=np.int64,
        )
    except KeyError as error:
        raise ValueError(f"Control topology is missing from feature matrix: {error}") from error

    for start in range(0, len(pairs), chunk_size):
        stop = min(start + chunk_size, len(pairs))
        positions = pair_case_positions[start:stop]
        values = matrix[pair_control_rows[start:stop]]
        finite = np.isfinite(values)
        np.add.at(control_sums, positions, np.where(finite, values, 0.0))
        np.add.at(control_counts, positions, finite.astype(np.int32))

    control_means = np.full_like(control_sums, np.nan, dtype=float)
    np.divide(
        control_sums,
        control_counts,
        out=control_means,
        where=control_counts > 0,
    )
    case_values = matrix[case_rows]
    contrasts = case_values - control_means
    contrasts[~np.isfinite(case_values)] = np.nan
    return contrasts, case_values, control_means


def _bool_value(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _load_inputs(project_root: Path) -> dict[str, object]:
    matched_root = project_root / "data" / "property_discovery" / "matched_discovery_v1"
    candidate_root = (
        project_root / "data" / "property_discovery" / "property_candidates_v1"
    )
    paths = {
        "cases": matched_root / "discovery_cases.parquet",
        "pairs": matched_root / "matched_pairs.parquet",
        "scalar": candidate_root / "topology_scalar_features.parquet",
        "motif_counts": candidate_root / "colored_motif_counts.parquet",
        "motif_catalog": candidate_root / "colored_motif_catalog.parquet",
        "registry": candidate_root / "scalar_feature_registry.csv",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    cases = pd.read_parquet(paths["cases"], columns=list(CASE_COLUMNS))
    pairs = pd.read_parquet(paths["pairs"], columns=list(PAIR_COLUMNS))
    scalar = pd.read_parquet(paths["scalar"])
    motif_counts = pd.read_parquet(
        paths["motif_counts"], columns=list(MOTIF_COUNT_COLUMNS)
    )
    motif_catalog = pd.read_parquet(
        paths["motif_catalog"], columns=list(MOTIF_CATALOG_COLUMNS)
    )
    registry = pd.read_csv(paths["registry"], encoding="utf-8-sig")

    _require_columns(cases, CASE_COLUMNS, "Step 41 discovery cases")
    _require_columns(pairs, PAIR_COLUMNS, "Step 41 matched pairs")
    _require_columns(scalar, SCALAR_IDENTIFIER_COLUMNS, "Step 42 scalar features")
    _require_columns(motif_counts, MOTIF_COUNT_COLUMNS, "Step 42 motif counts")
    _require_columns(motif_catalog, MOTIF_CATALOG_COLUMNS, "Step 42 motif catalog")
    _require_columns(
        registry,
        (
            "feature_name",
            "family",
            "analysis_access",
            "objective_equivalence_risk",
        ),
        "Step 42 feature registry",
    )

    for frame, columns in (
        (cases, ("topology_id",)),
        (pairs, ("case_topology_id", "control_topology_id")),
        (scalar, ("topology_id",)),
        (motif_counts, ("topology_id",)),
    ):
        for column in columns:
            frame[column] = frame[column].map(_normalize_topology_id)

    if not pairs[
        [
            "exact_node_count_match",
            "exact_configuration_match",
            "exact_edge_count_match",
        ]
    ].astype(bool).all(axis=None):
        raise RuntimeError("Step 43 requires exact Step 41 matched pairs.")
    if pairs["pair_id"].duplicated().any():
        raise RuntimeError("Matched pair identifiers must be unique.")
    if cases["topology_id"].duplicated().any():
        raise RuntimeError("Discovery case identifiers must be unique.")
    if scalar["topology_id"].duplicated().any():
        raise RuntimeError("Scalar feature topology identifiers must be unique.")
    if motif_catalog["motif_id"].duplicated().any():
        raise RuntimeError("Motif catalog identifiers must be unique.")

    matched_ids = set(pairs["case_topology_id"].astype(str))
    matched_cases = cases.loc[cases["topology_id"].isin(matched_ids)].copy()
    unmatched_cases = cases.loc[~cases["topology_id"].isin(matched_ids)].copy()
    matched_cases = matched_cases.sort_values(
        ["node_count", "configuration_id", "case_category", "topology_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    if matched_cases.empty:
        raise RuntimeError("Step 43 requires at least one exactly matched case.")
    if set(matched_cases["node_count"].astype(int)) != set(DISCOVERY_NODE_COUNTS):
        raise RuntimeError("Step 43 requires matched discovery cases from nodes 4, 5, and 6.")
    if set(pairs["case_topology_id"]) != set(matched_cases["topology_id"]):
        raise RuntimeError("Pair-to-case coverage is incomplete.")

    topology_ids = sorted(
        set(pairs["case_topology_id"].astype(str))
        | set(pairs["control_topology_id"].astype(str))
    )
    scalar = scalar.set_index("topology_id", drop=False).reindex(topology_ids)
    if scalar["topology_id"].isna().any():
        raise RuntimeError("Step 42 scalar features do not cover the Step 41 pairs.")
    scalar = scalar.reset_index(drop=True)

    source_hashes = {str(path): _sha256_file(path) for path in paths.values()}
    return {
        "paths": paths,
        "source_hashes": source_hashes,
        "cases": matched_cases,
        "unmatched_cases": unmatched_cases,
        "pairs": pairs,
        "scalar": scalar,
        "motif_counts": motif_counts,
        "motif_catalog": motif_catalog,
        "registry": registry,
        "topology_ids": topology_ids,
    }


def _build_scalar_matrix(
    scalar: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    feature_names = registry["feature_name"].astype(str).tolist()
    missing = [name for name in feature_names if name not in scalar]
    if missing:
        raise RuntimeError("Scalar feature registry mismatch: " + ", ".join(missing[:5]))
    matrix = scalar[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    metadata = registry.copy()
    metadata["candidate_id"] = "scalar::" + metadata["feature_name"].astype(str)
    metadata["candidate_type"] = "scalar"
    metadata["eligible_by_registry"] = (
        metadata["analysis_access"].astype(str).eq("general_property_discovery")
        & ~metadata["objective_equivalence_risk"].map(_bool_value)
    )
    return matrix, feature_names, metadata


def _build_motif_matrix(
    topology_ids: Sequence[str],
    motif_counts: pd.DataFrame,
    motif_catalog: pd.DataFrame,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    motif_ids = motif_catalog["motif_id"].astype(str).tolist()
    topology_index = {topology_id: position for position, topology_id in enumerate(topology_ids)}
    motif_index = {motif_id: position for position, motif_id in enumerate(motif_ids)}
    matrix = np.zeros((len(topology_ids), len(motif_ids)), dtype=float)
    for row in motif_counts.itertuples(index=False):
        topology_id = str(row.topology_id)
        motif_id = str(row.motif_id)
        if topology_id not in topology_index or motif_id not in motif_index:
            continue
        matrix[topology_index[topology_id], motif_index[motif_id]] = float(
            row.motif_opportunity_density
        )
    metadata = motif_catalog.copy()
    metadata["feature_name"] = metadata["motif_id"].astype(str)
    metadata["family"] = "ooda_colored_motif"
    metadata["analysis_access"] = "general_property_discovery"
    metadata["objective_equivalence_risk"] = False
    metadata["candidate_id"] = "motif::" + metadata["motif_id"].astype(str)
    metadata["candidate_type"] = "motif"
    metadata["eligible_by_registry"] = True
    return matrix, motif_ids, metadata


def _role_capacity(case: object) -> dict[str, int]:
    return {
        "ROOT": 1,
        "OBS_FOLLOWER": int(case.observe_count) - 1,
        "ORI": int(case.orient_count),
        "DEC": int(case.decide_count),
        "ACT": int(case.act_count),
    }


def _motif_possible_mask(cases: pd.DataFrame, catalog: pd.DataFrame) -> np.ndarray:
    label_requirements: list[Counter[str]] = []
    for raw in catalog["node_labels_json"].astype(str):
        labels = json.loads(raw)
        if not isinstance(labels, list):
            raise ValueError("Motif node_labels_json must encode a list.")
        label_requirements.append(Counter(str(value) for value in labels))
    possible = np.zeros((len(cases), len(catalog)), dtype=bool)
    for case_position, case in enumerate(cases.itertuples(index=False)):
        capacity = _role_capacity(case)
        possible[case_position] = np.asarray(
            [
                all(capacity.get(label, 0) >= count for label, count in required.items())
                for required in label_requirements
            ],
            dtype=bool,
        )
    return possible


def _feature_statistics(
    contrasts: np.ndarray,
    metadata: pd.DataFrame,
    cases: pd.DataFrame,
    *,
    policy: PropertyScreeningPolicy,
    candidate_type: str,
    case_values: np.ndarray | None = None,
    control_means: np.ndarray | None = None,
    motif_possible: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    scale_rows: list[dict[str, object]] = []
    category_rows: list[dict[str, object]] = []
    node_values = cases["node_count"].astype(int).to_numpy()
    category_values = cases["case_category"].astype(str).to_numpy()
    category_order = sorted(set(category_values))

    for column_position, meta in enumerate(metadata.to_dict("records")):
        values = contrasts[:, column_position]
        global_summary = paired_effect_summary(
            values,
            total_case_count=len(cases),
            minimum_valid_cases=policy.minimum_global_valid_cases,
            minimum_nonzero_contrasts=policy.minimum_global_nonzero_contrasts,
            zero_tolerance=policy.zero_tolerance,
        )
        row = {
            **meta,
            **global_summary,
            "candidate_type": candidate_type,
            "fdr_family": candidate_type,
            "motif_possible_case_count": (
                int(motif_possible[:, column_position].sum())
                if motif_possible is not None
                else len(cases)
            ),
            "case_nonzero_feature_support": (
                int(
                    (
                        np.isfinite(case_values[:, column_position])
                        & (np.abs(case_values[:, column_position]) > policy.zero_tolerance)
                    ).sum()
                )
                if case_values is not None
                else 0
            ),
            "control_nonzero_feature_support": (
                int(
                    (
                        np.isfinite(control_means[:, column_position])
                        & (
                            np.abs(control_means[:, column_position])
                            > policy.zero_tolerance
                        )
                    ).sum()
                )
                if control_means is not None
                else 0
            ),
        }
        graph_support = int(meta.get("graph_support_count", len(cases)))
        pretest_reasons: list[str] = []
        if not bool(meta.get("eligible_by_registry", True)):
            pretest_reasons.append("registry_excluded")
        if candidate_type == "motif":
            if graph_support < policy.minimum_motif_graph_support:
                pretest_reasons.append("insufficient_motif_graph_support")
            if row["motif_possible_case_count"] < policy.minimum_motif_possible_cases:
                pretest_reasons.append("insufficient_motif_possible_cases")
        if not bool(global_summary["statistically_tested"]):
            pretest_reasons.append("insufficient_valid_or_nonzero_contrasts")
        row["pretest_eligible"] = not pretest_reasons
        row["pretest_exclusion_reason"] = ";".join(pretest_reasons)
        rows.append(row)

        for node_count in DISCOVERY_NODE_COUNTS:
            mask = node_values == node_count
            summary = paired_effect_summary(
                values[mask],
                total_case_count=int(mask.sum()),
                minimum_valid_cases=policy.minimum_scale_valid_cases,
                minimum_nonzero_contrasts=policy.minimum_scale_nonzero_contrasts,
                zero_tolerance=policy.zero_tolerance,
            )
            scale_rows.append(
                {
                    "candidate_id": meta["candidate_id"],
                    "candidate_type": candidate_type,
                    "feature_name": meta["feature_name"],
                    "node_count": node_count,
                    **summary,
                }
            )
        for category in category_order:
            mask = category_values == category
            summary = paired_effect_summary(
                values[mask],
                total_case_count=int(mask.sum()),
                minimum_valid_cases=policy.minimum_category_valid_cases,
                minimum_nonzero_contrasts=policy.minimum_category_nonzero_contrasts,
                zero_tolerance=policy.zero_tolerance,
            )
            category_rows.append(
                {
                    "candidate_id": meta["candidate_id"],
                    "candidate_type": candidate_type,
                    "feature_name": meta["feature_name"],
                    "case_category": category,
                    **summary,
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(scale_rows), pd.DataFrame(category_rows)


def _apply_fdr(frame: pd.DataFrame, policy: PropertyScreeningPolicy) -> pd.DataFrame:
    result = frame.copy()
    result["q_value"] = 1.0
    eligible = result["pretest_eligible"].astype(bool)
    if eligible.any():
        result.loc[eligible, "q_value"] = benjamini_hochberg(
            result.loc[eligible, "p_value"].astype(float).to_numpy()
        )
    result["fdr_significant"] = eligible & (result["q_value"] <= policy.fdr_alpha)
    return result


def _stability_columns(
    statistics: pd.DataFrame,
    scale_effects: pd.DataFrame,
    category_effects: pd.DataFrame,
    policy: PropertyScreeningPolicy,
) -> pd.DataFrame:
    result = statistics.copy()
    scale_groups = {
        candidate_id: group for candidate_id, group in scale_effects.groupby("candidate_id")
    }
    category_groups = {
        candidate_id: group
        for candidate_id, group in category_effects.groupby("candidate_id")
    }
    stability_rows: list[dict[str, object]] = []
    for row in result.itertuples(index=False):
        candidate_id = str(row.candidate_id)
        pooled_direction = int(row.effect_direction)
        scales = scale_groups[candidate_id]
        eligible_scales = scales.loc[scales["statistically_tested"].astype(bool)]
        supporting_scales = eligible_scales.loc[
            eligible_scales["effect_direction"].astype(int) == pooled_direction
        ]
        opposing_scales = eligible_scales.loc[
            (eligible_scales["effect_direction"].astype(int) != 0)
            & (eligible_scales["effect_direction"].astype(int) != pooled_direction)
        ]
        categories = category_groups[candidate_id]
        eligible_categories = categories.loc[
            categories["statistically_tested"].astype(bool)
        ]
        supporting_categories = eligible_categories.loc[
            eligible_categories["effect_direction"].astype(int) == pooled_direction
        ]
        opposing_categories = eligible_categories.loc[
            (eligible_categories["effect_direction"].astype(int) != 0)
            & (eligible_categories["effect_direction"].astype(int) != pooled_direction)
        ]
        strict_three_scale = (
            pooled_direction != 0
            and len(eligible_scales) == len(DISCOVERY_NODE_COUNTS)
            and len(supporting_scales) == len(DISCOVERY_NODE_COUNTS)
            and opposing_scales.empty
        )
        scale_supported = (
            pooled_direction != 0
            and len(supporting_scales) >= policy.minimum_supporting_scales
            and opposing_scales.empty
        )
        category_supported = (
            pooled_direction != 0
            and len(supporting_categories) >= policy.minimum_supporting_categories
            and opposing_categories.empty
        )
        provisional = (
            bool(row.pretest_eligible)
            and bool(row.fdr_significant)
            and abs(float(row.rank_biserial))
            >= policy.minimum_absolute_rank_biserial
            and float(row.sign_consistency) >= policy.minimum_sign_consistency
            and scale_supported
            and category_supported
        )
        if provisional and strict_three_scale:
            tier = "strict_three_scale"
        elif provisional:
            tier = "supported_two_or_more_scales"
        else:
            tier = "not_selected"
        reasons: list[str] = []
        if not bool(row.pretest_eligible):
            reasons.append(str(row.pretest_exclusion_reason) or "pretest_ineligible")
        if not bool(row.fdr_significant):
            reasons.append("fdr_not_significant")
        if abs(float(row.rank_biserial)) < policy.minimum_absolute_rank_biserial:
            reasons.append("effect_below_threshold")
        if float(row.sign_consistency) < policy.minimum_sign_consistency:
            reasons.append("sign_consistency_below_threshold")
        if not scale_supported:
            reasons.append("cross_scale_stability_failed")
        if not category_supported:
            reasons.append("case_category_stability_failed")
        stability_rows.append(
            {
                "candidate_id": candidate_id,
                "eligible_scale_count": len(eligible_scales),
                "supporting_scale_count": len(supporting_scales),
                "opposing_scale_count": len(opposing_scales),
                "scale_direction_consistency": (
                    len(supporting_scales) / len(eligible_scales)
                    if len(eligible_scales)
                    else 0.0
                ),
                "eligible_category_count": len(eligible_categories),
                "supporting_category_count": len(supporting_categories),
                "opposing_category_count": len(opposing_categories),
                "category_direction_consistency": (
                    len(supporting_categories) / len(eligible_categories)
                    if len(eligible_categories)
                    else 0.0
                ),
                "strict_three_scale": strict_three_scale,
                "provisional_selected": provisional,
                "stability_tier": tier,
                "selection_failure_reason": ";".join(dict.fromkeys(reasons)),
            }
        )
    return result.merge(pd.DataFrame(stability_rows), on="candidate_id", how="left")


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _contrast_signature(values: np.ndarray) -> str:
    normalized = np.where(np.isfinite(values), np.round(values, 12), 9.87654321e307)
    return hashlib.sha256(normalized.astype("<f8", copy=False).tobytes()).hexdigest()


def _assign_redundancy(
    statistics: pd.DataFrame,
    contrast_lookup: Mapping[str, np.ndarray],
    policy: PropertyScreeningPolicy,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    result = statistics.copy()
    selected = result.loc[result["provisional_selected"].astype(bool)].copy()
    result["redundancy_group_id"] = pd.NA
    result["redundancy_group_size"] = 0
    result["is_redundancy_representative"] = False
    result["selected_for_rule_freezing"] = False
    if selected.empty:
        empty = pd.DataFrame(
            columns=[
                "redundancy_group_id",
                "candidate_id",
                "representative_candidate_id",
                "group_size",
                "grouping_basis",
            ]
        )
        return result, empty, True

    candidate_ids = selected["candidate_id"].astype(str).tolist()
    union_find = _UnionFind(len(candidate_ids))
    signatures: dict[str, int] = {}
    for position, candidate_id in enumerate(candidate_ids):
        signature = _contrast_signature(contrast_lookup[candidate_id])
        if signature in signatures:
            union_find.union(position, signatures[signature])
        else:
            signatures[signature] = position

    correlation_complete = len(candidate_ids) <= policy.maximum_correlation_candidates
    if correlation_complete and len(candidate_ids) > 1:
        contrast_frame = pd.DataFrame(
            {candidate_id: contrast_lookup[candidate_id] for candidate_id in candidate_ids}
        )
        correlation = contrast_frame.corr(method="spearman", min_periods=3).abs()
        values = correlation.to_numpy(float)
        for left in range(len(candidate_ids)):
            for right in range(left + 1, len(candidate_ids)):
                if (
                    np.isfinite(values[left, right])
                    and values[left, right] >= policy.redundancy_absolute_spearman
                ):
                    union_find.union(left, right)

    groups: dict[int, list[str]] = {}
    for position, candidate_id in enumerate(candidate_ids):
        groups.setdefault(union_find.find(position), []).append(candidate_id)

    group_rows: list[dict[str, object]] = []
    stat_index = result.set_index("candidate_id")
    for members in groups.values():
        ordered = sorted(
            members,
            key=lambda candidate_id: (
                float(stat_index.loc[candidate_id, "q_value"]),
                -abs(float(stat_index.loc[candidate_id, "rank_biserial"])),
                candidate_id,
            ),
        )
        representative = ordered[0]
        group_payload = "\x1f".join(sorted(members))
        group_id = "RG_" + hashlib.sha256(group_payload.encode("utf-8")).hexdigest()
        basis = "exact_or_spearman" if correlation_complete else "exact_signature_only"
        for candidate_id in members:
            group_rows.append(
                {
                    "redundancy_group_id": group_id,
                    "candidate_id": candidate_id,
                    "representative_candidate_id": representative,
                    "group_size": len(members),
                    "grouping_basis": basis,
                }
            )
            mask = result["candidate_id"].astype(str).eq(candidate_id)
            result.loc[mask, "redundancy_group_id"] = group_id
            result.loc[mask, "redundancy_group_size"] = len(members)
            result.loc[mask, "is_redundancy_representative"] = (
                candidate_id == representative
            )
            result.loc[mask, "selected_for_rule_freezing"] = (
                candidate_id == representative
            )
    return result, pd.DataFrame(group_rows), correlation_complete


def _summary_table(
    scalar: pd.DataFrame,
    motifs: pd.DataFrame,
    combined: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for candidate_type, frame in (("scalar", scalar), ("motif", motifs)):
        rows.append(
            {
                "summary_level": "candidate_type",
                "summary_value": candidate_type,
                "candidate_count": len(frame),
                "pretest_eligible_count": int(frame["pretest_eligible"].sum()),
                "fdr_significant_count": int(frame["fdr_significant"].sum()),
                "provisional_selected_count": int(frame["provisional_selected"].sum()),
                "final_selected_count": int(frame["selected_for_rule_freezing"].sum()),
                "strict_three_scale_count": int(frame["strict_three_scale"].sum()),
            }
        )
    for family, frame in combined.groupby("family", dropna=False, sort=True):
        rows.append(
            {
                "summary_level": "feature_family",
                "summary_value": str(family),
                "candidate_count": len(frame),
                "pretest_eligible_count": int(frame["pretest_eligible"].sum()),
                "fdr_significant_count": int(frame["fdr_significant"].sum()),
                "provisional_selected_count": int(frame["provisional_selected"].sum()),
                "final_selected_count": int(frame["selected_for_rule_freezing"].sum()),
                "strict_three_scale_count": int(frame["strict_three_scale"].sum()),
            }
        )
    return pd.DataFrame(rows)


def screen_property_candidates(
    project_root: Path | str,
    *,
    artifact_root: Path | str | None = None,
    policy: PropertyScreeningPolicy | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> PropertyScreeningResult:
    """Run Step 43 on sealed 4--6 matched cases without seven-node access."""

    project_path = Path(project_root).resolve()
    output_root = project_path if artifact_root is None else Path(artifact_root).resolve()
    resolved_policy = policy or PropertyScreeningPolicy()
    upstream = _validate_upstream_contracts(project_path)
    loaded = _load_inputs(project_path)
    source_hashes_before = dict(loaded["source_hashes"])
    cases = loaded["cases"]
    pairs = loaded["pairs"]
    topology_ids = loaded["topology_ids"]

    scalar_matrix, scalar_names, scalar_metadata = _build_scalar_matrix(
        loaded["scalar"], loaded["registry"]
    )
    scalar_contrasts, scalar_case_values, scalar_control_means = (
        aggregate_case_control_contrasts(
            scalar_matrix,
            topology_ids=topology_ids,
            cases=cases,
            pairs=pairs,
        )
    )
    if progress_callback is not None:
        progress_callback(
            f"[property screening] scalar contrasts complete: "
            f"cases={len(cases)} features={len(scalar_names)}"
        )
    scalar_stats, scalar_scales, scalar_categories = _feature_statistics(
        scalar_contrasts,
        scalar_metadata,
        cases,
        policy=resolved_policy,
        candidate_type="scalar",
        case_values=scalar_case_values,
        control_means=scalar_control_means,
    )
    scalar_stats = _apply_fdr(scalar_stats, resolved_policy)
    scalar_stats = _stability_columns(
        scalar_stats, scalar_scales, scalar_categories, resolved_policy
    )

    motif_matrix, motif_ids, motif_metadata = _build_motif_matrix(
        topology_ids, loaded["motif_counts"], loaded["motif_catalog"]
    )
    motif_contrasts, motif_case_values, motif_control_means = (
        aggregate_case_control_contrasts(
            motif_matrix,
            topology_ids=topology_ids,
            cases=cases,
            pairs=pairs,
        )
    )
    motif_possible = _motif_possible_mask(cases, loaded["motif_catalog"])
    motif_contrasts[~motif_possible] = np.nan
    motif_case_values[~motif_possible] = np.nan
    motif_control_means[~motif_possible] = np.nan
    if progress_callback is not None:
        progress_callback(
            f"[property screening] motif contrasts complete: "
            f"cases={len(cases)} motifs={len(motif_ids)}"
        )
    motif_stats, motif_scales, motif_categories = _feature_statistics(
        motif_contrasts,
        motif_metadata,
        cases,
        policy=resolved_policy,
        candidate_type="motif",
        case_values=motif_case_values,
        control_means=motif_control_means,
        motif_possible=motif_possible,
    )
    motif_stats = _apply_fdr(motif_stats, resolved_policy)
    motif_stats = _stability_columns(
        motif_stats, motif_scales, motif_categories, resolved_policy
    )

    combined = pd.concat([scalar_stats, motif_stats], ignore_index=True, sort=False)
    contrast_lookup = {
        **{
            str(candidate_id): scalar_contrasts[:, position]
            for position, candidate_id in enumerate(scalar_metadata["candidate_id"])
        },
        **{
            str(candidate_id): motif_contrasts[:, position]
            for position, candidate_id in enumerate(motif_metadata["candidate_id"])
        },
    }
    combined, redundancy, correlation_complete = _assign_redundancy(
        combined, contrast_lookup, resolved_policy
    )
    scalar_stats = combined.loc[combined["candidate_type"] == "scalar"].copy()
    motif_stats = combined.loc[combined["candidate_type"] == "motif"].copy()
    selected = combined.loc[combined["selected_for_rule_freezing"].astype(bool)].copy()
    selected = selected.sort_values(
        ["stability_tier", "q_value", "candidate_type", "candidate_id"],
        ascending=[True, True, True, True],
        kind="mergesort",
    )
    scale_effects = pd.concat([scalar_scales, motif_scales], ignore_index=True)
    category_effects = pd.concat(
        [scalar_categories, motif_categories], ignore_index=True
    )
    summary = _summary_table(scalar_stats, motif_stats, combined)

    data_root = output_root / "data" / "property_discovery" / "property_screening_v1"
    tables_root = output_root / "results" / "tables"
    logs_root = output_root / "results" / "logs"
    scalar_path = _atomic_write_parquet(
        scalar_stats.sort_values("candidate_id", kind="mergesort"),
        data_root / "scalar_property_statistics.parquet",
    )
    motif_path = _atomic_write_parquet(
        motif_stats.sort_values("candidate_id", kind="mergesort"),
        data_root / "motif_property_statistics.parquet",
    )
    scale_path = _atomic_write_parquet(
        scale_effects.sort_values(
            ["candidate_type", "candidate_id", "node_count"], kind="mergesort"
        ),
        data_root / "node_scale_effects.parquet",
    )
    category_path = _atomic_write_parquet(
        category_effects.sort_values(
            ["candidate_type", "candidate_id", "case_category"], kind="mergesort"
        ),
        data_root / "case_category_effects.parquet",
    )
    selected_path = _atomic_write_parquet(
        selected, data_root / "selected_property_candidates.parquet"
    )
    redundancy_path = _atomic_write_parquet(
        redundancy,
        data_root / "property_redundancy_groups.parquet",
    )
    policy_path = _atomic_write_json(
        resolved_policy.to_payload(), data_root / "property_screening_policy.json"
    )
    selected_csv_path = _atomic_write_csv(
        selected,
        tables_root / "selected_property_candidates.csv",
    )
    summary_path = _atomic_write_csv(
        summary,
        tables_root / "property_screening_summary.csv",
    )
    unmatched_path = _atomic_write_csv(
        loaded["unmatched_cases"],
        tables_root / "property_screening_unmatched_cases.csv",
    )

    source_paths = loaded["paths"]
    source_hashes_after = {
        str(path): _sha256_file(path) for path in source_paths.values()
    }
    source_artifacts_modified = source_hashes_before != source_hashes_after
    if source_artifacts_modified:
        raise RuntimeError("A sealed Step 41 or Step 42 source artifact changed.")

    outputs = [
        scalar_path,
        motif_path,
        scale_path,
        category_path,
        selected_path,
        redundancy_path,
        policy_path,
        selected_csv_path,
        summary_path,
        unmatched_path,
    ]
    output_hashes = {str(path): _sha256_file(path) for path in outputs}
    provisional_count = int(combined["provisional_selected"].sum())
    final_count = int(combined["selected_for_rule_freezing"].sum())
    strict_count = int(
        (
            combined["selected_for_rule_freezing"].astype(bool)
            & combined["strict_three_scale"].astype(bool)
        ).sum()
    )
    audit_payload: dict[str, object] = {
        "screening_version": PROPERTY_SCREENING_VERSION,
        "policy_version": PROPERTY_SCREENING_POLICY_VERSION,
        "completion_status": "complete",
        "property_discovery_started": True,
        "property_selection_started": True,
        "seven_node_holdout_evaluation_started": False,
        "seven_node_holdout_labels_accessed": False,
        "formal_target_columns_read": False,
        "discovery_case_labels_accessed": True,
        "analysis_unit": "matched case topology",
        "control_aggregation": resolved_policy.control_aggregation,
        "discovery_node_counts": list(DISCOVERY_NODE_COUNTS),
        "matched_case_count": len(cases),
        "unmatched_case_count": len(loaded["unmatched_cases"]),
        "matched_pair_count": len(pairs),
        "scalar_candidate_count": len(scalar_stats),
        "motif_candidate_count": len(motif_stats),
        "pretest_eligible_count": int(combined["pretest_eligible"].sum()),
        "fdr_significant_count": int(combined["fdr_significant"].sum()),
        "provisional_selected_count": provisional_count,
        "final_selected_count": final_count,
        "strict_three_scale_count": strict_count,
        "redundancy_group_count": int(
            redundancy["redundancy_group_id"].nunique() if not redundancy.empty else 0
        ),
        "correlation_redundancy_complete": correlation_complete,
        "upstream_contracts": upstream,
        "source_artifact_sha256_before": source_hashes_before,
        "source_artifact_sha256_after": source_hashes_after,
        "source_artifacts_modified": source_artifacts_modified,
        "formal_libraries_modified": False,
        "outputs": output_hashes,
        "property_screening_complete": True,
        "research_boundary": (
            "Step 43 selects and groups properties only in the sealed 4--6 discovery "
            "environments. It does not inspect, tune against, or evaluate seven-node "
            "holdout truth. Selected properties remain hypotheses until frozen and "
            "tested once on the seven-node holdout."
        ),
    }
    audit_path = _atomic_write_json(
        audit_payload, logs_root / "property_screening_audit.json"
    )
    manifest_payload = {
        "manifest_version": "property-screening-manifest-1.0.0",
        "screening_version": PROPERTY_SCREENING_VERSION,
        "artifact_count": len(outputs) + 1,
        "artifacts": {
            **output_hashes,
            str(audit_path): _sha256_file(audit_path),
        },
        "seven_node_holdout_labels_accessed": False,
        "formal_libraries_modified": False,
    }
    manifest_path = _atomic_write_json(
        manifest_payload, logs_root / "property_screening_manifest.json"
    )

    return PropertyScreeningResult(
        screening_version=PROPERTY_SCREENING_VERSION,
        scalar_statistics_parquet=scalar_path,
        motif_statistics_parquet=motif_path,
        node_scale_effects_parquet=scale_path,
        case_category_effects_parquet=category_path,
        selected_candidates_parquet=selected_path,
        redundancy_groups_parquet=redundancy_path,
        policy_json=policy_path,
        selected_candidates_csv=selected_csv_path,
        screening_summary_csv=summary_path,
        unmatched_cases_csv=unmatched_path,
        audit_json=audit_path,
        manifest_json=manifest_path,
        matched_case_count=len(cases),
        unmatched_case_count=len(loaded["unmatched_cases"]),
        scalar_candidate_count=len(scalar_stats),
        motif_candidate_count=len(motif_stats),
        provisional_selected_count=provisional_count,
        final_selected_count=final_count,
        strict_three_scale_count=strict_count,
    )


__all__ = [
    "PROPERTY_SCREENING_POLICY_VERSION",
    "PROPERTY_SCREENING_VERSION",
    "PropertyScreeningPolicy",
    "PropertyScreeningResult",
    "aggregate_case_control_contrasts",
    "benjamini_hochberg",
    "paired_effect_summary",
    "paired_rank_biserial",
    "screen_property_candidates",
]
