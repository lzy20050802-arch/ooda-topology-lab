"""Leakage-safe, column-pruned access to the sealed Step57 datasets."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Final, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ooda_topology.cross_scale.step57_training_data_v2 import (
    assert_eleven_node_holdout_locked,
)


DATA_ADAPTER_VERSION: Final[str] = "step58-predictor-v2-data-1.0.0"

BASELINE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "node_count",
    "observe_fraction",
    "orient_fraction",
    "decide_fraction",
    "act_fraction",
    "edge_budget_per_follower",
    "edge_density_allowed",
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

# Target-free, scale-normalized, interpretable extensions. Exact duplicates such as
# inverse 2-norm versus singular-minimum are not both retained here.
EXTENDED_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "node_count",
    "observe_fraction",
    "orient_fraction",
    "decide_fraction",
    "act_fraction",
    "edge_budget_per_follower",
    "edge_density_allowed",
    "same_layer_edge_share",
    "adjacent_forward_edge_share",
    "skip_forward_edge_share",
    "mean_forward_layer_jump",
    "grounded_dynamics_edge_share",
    "reciprocated_edge_share",
    "root_outgoing_edge_share",
    "root_direct_follower_fraction",
    "follower_in_degree_mean",
    "follower_in_degree_std",
    "follower_in_degree_gini",
    "follower_out_degree_mean",
    "follower_out_degree_std",
    "follower_out_degree_gini",
    "follower_indegree_at_least_2_fraction",
    "root_distance_mean_normalized",
    "root_distance_max_normalized",
    "edge_disjoint_root_path_min",
    "edge_disjoint_root_path_mean",
    "dominated_by_nonroot_fraction",
    "largest_follower_scc_fraction",
    "directed_average_clustering",
    "grounded_trace_per_follower",
    "grounded_log_abs_determinant",
    "grounded_eigen_real_min",
    "grounded_eigen_real_max",
    "grounded_singular_min",
    "grounded_singular_max",
    "grounded_condition_number_2",
    "grounded_symmetric_part_eigen_min",
    "grounded_offdiagonal_frobenius_per_sqrt_follower",
    "grounded_henrici_departure_normalized",
    "grounded_inverse_frobenius_per_sqrt_follower",
    "grounded_row_diagonal_dominance_min",
)

TARGET_COLUMNS: Final[tuple[str, ...]] = (
    "target_robustness_loss",
    "target_log_settling",
    "target_log_energy",
)

METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "node_count",
    "configuration_id",
    "configuration_tuple",
    "edge_budget",
    "canonical_edges_json",
    "quality_layer",
    "is_high_quality_target",
    "is_configuration_pareto",
    "primary_regression_eligible",
    "dataset_role",
    "population_weight",
)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_step57_paths(root: Path) -> tuple[Path, Path, dict[str, object]]:
    manifest_path = root / "results/logs/step57_v2_training_data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    paths = (
        root
        / "data/topology_library/step57_v2_training_data_v1/primary_exact_4_7.parquet",
        root
        / "data/topology_library/step57_v2_training_data_v1/auxiliary_strict_8_9.parquet",
    )
    artifacts = dict(manifest.get("artifacts", {}))
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if artifacts.get(relative) != _sha256_file(path):
            raise RuntimeError(f"Protected Step57 artifact hash mismatch: {relative}")
    assert_eleven_node_holdout_locked(root)
    return paths[0], paths[1], manifest


def _read_columns(path: Path, feature_names: Iterable[str]) -> pd.DataFrame:
    columns = tuple(dict.fromkeys((*METADATA_COLUMNS, *TARGET_COLUMNS, *feature_names)))
    available = set(pq.ParquetFile(path).schema.names)
    required = set((*TARGET_COLUMNS, *feature_names))
    missing_required = sorted(required - available)
    if missing_required:
        raise RuntimeError(f"Required Predictor v2 columns are absent: {missing_required}")
    frame = pd.read_parquet(path, columns=[name for name in columns if name in available])
    if "is_configuration_pareto" not in frame:
        frame["is_configuration_pareto"] = frame["quality_layer"].eq("pareto_core")
    else:
        layer_core = frame["quality_layer"].eq("pareto_core")
        frame["is_configuration_pareto"] = (
            frame["is_configuration_pareto"].fillna(layer_core).astype(bool)
        )
    layer_high_quality = frame["quality_layer"].isin(
        ("pareto_core", "near_pareto", "near_pareto_5pct")
    )
    frame["is_high_quality_target"] = (
        frame["is_high_quality_target"].fillna(layer_high_quality).astype(bool)
    )
    if frame["topology_id"].duplicated().any():
        raise RuntimeError(f"Duplicate topology identity in {path.name}.")
    if not set(frame["node_count"].astype(int)).isdisjoint({11}):
        raise RuntimeError("Eleven-node holdout leakage detected.")
    numeric = frame.loc[:, [*TARGET_COLUMNS, *feature_names]].to_numpy(float)
    if not bool(np.isfinite(numeric).all()):
        raise RuntimeError(f"Non-finite Predictor v2 matrix in {path.name}.")
    return frame


def load_step57_frames(
    project_root: str | Path,
    *,
    feature_names: tuple[str, ...] = EXTENDED_FEATURE_NAMES,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Load only required columns and mechanically enforce data roles."""

    root = Path(project_root).resolve()
    primary_path, auxiliary_path, manifest = _verified_step57_paths(root)
    primary = _read_columns(primary_path, feature_names)
    auxiliary = _read_columns(auxiliary_path, feature_names)
    if set(primary["node_count"].astype(int)) != {4, 5, 6, 7}:
        raise RuntimeError("PRIMARY_EXACT scale coverage changed.")
    if set(auxiliary["node_count"].astype(int)) != {8, 9}:
        raise RuntimeError("AUXILIARY_STRICT scale coverage changed.")
    if not bool(primary["primary_regression_eligible"].all()):
        raise RuntimeError("Primary regression eligibility changed.")
    if bool(auxiliary["primary_regression_eligible"].any()):
        raise RuntimeError("Auxiliary rows became primary-fit eligible.")
    return primary, auxiliary, {
        "adapter_version": DATA_ADAPTER_VERSION,
        "step57_manifest_artifact_count": int(manifest["artifact_count"]),
        "primary_rows": len(primary),
        "auxiliary_rows": len(auxiliary),
        "eleven_node_truth_accessed": False,
    }


def scale_balanced_population_weights(frame: pd.DataFrame) -> np.ndarray:
    """Keep sampling and scale balancing separate, then normalize total weight."""

    population = frame["population_weight"].fillna(1.0).to_numpy(float)
    if not bool(np.isfinite(population).all()) or bool((population <= 0.0).any()):
        raise RuntimeError("Population weights must be finite and positive.")
    node_counts = frame["node_count"].to_numpy(int)
    weights = np.zeros(len(frame), dtype=np.float64)
    scales = tuple(sorted(set(int(value) for value in node_counts)))
    for scale in scales:
        mask = node_counts == scale
        weights[mask] = population[mask] / population[mask].sum()
    weights *= len(weights) / weights.sum()
    return weights


__all__ = [
    "BASELINE_FEATURE_NAMES",
    "DATA_ADAPTER_VERSION",
    "EXTENDED_FEATURE_NAMES",
    "TARGET_COLUMNS",
    "load_step57_frames",
    "scale_balanced_population_weights",
]
