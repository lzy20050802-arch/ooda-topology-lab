"""Formal topology-library tables, exports, and integrity verification."""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from ooda_topology.core import (
    LAYER_ORDER,
    TOPOLOGY_IDENTITY_VERSION,
    OODAConfiguration,
    build_configuration_id,
    layer_of_node,
)
from ooda_topology.search import (
    CompleteConfigurationSearchResult,
    sha256_file,
    write_json_atomic,
)


TOPOLOGY_LIBRARY_SCHEMA_VERSION: Final[str] = "1.2.0"
EDGE_LIBRARY_SCHEMA_VERSION: Final[str] = "1.0.0"
LIBRARY_MANIFEST_VERSION: Final[str] = "1.1.0"


TOPOLOGY_MASTER_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "readable_id",
    "node_count",
    "configuration_id",
    "observe_count",
    "orient_count",
    "decide_count",
    "act_count",
    "root_node",
    "canonical_node_order_json",
    "edge_count",
    "allowed_edge_count",
    "edge_density",
    "equivalent_labeled_count",
    "labeled_occurrence_count",
    "first_candidate_rank",
    "source_partition_count",
    "canonical_bitstring",
    "single_edge_survive_count",
    "single_edge_survival_total",
    "single_edge_survival_rate",
    "effective_single_edge_survive_count",
    "effective_single_edge_survival_total",
    "effective_single_edge_survival_rate",
    "grounded_laplacian_stability_margin",
    "grounded_laplacian_condition_number",
    "lyapunov_min_eigenvalue",
    "lyapunov_residual_relative",
    "settling_time_math_eps_0_01",
    "settling_time_math_eps_0_02",
    "settling_time_math_eps_0_05",
    "settling_time_basis_eps_0_02",
    "settling_time_math_uncertainty_eps_0_01",
    "settling_time_math_uncertainty_eps_0_02",
    "settling_time_math_uncertainty_eps_0_05",
    "settling_time_basis_uncertainty_eps_0_02",
    "settling_time_tolerance",
    "worst_case_error_energy",
    "is_config_pareto",
    "is_node_size_global_pareto",
    "is_configuration_fastest",
    "is_node_size_main",
    "settling_metric_complete",
    "energy_metric_complete",
    "metrics_complete",
    "pareto_complete",
    "configuration_search_complete",
    "node_size_global_complete",
    "spatial_model_compatible",
    "metric_policy_version",
    "settling_time_policy_version",
    "pareto_policy_version",
    "spatial_policy_version",
    "topology_identity_version",
    "configuration_search_version",
    "topology_library_schema_version",
)


TOPOLOGY_EDGE_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "readable_id",
    "edge_index",
    "source_node",
    "target_node",
    "source_position",
    "target_position",
    "source_layer",
    "target_layer",
    "is_same_layer",
    "is_forward_cross_layer",
    "is_root_incoming",
    "participates_in_grounded_dynamics",
    "edge_role",
    "edge_library_schema_version",
)


@dataclass(frozen=True, slots=True)
class TopologyLibraryTables:
    """Formal topology-master and edge-detail tables."""

    topology_master: pd.DataFrame
    topology_edges: pd.DataFrame


@dataclass(frozen=True, slots=True)
class TopologyLibraryExport:
    """Files generated for one node-count topology-library partition."""

    output_directory: Path
    topology_master_parquet: Path
    topology_edges_parquet: Path
    topology_master_csv: Path
    topology_edges_csv: Path
    manifest_path: Path
    topology_count: int
    edge_record_count: int


def _cast_topology_master(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Apply stable topology-master column types."""

    string_columns = (
        "topology_id",
        "readable_id",
        "configuration_id",
        "root_node",
        "canonical_node_order_json",
        "canonical_bitstring",
        "metric_policy_version",
        "settling_time_policy_version",
        "pareto_policy_version",
        "spatial_policy_version",
        "topology_identity_version",
        "configuration_search_version",
        "topology_library_schema_version",
    )

    integer_columns = (
        "node_count",
        "observe_count",
        "orient_count",
        "decide_count",
        "act_count",
        "edge_count",
        "allowed_edge_count",
        "equivalent_labeled_count",
        "labeled_occurrence_count",
        "first_candidate_rank",
        "source_partition_count",
    )

    nullable_integer_columns = (
        "single_edge_survive_count",
        "single_edge_survival_total",
        "effective_single_edge_survive_count",
        "effective_single_edge_survival_total",
    )

    nullable_float_columns = (
        "single_edge_survival_rate",
        "effective_single_edge_survival_rate",
        "grounded_laplacian_stability_margin",
        "grounded_laplacian_condition_number",
        "lyapunov_min_eigenvalue",
        "lyapunov_residual_relative",
        "settling_time_math_eps_0_01",
        "settling_time_math_eps_0_02",
        "settling_time_math_eps_0_05",
        "settling_time_basis_eps_0_02",
        "settling_time_math_uncertainty_eps_0_01",
        "settling_time_math_uncertainty_eps_0_02",
        "settling_time_math_uncertainty_eps_0_05",
        "settling_time_basis_uncertainty_eps_0_02",
        "settling_time_tolerance",
        "worst_case_error_energy",
    )

    nullable_boolean_columns = (
        "is_config_pareto",
        "is_node_size_global_pareto",
        "is_configuration_fastest",
        "is_node_size_main",
    )

    boolean_columns = (
        "settling_metric_complete",
        "energy_metric_complete",
        "metrics_complete",
        "pareto_complete",
        "configuration_search_complete",
        "node_size_global_complete",
        "spatial_model_compatible",
    )

    for column in string_columns:
        dataframe[column] = dataframe[column].astype("string")

    for column in integer_columns:
        dataframe[column] = dataframe[column].astype("int64")

    for column in nullable_integer_columns:
        dataframe[column] = dataframe[column].astype("Int64")

    for column in nullable_float_columns:
        dataframe[column] = dataframe[column].astype("Float64")

    for column in nullable_boolean_columns:
        dataframe[column] = dataframe[column].astype("boolean")

    for column in boolean_columns:
        dataframe[column] = dataframe[column].astype("bool")

    dataframe["edge_density"] = dataframe["edge_density"].astype("float64")

    return dataframe


def _cast_topology_edges(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Apply stable edge-detail column types."""

    string_columns = (
        "topology_id",
        "readable_id",
        "source_node",
        "target_node",
        "source_layer",
        "target_layer",
        "edge_role",
        "edge_library_schema_version",
    )

    integer_columns = (
        "edge_index",
        "source_position",
        "target_position",
    )

    boolean_columns = (
        "is_same_layer",
        "is_forward_cross_layer",
        "is_root_incoming",
        "participates_in_grounded_dynamics",
    )

    for column in string_columns:
        dataframe[column] = dataframe[column].astype("string")

    for column in integer_columns:
        dataframe[column] = dataframe[column].astype("int64")

    for column in boolean_columns:
        dataframe[column] = dataframe[column].astype("bool")

    return dataframe


def build_configuration_library_tables(
    configuration: OODAConfiguration,
    result: CompleteConfigurationSearchResult,
    *,
    node_size_global_complete: bool = False,
) -> TopologyLibraryTables:
    """Build stable formal tables from one complete configuration search."""

    expected_configuration_id = build_configuration_id(configuration)

    if result.configuration_id != expected_configuration_id:
        raise ValueError(
            "The search result uses a different configuration ID."
        )

    if result.configuration_tuple != configuration.configuration_tuple:
        raise ValueError(
            "The search result uses a different OODA configuration."
        )

    if not isinstance(node_size_global_complete, bool):
        raise ValueError(
            "node_size_global_complete must be a boolean."
        )

    node_order = configuration.canonical_nodes
    node_position = {
        node: index
        for index, node in enumerate(node_order)
    }

    layer_position = {
        layer: index
        for index, layer in enumerate(LAYER_ORDER)
    }

    node_order_json = json.dumps(
        list(node_order),
        ensure_ascii=False,
        separators=(",", ":"),
    )

    topology_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []

    for record in result.records:
        topology_rows.append(
            {
                "topology_id": record.topology_id,
                "readable_id": record.readable_id,
                "node_count": record.node_count,
                "configuration_id": record.configuration_id,
                "observe_count": configuration.observe,
                "orient_count": configuration.orient,
                "decide_count": configuration.decide,
                "act_count": configuration.act,
                "root_node": configuration.root_node,
                "canonical_node_order_json": node_order_json,
                "edge_count": record.edge_count,
                "allowed_edge_count": result.allowed_edge_count,
                "edge_density": record.edge_count / result.allowed_edge_count,
                "equivalent_labeled_count": record.equivalent_labeled_count,
                "labeled_occurrence_count": record.labeled_occurrence_count,
                "first_candidate_rank": record.first_candidate_rank,
                "source_partition_count": record.source_partition_count,
                "canonical_bitstring": record.canonical_bitstring,
                "single_edge_survive_count": pd.NA,
                "single_edge_survival_total": pd.NA,
                "single_edge_survival_rate": pd.NA,
                "effective_single_edge_survive_count": pd.NA,
                "effective_single_edge_survival_total": pd.NA,
                "effective_single_edge_survival_rate": pd.NA,
                "grounded_laplacian_stability_margin": pd.NA,
                "grounded_laplacian_condition_number": pd.NA,
                "lyapunov_min_eigenvalue": pd.NA,
                "lyapunov_residual_relative": pd.NA,
                "settling_time_math_eps_0_01": pd.NA,
                "settling_time_math_eps_0_02": pd.NA,
                "settling_time_math_eps_0_05": pd.NA,
                "settling_time_basis_eps_0_02": pd.NA,
                "settling_time_math_uncertainty_eps_0_01": pd.NA,
                "settling_time_math_uncertainty_eps_0_02": pd.NA,
                "settling_time_math_uncertainty_eps_0_05": pd.NA,
                "settling_time_basis_uncertainty_eps_0_02": pd.NA,
                "settling_time_tolerance": pd.NA,
                "worst_case_error_energy": pd.NA,
                "is_config_pareto": pd.NA,
                "is_node_size_global_pareto": pd.NA,
                "is_configuration_fastest": pd.NA,
                "is_node_size_main": pd.NA,
                "settling_metric_complete": False,
                "energy_metric_complete": False,
                "metrics_complete": False,
                "pareto_complete": False,
                "configuration_search_complete": True,
                "node_size_global_complete": node_size_global_complete,
                "spatial_model_compatible": True,
                "metric_policy_version": pd.NA,
                "settling_time_policy_version": pd.NA,
                "pareto_policy_version": pd.NA,
                "spatial_policy_version": pd.NA,
                "topology_identity_version": TOPOLOGY_IDENTITY_VERSION,
                "configuration_search_version": (
                    result.configuration_search_version
                ),
                "topology_library_schema_version": (
                    TOPOLOGY_LIBRARY_SCHEMA_VERSION
                ),
            }
        )

        for edge_index, (source, target) in enumerate(
            record.canonical_edges,
            start=1,
        ):
            source_layer = layer_of_node(configuration, source)
            target_layer = layer_of_node(configuration, target)

            is_root_incoming = target == configuration.root_node
            is_same_layer = source_layer == target_layer
            is_forward_cross_layer = (
                layer_position[source_layer]
                < layer_position[target_layer]
            )

            if is_root_incoming:
                edge_role = "root_incoming"
            elif is_same_layer:
                edge_role = "same_layer"
            else:
                edge_role = "forward_cross_layer"

            edge_rows.append(
                {
                    "topology_id": record.topology_id,
                    "readable_id": record.readable_id,
                    "edge_index": edge_index,
                    "source_node": source,
                    "target_node": target,
                    "source_position": node_position[source],
                    "target_position": node_position[target],
                    "source_layer": source_layer,
                    "target_layer": target_layer,
                    "is_same_layer": is_same_layer,
                    "is_forward_cross_layer": is_forward_cross_layer,
                    "is_root_incoming": is_root_incoming,
                    "participates_in_grounded_dynamics": (
                        not is_root_incoming
                    ),
                    "edge_role": edge_role,
                    "edge_library_schema_version": (
                        EDGE_LIBRARY_SCHEMA_VERSION
                    ),
                }
            )

    topology_master = pd.DataFrame(
        topology_rows,
        columns=TOPOLOGY_MASTER_COLUMNS,
    )

    topology_edges = pd.DataFrame(
        edge_rows,
        columns=TOPOLOGY_EDGE_COLUMNS,
    )

    topology_master = _cast_topology_master(topology_master)
    topology_edges = _cast_topology_edges(topology_edges)

    tables = TopologyLibraryTables(
        topology_master=topology_master,
        topology_edges=topology_edges,
    )

    validate_topology_library_tables(tables)

    return tables


def validate_topology_library_tables(
    tables: TopologyLibraryTables,
) -> None:
    """Validate master-edge referential integrity and row conservation."""

    topology_master = tables.topology_master
    topology_edges = tables.topology_edges

    if tuple(topology_master.columns) != TOPOLOGY_MASTER_COLUMNS:
        raise ValueError(
            "The topology-master columns do not match the schema."
        )

    if tuple(topology_edges.columns) != TOPOLOGY_EDGE_COLUMNS:
        raise ValueError(
            "The topology-edge columns do not match the schema."
        )

    if topology_master.empty:
        raise ValueError(
            "The topology-master table cannot be empty."
        )

    if topology_master["topology_id"].duplicated().any():
        raise ValueError(
            "The topology-master table contains duplicate topology IDs."
        )

    if topology_master["readable_id"].duplicated().any():
        raise ValueError(
            "The topology-master table contains duplicate readable IDs."
        )

    if topology_edges.duplicated(
        subset=(
            "topology_id",
            "source_node",
            "target_node",
        )
    ).any():
        raise ValueError(
            "The topology-edge table contains duplicate directed edges."
        )

    master_topology_ids = set(
        topology_master["topology_id"].astype(str)
    )
    edge_topology_ids = set(
        topology_edges["topology_id"].astype(str)
    )

    if edge_topology_ids != master_topology_ids:
        raise ValueError(
            "Master and edge tables reference different topology sets."
        )

    expected_edge_counts = (
        topology_master
        .set_index("topology_id")["edge_count"]
        .astype("int64")
        .sort_index()
    )

    actual_edge_counts = (
        topology_edges
        .groupby("topology_id", sort=True)
        .size()
        .astype("int64")
        .sort_index()
    )

    actual_edge_counts.index = actual_edge_counts.index.astype("string")
    expected_edge_counts.index = expected_edge_counts.index.astype("string")

    if not actual_edge_counts.equals(expected_edge_counts):
        raise ValueError(
            "Edge-detail row counts do not match master edge_count."
        )

    for _, group in topology_edges.groupby(
        "topology_id",
        sort=False,
    ):
        expected_indices = list(range(1, len(group) + 1))

        if group["edge_index"].tolist() != expected_indices:
            raise ValueError(
                "Each topology must use consecutive edge indices."
            )


def _write_dataframe_atomic(
    dataframe: pd.DataFrame,
    destination: Path,
) -> Path:
    """Atomically write one Parquet or CSV table."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )

    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        if destination.suffix == ".parquet":
            dataframe.to_parquet(
                temporary_path,
                index=False,
                engine="pyarrow",
            )
        elif destination.suffix == ".csv":
            dataframe.to_csv(
                temporary_path,
                index=False,
                encoding="utf-8-sig",
                lineterminator="\n",
            )
        else:
            raise ValueError(
                f"Unsupported table format: {destination.suffix}."
            )

        os.replace(
            temporary_path,
            destination,
        )

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise

    return destination


def export_topology_library(
    tables: TopologyLibraryTables,
    output_directory: str | Path,
) -> TopologyLibraryExport:
    """Export formal Parquet/CSV tables and an integrity manifest."""

    validate_topology_library_tables(tables)

    output_path = Path(output_directory)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    topology_master_parquet = _write_dataframe_atomic(
        tables.topology_master,
        output_path / "topology_master.parquet",
    )

    topology_edges_parquet = _write_dataframe_atomic(
        tables.topology_edges,
        output_path / "topology_edges.parquet",
    )

    topology_master_csv = _write_dataframe_atomic(
        tables.topology_master,
        output_path / "topology_master.csv",
    )

    topology_edges_csv = _write_dataframe_atomic(
        tables.topology_edges,
        output_path / "topology_edges.csv",
    )

    node_counts = sorted(
        int(value)
        for value in tables.topology_master["node_count"].unique()
    )

    if len(node_counts) != 1:
        raise ValueError(
            "One topology-library export must contain exactly one node count."
        )

    configuration_ids = sorted(
        str(value)
        for value in tables.topology_master["configuration_id"].unique()
    )

    files = {
        "topology_master_parquet": {
            "path": topology_master_parquet.name,
            "sha256": sha256_file(topology_master_parquet),
            "row_count": len(tables.topology_master),
        },
        "topology_edges_parquet": {
            "path": topology_edges_parquet.name,
            "sha256": sha256_file(topology_edges_parquet),
            "row_count": len(tables.topology_edges),
        },
        "topology_master_csv": {
            "path": topology_master_csv.name,
            "sha256": sha256_file(topology_master_csv),
            "row_count": len(tables.topology_master),
        },
        "topology_edges_csv": {
            "path": topology_edges_csv.name,
            "sha256": sha256_file(topology_edges_csv),
            "row_count": len(tables.topology_edges),
        },
    }

    manifest = {
        "manifest_version": LIBRARY_MANIFEST_VERSION,
        "topology_library_schema_version": (
            TOPOLOGY_LIBRARY_SCHEMA_VERSION
        ),
        "edge_library_schema_version": EDGE_LIBRARY_SCHEMA_VERSION,
        "node_count": node_counts[0],
        "configuration_count": len(configuration_ids),
        "configuration_ids": configuration_ids,
        "configuration_id": (
            configuration_ids[0]
            if len(configuration_ids) == 1
            else None
        ),
        "configuration_search_complete": bool(
            tables.topology_master[
                "configuration_search_complete"
            ].all()
        ),
        "node_size_global_complete": bool(
            tables.topology_master[
                "node_size_global_complete"
            ].all()
        ),
        "metrics_complete": bool(
            tables.topology_master["metrics_complete"].all()
        ),
        "pareto_complete": bool(
            tables.topology_master["pareto_complete"].all()
        ),
        "topology_count": len(tables.topology_master),
        "edge_record_count": len(tables.topology_edges),
        "files": files,
    }

    manifest_path = write_json_atomic(
        output_path / "library_manifest.json",
        manifest,
    )

    return TopologyLibraryExport(
        output_directory=output_path,
        topology_master_parquet=topology_master_parquet,
        topology_edges_parquet=topology_edges_parquet,
        topology_master_csv=topology_master_csv,
        topology_edges_csv=topology_edges_csv,
        manifest_path=manifest_path,
        topology_count=len(tables.topology_master),
        edge_record_count=len(tables.topology_edges),
    )


def read_topology_library(
    output_directory: str | Path,
) -> TopologyLibraryTables:
    """Read and validate the formal Parquet topology library."""

    output_path = Path(output_directory)

    tables = TopologyLibraryTables(
        topology_master=pd.read_parquet(
            output_path / "topology_master.parquet",
            engine="pyarrow",
        ),
        topology_edges=pd.read_parquet(
            output_path / "topology_edges.parquet",
            engine="pyarrow",
        ),
    )

    validate_topology_library_tables(tables)

    return tables


def verify_topology_library_export(
    output_directory: str | Path,
) -> bool:
    """Verify manifest checksums, row counts, and table integrity."""

    output_path = Path(output_directory)
    manifest_path = output_path / "library_manifest.json"

    try:
        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file_handle:
            manifest = json.load(file_handle)

        if not isinstance(manifest, dict):
            return False

        if manifest.get("manifest_version") != LIBRARY_MANIFEST_VERSION:
            return False

        files = manifest.get("files")

        if not isinstance(files, dict):
            return False

        for file_record in files.values():
            if not isinstance(file_record, dict):
                return False

            relative_path = file_record.get("path")
            expected_sha256 = file_record.get("sha256")

            if (
                not isinstance(relative_path, str)
                or not isinstance(expected_sha256, str)
            ):
                return False

            file_path = output_path / relative_path

            if (
                not file_path.is_file()
                or sha256_file(file_path) != expected_sha256
            ):
                return False

        tables = read_topology_library(output_path)

        if len(tables.topology_master) != int(
            manifest["topology_count"]
        ):
            return False

        if len(tables.topology_edges) != int(
            manifest["edge_record_count"]
        ):
            return False

        configuration_ids = sorted(
            str(value)
            for value in tables.topology_master[
                "configuration_id"
            ].unique()
        )

        if configuration_ids != manifest.get("configuration_ids"):
            return False

        if bool(
            tables.topology_master["metrics_complete"].all()
        ) != bool(manifest.get("metrics_complete")):
            return False

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ):
        return False

    return True
