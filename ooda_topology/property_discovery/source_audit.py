"""Read-only audit of the sealed 4--7-node libraries for property discovery."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Mapping

from ooda_topology.property_discovery.protocol import (
    DISCOVERY_NODE_COUNTS,
    HOLDOUT_NODE_COUNTS,
    PropertyDiscoveryProtocol,
    write_property_discovery_protocol,
)


PROPERTY_DISCOVERY_SOURCE_AUDIT_VERSION: Final[str] = (
    "property-discovery-source-audit-1.0.0"
)

COMMON_MASTER_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "topology_id",
        "configuration_id",
        "edge_count",
        "single_edge_survive_count",
        "single_edge_survival_total",
        "settling_time_math_eps_0_02",
        "worst_case_error_energy",
        "is_config_pareto",
        "is_node_size_global_pareto",
        "metrics_complete",
        "pareto_complete",
    }
)

COMMON_EDGE_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "topology_id",
        "source_node",
        "target_node",
        "is_root_incoming",
        "participates_in_grounded_dynamics",
    }
)


@dataclass(frozen=True, slots=True)
class SealedNodeExpectation:
    """Expected sealed result counts for one node size."""

    node_count: int
    configuration_count: int
    topology_count: int
    edge_record_count: int
    configuration_pareto_count: int
    global_pareto_count: int


SEALED_NODE_EXPECTATIONS: Final[dict[int, SealedNodeExpectation]] = {
    4: SealedNodeExpectation(4, 1, 21, 85, 7, 7),
    5: SealedNodeExpectation(5, 4, 1_809, 12_015, 67, 34),
    6: SealedNodeExpectation(6, 10, 216_959, 2_147_940, 324, 99),
    7: SealedNodeExpectation(7, 20, 49_757_347, 693_438_469, 1_236, 229),
}


@dataclass(frozen=True, slots=True)
class LibrarySourceInventory:
    """Normalized metadata for one sealed topology-library source."""

    node_count: int
    split_role: str
    layout: str
    library_root: str
    topology_master_path: str
    topology_edges_path: str
    metadata_path: str
    metadata_sha256: str
    topology_count: int
    edge_record_count: int
    configuration_count: int
    configuration_pareto_count: int
    global_pareto_count: int
    topology_id_physical_type: str
    master_column_count: int
    edge_column_count: int
    metrics_complete: bool
    pareto_complete: bool
    schema_complete: bool
    count_contract_complete: bool


@dataclass(frozen=True, slots=True)
class PropertyDiscoverySourceAuditResult:
    """Paths and counts produced by the read-only source audit."""

    audit_version: str
    inventory_csv: Path
    audit_json: Path
    protocol_json: Path
    source_count: int
    discovery_source_count: int
    holdout_source_count: int
    all_sources_passed: bool


def _require_pyarrow() -> tuple[object, object]:
    try:
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - local dependency contract
        raise RuntimeError(
            "PyArrow is required for the property-discovery source audit."
        ) from exc
    return ds, pq


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(text: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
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
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return _atomic_write_text(text, destination)


def _atomic_write_csv(rows: list[dict[str, object]], destination: Path) -> Path:
    if not rows:
        raise ValueError("The source inventory must contain at least one row.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    fieldnames = list(rows[0])
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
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


def detect_library_layout(library_root: str | Path) -> tuple[str, Path, Path]:
    """Detect the single-file 4--6 layout or scalable seven-node layout."""

    root = Path(library_root)
    single_master = root / "topology_master.parquet"
    single_edges = root / "topology_edges.parquet"
    partitioned_master = root / "topology_master"
    partitioned_edges = root / "topology_edges"

    if single_master.is_file() and single_edges.is_file():
        return "single_file_parquet_v1", single_master, single_edges
    if partitioned_master.is_dir() and partitioned_edges.is_dir():
        return "partitioned_parquet_v1", partitioned_master, partitioned_edges
    raise FileNotFoundError(
        f"No supported topology-library layout was found under {root}."
    )


def _read_schema(path: Path, layout: str) -> object:
    ds, pq = _require_pyarrow()
    if layout == "single_file_parquet_v1":
        return pq.read_schema(path)
    return ds.dataset(path, format="parquet").schema


def _topology_id_type(schema: object) -> str:
    field = schema.field("topology_id")
    return str(field.type)


def _count_single_file_labels(master_path: Path) -> tuple[int, int, bool, bool]:
    _, pq = _require_pyarrow()
    table = pq.read_table(
        master_path,
        columns=[
            "is_config_pareto",
            "is_node_size_global_pareto",
            "metrics_complete",
            "pareto_complete",
        ],
    )
    frame = table.to_pandas()
    return (
        int(frame["is_config_pareto"].fillna(False).astype(bool).sum()),
        int(frame["is_node_size_global_pareto"].fillna(False).astype(bool).sum()),
        bool(frame["metrics_complete"].astype(bool).all()),
        bool(frame["pareto_complete"].astype(bool).all()),
    )


def _single_file_metadata(
    library_root: Path,
    master_path: Path,
) -> tuple[Path, dict[str, object]]:
    manifest_path = library_root / "library_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    config_pareto, global_pareto, metrics_complete, pareto_complete = (
        _count_single_file_labels(master_path)
    )
    return manifest_path, {
        "topology_count": int(payload["topology_count"]),
        "edge_record_count": int(payload["edge_record_count"]),
        "configuration_count": int(payload["configuration_count"]),
        "configuration_pareto_count": config_pareto,
        "global_pareto_count": global_pareto,
        "metrics_complete": metrics_complete and bool(payload["metrics_complete"]),
        "pareto_complete": pareto_complete and bool(payload["pareto_complete"]),
    }


def _seven_node_metadata(project_root: Path) -> tuple[Path, dict[str, object]]:
    audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_formal_library_pareto.json"
    )
    if not audit_path.is_file():
        raise FileNotFoundError(audit_path)
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    return audit_path, {
        "topology_count": int(payload["topology_count"]),
        "edge_record_count": int(payload["edge_detail_row_count"]),
        "configuration_count": int(payload["configuration_count"]),
        "configuration_pareto_count": int(
            payload["configuration_pareto_topology_count"]
        ),
        "global_pareto_count": int(payload["global_pareto_topology_count"]),
        "metrics_complete": bool(payload["metrics_complete"]),
        "pareto_complete": bool(payload["pareto_complete"]),
    }


def inspect_library_source(
    project_root: str | Path,
    *,
    node_count: int,
    expectation: SealedNodeExpectation | None = None,
) -> LibrarySourceInventory:
    """Inspect one library using metadata and schemas without modifying it."""

    root = Path(project_root).resolve()
    expected = expectation or SEALED_NODE_EXPECTATIONS[node_count]
    library_root = root / "data" / "topology_library" / f"node_count={node_count}"
    layout, master_path, edge_path = detect_library_layout(library_root)
    master_schema = _read_schema(master_path, layout)
    edge_schema = _read_schema(edge_path, layout)
    master_names = frozenset(master_schema.names)
    edge_names = frozenset(edge_schema.names)
    schema_complete = (
        COMMON_MASTER_COLUMNS.issubset(master_names)
        and COMMON_EDGE_COLUMNS.issubset(edge_names)
    )

    if node_count == 7:
        metadata_path, metadata = _seven_node_metadata(root)
    else:
        metadata_path, metadata = _single_file_metadata(library_root, master_path)

    count_contract_complete = all(
        (
            int(metadata["topology_count"]) == expected.topology_count,
            int(metadata["edge_record_count"]) == expected.edge_record_count,
            int(metadata["configuration_count"]) == expected.configuration_count,
            int(metadata["configuration_pareto_count"])
            == expected.configuration_pareto_count,
            int(metadata["global_pareto_count"]) == expected.global_pareto_count,
        )
    )
    split_role = "discovery" if node_count in DISCOVERY_NODE_COUNTS else "holdout"

    return LibrarySourceInventory(
        node_count=node_count,
        split_role=split_role,
        layout=layout,
        library_root=str(library_root),
        topology_master_path=str(master_path),
        topology_edges_path=str(edge_path),
        metadata_path=str(metadata_path),
        metadata_sha256=_sha256_file(metadata_path),
        topology_count=int(metadata["topology_count"]),
        edge_record_count=int(metadata["edge_record_count"]),
        configuration_count=int(metadata["configuration_count"]),
        configuration_pareto_count=int(metadata["configuration_pareto_count"]),
        global_pareto_count=int(metadata["global_pareto_count"]),
        topology_id_physical_type=_topology_id_type(master_schema),
        master_column_count=len(master_schema.names),
        edge_column_count=len(edge_schema.names),
        metrics_complete=bool(metadata["metrics_complete"]),
        pareto_complete=bool(metadata["pareto_complete"]),
        schema_complete=schema_complete,
        count_contract_complete=count_contract_complete,
    )


def audit_property_discovery_sources(
    project_root: str | Path,
    *,
    artifact_root: str | Path | None = None,
    expectations: Mapping[int, SealedNodeExpectation] | None = None,
) -> PropertyDiscoverySourceAuditResult:
    """Audit 4--7 sources and write the frozen split contract."""

    project_path = Path(project_root).resolve()
    output_root = project_path if artifact_root is None else Path(artifact_root).resolve()
    resolved_expectations = dict(expectations or SEALED_NODE_EXPECTATIONS)

    inventories = [
        inspect_library_source(
            project_path,
            node_count=node_count,
            expectation=resolved_expectations[node_count],
        )
        for node_count in (*DISCOVERY_NODE_COUNTS, *HOLDOUT_NODE_COUNTS)
    ]
    all_sources_passed = all(
        item.schema_complete
        and item.count_contract_complete
        and item.metrics_complete
        and item.pareto_complete
        for item in inventories
    )
    if not all_sources_passed:
        raise RuntimeError("One or more sealed property-discovery sources failed audit.")

    protocol_path = write_property_discovery_protocol(
        output_root
        / "data"
        / "property_discovery"
        / "protocol"
        / "property_discovery_protocol.json",
        PropertyDiscoveryProtocol(),
    )
    inventory_rows = [asdict(item) for item in inventories]
    inventory_path = _atomic_write_csv(
        inventory_rows,
        output_root
        / "results"
        / "tables"
        / "property_discovery_source_inventory.csv",
    )
    audit_payload: dict[str, object] = {
        "audit_version": PROPERTY_DISCOVERY_SOURCE_AUDIT_VERSION,
        "completion_status": "complete",
        "discovery_node_counts": list(DISCOVERY_NODE_COUNTS),
        "holdout_node_counts": list(HOLDOUT_NODE_COUNTS),
        "holdout_labels_locked": True,
        "formal_libraries_read_only": True,
        "formal_libraries_modified": False,
        "source_count": len(inventories),
        "discovery_source_count": sum(
            item.split_role == "discovery" for item in inventories
        ),
        "holdout_source_count": sum(item.split_role == "holdout" for item in inventories),
        "all_sources_passed": all_sources_passed,
        "sealed_expectations": {
            str(key): asdict(value) for key, value in sorted(resolved_expectations.items())
        },
        "sources": inventory_rows,
        "protocol_path": str(protocol_path),
        "inventory_path": str(inventory_path),
        "research_boundary": (
            "Nodes 4--6 are the only property-discovery environments. Seven-node "
            "targets remain locked until a rule manifest is frozen."
        ),
    }
    audit_path = _atomic_write_json(
        audit_payload,
        output_root
        / "results"
        / "logs"
        / "property_discovery_source_audit.json",
    )
    return PropertyDiscoverySourceAuditResult(
        audit_version=PROPERTY_DISCOVERY_SOURCE_AUDIT_VERSION,
        inventory_csv=inventory_path,
        audit_json=audit_path,
        protocol_json=protocol_path,
        source_count=len(inventories),
        discovery_source_count=sum(
            item.split_role == "discovery" for item in inventories
        ),
        holdout_source_count=sum(item.split_role == "holdout" for item in inventories),
        all_sources_passed=all_sources_passed,
    )


__all__ = [
    "COMMON_EDGE_COLUMNS",
    "COMMON_MASTER_COLUMNS",
    "PROPERTY_DISCOVERY_SOURCE_AUDIT_VERSION",
    "SEALED_NODE_EXPECTATIONS",
    "LibrarySourceInventory",
    "PropertyDiscoverySourceAuditResult",
    "SealedNodeExpectation",
    "audit_property_discovery_sources",
    "detect_library_layout",
    "inspect_library_source",
]
