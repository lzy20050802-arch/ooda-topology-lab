"""Safe partition-result persistence and exact cross-partition merging."""

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from ooda_topology.core import Edge
from ooda_topology.search.audit import (
    PartitionAuditManifest,
    build_initial_partition_audit,
    complete_partition_audit,
    validate_partition_audit_set,
    write_partition_audit,
)
from ooda_topology.search.combinations import CombinationPartition
from ooda_topology.search.scanner import (
    CanonicalCandidateRecord,
    PartitionScanResult,
)


@dataclass(frozen=True, slots=True)
class PersistedPartitionScan:
    """Paths and audit information for one safely persisted partition."""

    records_path: Path
    audit_path: Path
    audit: PartitionAuditManifest


@dataclass(frozen=True, slots=True)
class MergedCanonicalCandidateRecord:
    """One canonical topology after merging every search partition."""

    configuration_id: str
    node_count: int
    configuration_tuple: tuple[int, int, int, int]
    edge_count: int
    topology_id: str
    canonical_edges: tuple[Edge, ...]
    canonical_bitstring: str
    equivalent_labeled_count: int
    first_candidate_rank: int
    labeled_occurrence_count: int
    source_partition_count: int

    def __post_init__(self) -> None:
        """Reject inconsistent merged topology records."""

        if not self.configuration_id:
            raise ValueError(
                "configuration_id must be a non-empty string."
            )

        if type(self.node_count) is not int or self.node_count < 4:
            raise ValueError(
                "node_count must be an integer greater than or equal to 4."
            )

        if (
            len(self.configuration_tuple) != 4
            or any(
                type(value) is not int or value <= 0
                for value in self.configuration_tuple
            )
        ):
            raise ValueError(
                "configuration_tuple must contain four positive integers."
            )

        if sum(self.configuration_tuple) != self.node_count:
            raise ValueError(
                "configuration_tuple must sum to node_count."
            )

        if type(self.edge_count) is not int or self.edge_count < 0:
            raise ValueError(
                "edge_count must be a non-negative integer."
            )

        if len(self.canonical_edges) != self.edge_count:
            raise ValueError(
                "canonical_edges length must equal edge_count."
            )

        if len(self.topology_id) != 64:
            raise ValueError(
                "topology_id must be a complete SHA-256 digest."
            )

        try:
            int(self.topology_id, 16)
        except ValueError as error:
            raise ValueError(
                "topology_id must be hexadecimal."
            ) from error

        positive_integer_fields = {
            "equivalent_labeled_count": self.equivalent_labeled_count,
            "labeled_occurrence_count": self.labeled_occurrence_count,
            "source_partition_count": self.source_partition_count,
        }

        for field_name, value in positive_integer_fields.items():
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer."
                )

        if (
            type(self.first_candidate_rank) is not int
            or self.first_candidate_rank < 0
        ):
            raise ValueError(
                "first_candidate_rank must be a non-negative integer."
            )

    def to_dict(self) -> dict[str, object]:
        """Convert the merged record to stable JSON-compatible data."""

        return {
            "configuration_id": self.configuration_id,
            "node_count": self.node_count,
            "configuration_tuple": list(
                self.configuration_tuple
            ),
            "edge_count": self.edge_count,
            "topology_id": self.topology_id,
            "canonical_edges": [
                [source, target]
                for source, target in self.canonical_edges
            ],
            "canonical_bitstring": self.canonical_bitstring,
            "equivalent_labeled_count": (
                self.equivalent_labeled_count
            ),
            "first_candidate_rank": self.first_candidate_rank,
            "labeled_occurrence_count": (
                self.labeled_occurrence_count
            ),
            "source_partition_count": (
                self.source_partition_count
            ),
        }


@dataclass(frozen=True, slots=True)
class FixedEdgeMergeResult:
    """Complete merged result for one configuration and edge count."""

    configuration_id: str
    node_count: int
    configuration_tuple: tuple[int, int, int, int]
    edge_count: int
    allowed_edge_count: int
    total_candidate_count: int
    processed_count: int
    root_reachable_count: int
    root_unreachable_count: int
    unique_canonical_count: int
    global_isomorphic_duplicate_count: int
    records: tuple[MergedCanonicalCandidateRecord, ...]

    def __post_init__(self) -> None:
        """Verify complete-search and isomorphism-orbit invariants."""

        non_negative_fields = {
            "allowed_edge_count": self.allowed_edge_count,
            "total_candidate_count": self.total_candidate_count,
            "processed_count": self.processed_count,
            "root_reachable_count": self.root_reachable_count,
            "root_unreachable_count": self.root_unreachable_count,
            "unique_canonical_count": self.unique_canonical_count,
            "global_isomorphic_duplicate_count": (
                self.global_isomorphic_duplicate_count
            ),
        }

        for field_name, value in non_negative_fields.items():
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )

        if self.processed_count != self.total_candidate_count:
            raise ValueError(
                "A merged complete search must process every candidate."
            )

        if (
            self.root_reachable_count
            + self.root_unreachable_count
            != self.processed_count
        ):
            raise ValueError(
                "Reachability counts must reproduce processed_count."
            )

        if self.unique_canonical_count != len(self.records):
            raise ValueError(
                "unique_canonical_count must equal the record count."
            )

        if (
            self.global_isomorphic_duplicate_count
            != self.root_reachable_count
            - self.unique_canonical_count
        ):
            raise ValueError(
                "The global isomorphic duplicate count is inconsistent."
            )

        if (
            sum(
                record.labeled_occurrence_count
                for record in self.records
            )
            != self.root_reachable_count
        ):
            raise ValueError(
                "Merged occurrence counts must reproduce all reachable "
                "labeled candidates."
            )

        topology_ids = [
            record.topology_id
            for record in self.records
        ]

        if len(topology_ids) != len(set(topology_ids)):
            raise ValueError(
                "Merged records cannot contain duplicate topology IDs."
            )

        for record in self.records:
            if record.configuration_id != self.configuration_id:
                raise ValueError(
                    "Merged record configuration_id is inconsistent."
                )

            if record.edge_count != self.edge_count:
                raise ValueError(
                    "Merged record edge_count is inconsistent."
                )

            if (
                record.labeled_occurrence_count
                != record.equivalent_labeled_count
            ):
                raise ValueError(
                    "Isomorphism-orbit conservation failed for topology "
                    f"{record.topology_id}."
                )

    def to_summary_dict(self) -> dict[str, object]:
        """Convert merged statistics to stable JSON-compatible data."""

        return {
            "configuration_id": self.configuration_id,
            "node_count": self.node_count,
            "configuration_tuple": list(
                self.configuration_tuple
            ),
            "edge_count": self.edge_count,
            "allowed_edge_count": self.allowed_edge_count,
            "total_candidate_count": self.total_candidate_count,
            "processed_count": self.processed_count,
            "root_reachable_count": self.root_reachable_count,
            "root_unreachable_count": self.root_unreachable_count,
            "unique_canonical_count": self.unique_canonical_count,
            "global_isomorphic_duplicate_count": (
                self.global_isomorphic_duplicate_count
            ),
        }


def _candidate_record_from_dict(
    payload: Mapping[str, object],
) -> CanonicalCandidateRecord:
    """Restore and validate one canonical candidate record."""

    configuration_tuple_raw = payload["configuration_tuple"]
    canonical_edges_raw = payload["canonical_edges"]

    if not isinstance(configuration_tuple_raw, list):
        raise ValueError(
            "configuration_tuple must be a JSON array."
        )

    if not isinstance(canonical_edges_raw, list):
        raise ValueError(
            "canonical_edges must be a JSON array."
        )

    canonical_edges: list[Edge] = []

    for raw_edge in canonical_edges_raw:
        if (
            not isinstance(raw_edge, list)
            or len(raw_edge) != 2
            or not all(
                isinstance(endpoint, str)
                for endpoint in raw_edge
            )
        ):
            raise ValueError(
                "Every canonical edge must contain two node-name strings."
            )

        canonical_edges.append(
            (raw_edge[0], raw_edge[1])
        )

    return CanonicalCandidateRecord(
        partition_id=str(payload["partition_id"]),
        configuration_id=str(payload["configuration_id"]),
        node_count=int(payload["node_count"]),
        configuration_tuple=tuple(
            int(value)
            for value in configuration_tuple_raw
        ),
        edge_count=int(payload["edge_count"]),
        topology_id=str(payload["topology_id"]),
        canonical_edges=tuple(canonical_edges),
        canonical_bitstring=str(
            payload["canonical_bitstring"]
        ),
        equivalent_labeled_count=int(
            payload["equivalent_labeled_count"]
        ),
        first_candidate_rank=int(
            payload["first_candidate_rank"]
        ),
        labeled_occurrence_count=int(
            payload["labeled_occurrence_count"]
        ),
    )


def _write_json_lines_atomic(
    path: str | Path,
    records: Iterable[Mapping[str, object]],
) -> Path:
    """Atomically write compact UTF-8 JSON Lines."""

    destination = Path(path)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )

        temporary_path = Path(temporary_name)

        with os.fdopen(
            file_descriptor,
            "w",
            encoding="utf-8",
            newline="\n",
        ) as file_handle:
            for record in records:
                serialized = json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )

                file_handle.write(serialized)
                file_handle.write("\n")

            file_handle.flush()
            os.fsync(file_handle.fileno())

        os.replace(
            temporary_path,
            destination,
        )

    except Exception:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

        raise

    return destination


def write_partition_scan_records(
    path: str | Path,
    scan_result: PartitionScanResult,
) -> Path:
    """Atomically persist every canonical record from one partition."""

    ordered_records = tuple(
        sorted(
            scan_result.records,
            key=lambda record: (
                record.canonical_bitstring,
                record.topology_id,
            ),
        )
    )

    return _write_json_lines_atomic(
        path,
        (
            record.to_dict()
            for record in ordered_records
        ),
    )


def read_partition_scan_records(
    path: str | Path,
) -> tuple[CanonicalCandidateRecord, ...]:
    """Read and validate one partition JSONL result file."""

    records: list[CanonicalCandidateRecord] = []

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file_handle:
        for line_number, raw_line in enumerate(
            file_handle,
            start=1,
        ):
            stripped_line = raw_line.strip()

            if not stripped_line:
                continue

            payload = json.loads(stripped_line)

            if not isinstance(payload, dict):
                raise ValueError(
                    f"JSONL line {line_number} must contain an object."
                )

            records.append(
                _candidate_record_from_dict(payload)
            )

    topology_ids = [
        record.topology_id
        for record in records
    ]

    if len(topology_ids) != len(set(topology_ids)):
        raise ValueError(
            "A partition result file contains duplicate topology IDs."
        )

    return tuple(
        sorted(
            records,
            key=lambda record: (
                record.canonical_bitstring,
                record.topology_id,
            ),
        )
    )


def persist_partition_scan(
    scan_result: PartitionScanResult,
    *,
    records_path: str | Path,
    audit_path: str | Path,
    rule_versions: Mapping[str, str],
    relative_to: str | Path | None = None,
) -> PersistedPartitionScan:
    """Safely write partition records and their completed audit."""

    records_file = write_partition_scan_records(
        records_path,
        scan_result,
    )

    initial_audit = build_initial_partition_audit(
        scan_result.partition,
        rule_versions,
    )

    completed_audit = complete_partition_audit(
        initial_audit,
        root_reachable_count=(
            scan_result.root_reachable_count
        ),
        root_unreachable_count=(
            scan_result.root_unreachable_count
        ),
        isomorphic_duplicate_count=(
            scan_result.local_isomorphic_duplicate_count
        ),
        strict_pruned_count=0,
        dynamic_evaluation_count=0,
        output_record_count=(
            scan_result.unique_canonical_count
        ),
        output_file=records_file,
        relative_to=relative_to,
    )

    audit_file = write_partition_audit(
        audit_path,
        completed_audit,
    )

    return PersistedPartitionScan(
        records_path=records_file,
        audit_path=audit_file,
        audit=completed_audit,
    )


def _resolve_output_path(
    audit: PartitionAuditManifest,
    base_directory: str | Path,
) -> Path:
    """Resolve an audit output path against its project directory."""

    if audit.output_file is None:
        raise ValueError(
            f"Partition {audit.partition_id} has no output file."
        )

    output_path = Path(audit.output_file)

    if output_path.is_absolute():
        return output_path

    return Path(base_directory) / output_path


def merge_completed_partition_outputs(
    expected_partitions: Iterable[CombinationPartition],
    audits: Iterable[PartitionAuditManifest],
    *,
    base_directory: str | Path,
) -> FixedEdgeMergeResult:
    """Merge a complete fixed-edge search and verify orbit conservation."""

    partition_list = tuple(expected_partitions)
    audit_list = tuple(audits)

    if not partition_list:
        raise ValueError(
            "At least one expected partition is required."
        )

    validate_partition_audit_set(
        partition_list,
        audit_list,
        require_complete=True,
        base_directory=base_directory,
    )

    reference_partition = partition_list[0]

    for partition in partition_list:
        if (
            partition.configuration_id
            != reference_partition.configuration_id
            or partition.edge_count
            != reference_partition.edge_count
            or partition.total_candidate_count
            != reference_partition.total_candidate_count
        ):
            raise ValueError(
                "All merged partitions must belong to the same "
                "configuration and edge count."
            )

    ordered_partitions = tuple(
        sorted(
            partition_list,
            key=lambda partition: (
                partition.candidate_rank_start,
                partition.candidate_rank_end,
            ),
        )
    )

    expected_next_rank = 0

    for partition in ordered_partitions:
        if partition.candidate_rank_start != expected_next_rank:
            raise ValueError(
                "Expected partition ranges contain a gap or overlap."
            )

        expected_next_rank = partition.candidate_rank_end

    if expected_next_rank != reference_partition.total_candidate_count:
        raise ValueError(
            "Expected partitions do not cover the complete candidate space."
        )

    audit_by_id = {
        audit.partition_id: audit
        for audit in audit_list
    }

    merged_by_topology_id: dict[
        str,
        MergedCanonicalCandidateRecord,
    ] = {}

    processed_count = 0
    root_reachable_count = 0
    root_unreachable_count = 0

    for partition in ordered_partitions:
        audit = audit_by_id[partition.partition_id]

        if audit.strict_pruned_count != 0:
            raise ValueError(
                "Raw scanner outputs cannot contain strictly pruned "
                "candidates."
            )

        if audit.dynamic_evaluation_count != 0:
            raise ValueError(
                "Raw scanner outputs cannot contain dynamic evaluations."
            )

        records_path = _resolve_output_path(
            audit,
            base_directory,
        )

        records = read_partition_scan_records(
            records_path
        )

        if len(records) != audit.output_record_count:
            raise ValueError(
                f"Output record count mismatch for "
                f"{partition.partition_id}."
            )

        local_occurrence_count = sum(
            record.labeled_occurrence_count
            for record in records
        )

        if local_occurrence_count != audit.root_reachable_count:
            raise ValueError(
                f"Reachable occurrence count mismatch for "
                f"{partition.partition_id}."
            )

        if (
            audit.isomorphic_duplicate_count
            != audit.root_reachable_count - len(records)
        ):
            raise ValueError(
                f"Local isomorphic count mismatch for "
                f"{partition.partition_id}."
            )

        processed_count += audit.processed_count
        root_reachable_count += audit.root_reachable_count
        root_unreachable_count += audit.root_unreachable_count

        for record in records:
            if record.partition_id != partition.partition_id:
                raise ValueError(
                    "A candidate record is stored in the wrong partition."
                )

            if not (
                partition.candidate_rank_start
                <= record.first_candidate_rank
                < partition.candidate_rank_end
            ):
                raise ValueError(
                    "A candidate record rank lies outside its partition."
                )

            existing = merged_by_topology_id.get(
                record.topology_id
            )

            if existing is None:
                merged_by_topology_id[
                    record.topology_id
                ] = MergedCanonicalCandidateRecord(
                    configuration_id=record.configuration_id,
                    node_count=record.node_count,
                    configuration_tuple=(
                        record.configuration_tuple
                    ),
                    edge_count=record.edge_count,
                    topology_id=record.topology_id,
                    canonical_edges=record.canonical_edges,
                    canonical_bitstring=(
                        record.canonical_bitstring
                    ),
                    equivalent_labeled_count=(
                        record.equivalent_labeled_count
                    ),
                    first_candidate_rank=(
                        record.first_candidate_rank
                    ),
                    labeled_occurrence_count=(
                        record.labeled_occurrence_count
                    ),
                    source_partition_count=1,
                )
                continue

            if (
                existing.canonical_edges
                != record.canonical_edges
                or existing.canonical_bitstring
                != record.canonical_bitstring
                or existing.equivalent_labeled_count
                != record.equivalent_labeled_count
            ):
                raise RuntimeError(
                    "The same topology_id has inconsistent canonical data."
                )

            merged_by_topology_id[
                record.topology_id
            ] = replace(
                existing,
                first_candidate_rank=min(
                    existing.first_candidate_rank,
                    record.first_candidate_rank,
                ),
                labeled_occurrence_count=(
                    existing.labeled_occurrence_count
                    + record.labeled_occurrence_count
                ),
                source_partition_count=(
                    existing.source_partition_count + 1
                ),
            )

    merged_records = tuple(
        sorted(
            merged_by_topology_id.values(),
            key=lambda record: (
                record.canonical_bitstring,
                record.topology_id,
            ),
        )
    )

    unique_canonical_count = len(merged_records)

    return FixedEdgeMergeResult(
        configuration_id=reference_partition.configuration_id,
        node_count=reference_partition.configuration.node_count,
        configuration_tuple=(
            reference_partition.configuration.configuration_tuple
        ),
        edge_count=reference_partition.edge_count,
        allowed_edge_count=(
            reference_partition.allowed_edge_count
        ),
        total_candidate_count=(
            reference_partition.total_candidate_count
        ),
        processed_count=processed_count,
        root_reachable_count=root_reachable_count,
        root_unreachable_count=root_unreachable_count,
        unique_canonical_count=unique_canonical_count,
        global_isomorphic_duplicate_count=(
            root_reachable_count
            - unique_canonical_count
        ),
        records=merged_records,
    )