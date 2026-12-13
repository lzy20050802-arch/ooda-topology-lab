"""Complete exact search across every edge count of one OODA configuration."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Final

from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    format_readable_topology_id,
    generate_allowed_edges,
)
from ooda_topology.search.audit import (
    PartitionAuditManifest,
    read_partition_audit,
    validate_partition_audit_set,
)
from ooda_topology.search.combinations import (
    CombinationPartition,
    build_combination_partitions,
)
from ooda_topology.search.results import (
    FixedEdgeMergeResult,
    merge_completed_partition_outputs,
    persist_partition_scan,
)
from ooda_topology.search.scanner import scan_partition


CONFIGURATION_SEARCH_VERSION: Final[str] = "1.0.0"


@dataclass(frozen=True, slots=True)
class ConfigurationTopologyRecord:
    """One canonical topology in a complete configuration-level library."""

    topology_id: str
    readable_id: str
    configuration_id: str
    node_count: int
    configuration_tuple: tuple[int, int, int, int]
    edge_count: int
    canonical_edges: tuple[Edge, ...]
    canonical_bitstring: str
    equivalent_labeled_count: int
    labeled_occurrence_count: int
    first_candidate_rank: int
    source_partition_count: int

    def __post_init__(self) -> None:
        """Reject inconsistent configuration-level topology records."""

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

        if not self.readable_id:
            raise ValueError(
                "readable_id must be a non-empty string."
            )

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
            self.labeled_occurrence_count
            != self.equivalent_labeled_count
        ):
            raise ValueError(
                "The complete search must preserve the full "
                "isomorphism-orbit size."
            )

        if (
            type(self.first_candidate_rank) is not int
            or self.first_candidate_rank < 0
        ):
            raise ValueError(
                "first_candidate_rank must be a non-negative integer."
            )

    def to_dict(self) -> dict[str, object]:
        """Convert the topology record to stable JSON-compatible data."""

        return {
            "topology_id": self.topology_id,
            "readable_id": self.readable_id,
            "configuration_id": self.configuration_id,
            "node_count": self.node_count,
            "configuration_tuple": list(
                self.configuration_tuple
            ),
            "edge_count": self.edge_count,
            "canonical_edges": [
                [source, target]
                for source, target in self.canonical_edges
            ],
            "canonical_bitstring": self.canonical_bitstring,
            "equivalent_labeled_count": (
                self.equivalent_labeled_count
            ),
            "labeled_occurrence_count": (
                self.labeled_occurrence_count
            ),
            "first_candidate_rank": self.first_candidate_rank,
            "source_partition_count": (
                self.source_partition_count
            ),
        }


@dataclass(frozen=True, slots=True)
class CompleteConfigurationSearchResult:
    """Exact result across every permitted edge count of one configuration."""

    configuration_id: str
    node_count: int
    configuration_tuple: tuple[int, int, int, int]
    allowed_edge_count: int
    minimum_edge_count: int
    maximum_edge_count: int
    total_candidate_count: int
    processed_count: int
    root_reachable_count: int
    root_unreachable_count: int
    unique_canonical_count: int
    global_isomorphic_duplicate_count: int
    canonical_count_by_edge_count: tuple[tuple[int, int], ...]
    records: tuple[ConfigurationTopologyRecord, ...]
    configuration_search_version: str = CONFIGURATION_SEARCH_VERSION

    def __post_init__(self) -> None:
        """Verify configuration-level completeness and count conservation."""

        non_negative_fields = {
            "allowed_edge_count": self.allowed_edge_count,
            "minimum_edge_count": self.minimum_edge_count,
            "maximum_edge_count": self.maximum_edge_count,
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

        if self.minimum_edge_count != self.node_count - 1:
            raise ValueError(
                "minimum_edge_count must equal node_count - 1."
            )

        if self.maximum_edge_count != self.allowed_edge_count:
            raise ValueError(
                "maximum_edge_count must equal allowed_edge_count."
            )

        if self.processed_count != self.total_candidate_count:
            raise ValueError(
                "A complete configuration search must process every "
                "candidate."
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

        expected_edge_counts = tuple(
            range(
                self.minimum_edge_count,
                self.maximum_edge_count + 1,
            )
        )

        actual_edge_counts = tuple(
            edge_count
            for edge_count, _ in self.canonical_count_by_edge_count
        )

        if actual_edge_counts != expected_edge_counts:
            raise ValueError(
                "canonical_count_by_edge_count does not cover every "
                "required edge count."
            )

        if (
            sum(
                canonical_count
                for _, canonical_count
                in self.canonical_count_by_edge_count
            )
            != self.unique_canonical_count
        ):
            raise ValueError(
                "Per-edge-count canonical totals are inconsistent."
            )

        topology_ids = [
            record.topology_id
            for record in self.records
        ]

        readable_ids = [
            record.readable_id
            for record in self.records
        ]

        if len(topology_ids) != len(set(topology_ids)):
            raise ValueError(
                "Configuration records contain duplicate topology IDs."
            )

        if len(readable_ids) != len(set(readable_ids)):
            raise ValueError(
                "Configuration records contain duplicate readable IDs."
            )

        for record in self.records:
            if record.configuration_id != self.configuration_id:
                raise ValueError(
                    "A topology record has an inconsistent configuration ID."
                )

            if record.node_count != self.node_count:
                raise ValueError(
                    "A topology record has an inconsistent node count."
                )

            if record.configuration_tuple != self.configuration_tuple:
                raise ValueError(
                    "A topology record has an inconsistent configuration."
                )

    def to_summary_dict(self) -> dict[str, object]:
        """Convert summary statistics to stable JSON-compatible data."""

        return {
            "configuration_search_version": (
                self.configuration_search_version
            ),
            "configuration_id": self.configuration_id,
            "node_count": self.node_count,
            "configuration_tuple": list(
                self.configuration_tuple
            ),
            "allowed_edge_count": self.allowed_edge_count,
            "minimum_edge_count": self.minimum_edge_count,
            "maximum_edge_count": self.maximum_edge_count,
            "total_candidate_count": self.total_candidate_count,
            "processed_count": self.processed_count,
            "root_reachable_count": self.root_reachable_count,
            "root_unreachable_count": self.root_unreachable_count,
            "unique_canonical_count": self.unique_canonical_count,
            "global_isomorphic_duplicate_count": (
                self.global_isomorphic_duplicate_count
            ),
            "canonical_count_by_edge_count": {
                str(edge_count): canonical_count
                for edge_count, canonical_count
                in self.canonical_count_by_edge_count
            },
        }


def _partition_output_paths(
    workspace: Path,
    partition: CombinationPartition,
) -> tuple[Path, Path]:
    """Return deterministic records and audit paths for one partition."""

    edge_directory = f"edge_count={partition.edge_count}"

    records_path = (
        workspace
        / "partition_records"
        / partition.configuration_id
        / edge_directory
        / f"{partition.partition_id}.jsonl"
    )

    audit_path = (
        workspace
        / "partition_audits"
        / partition.configuration_id
        / edge_directory
        / f"{partition.partition_id}.json"
    )

    return records_path, audit_path


def _load_valid_completed_audit(
    partition: CombinationPartition,
    *,
    audit_path: Path,
    records_path: Path,
    workspace: Path,
) -> PartitionAuditManifest | None:
    """Load a completed partition only when all validations pass."""

    if not audit_path.is_file() or not records_path.is_file():
        return None

    try:
        audit = read_partition_audit(audit_path)

        validate_partition_audit_set(
            (partition,),
            (audit,),
            require_complete=True,
            base_directory=workspace,
        )

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ):
        return None

    return audit


def run_fixed_edge_search(
    configuration: OODAConfiguration,
    *,
    edge_count: int,
    partition_size: int,
    workspace: str | Path,
    rule_versions: Mapping[str, str],
) -> FixedEdgeMergeResult:
    """Run or reuse every partition of one fixed-edge-count search."""

    workspace_path = Path(workspace)

    partitions = build_combination_partitions(
        configuration=configuration,
        edge_count=edge_count,
        partition_size=partition_size,
    )

    audits: list[PartitionAuditManifest] = []

    for partition in partitions:
        records_path, audit_path = _partition_output_paths(
            workspace_path,
            partition,
        )

        completed_audit = _load_valid_completed_audit(
            partition,
            audit_path=audit_path,
            records_path=records_path,
            workspace=workspace_path,
        )

        if completed_audit is not None:
            audits.append(completed_audit)
            continue

        scan_result = scan_partition(partition)

        persisted = persist_partition_scan(
            scan_result,
            records_path=records_path,
            audit_path=audit_path,
            rule_versions=rule_versions,
            relative_to=workspace_path,
        )

        audits.append(persisted.audit)

    return merge_completed_partition_outputs(
        partitions,
        audits,
        base_directory=workspace_path,
    )


def build_configuration_search_result(
    configuration: OODAConfiguration,
    fixed_edge_results: Iterable[FixedEdgeMergeResult],
) -> CompleteConfigurationSearchResult:
    """Merge every fixed-edge-count result into one complete configuration."""

    result_list = tuple(fixed_edge_results)

    allowed_edge_count = len(
        generate_allowed_edges(configuration)
    )

    minimum_edge_count = configuration.node_count - 1
    maximum_edge_count = allowed_edge_count

    expected_edge_counts = tuple(
        range(
            minimum_edge_count,
            maximum_edge_count + 1,
        )
    )

    result_by_edge_count = {
        result.edge_count: result
        for result in result_list
    }

    if len(result_by_edge_count) != len(result_list):
        raise ValueError(
            "Fixed-edge results contain duplicate edge counts."
        )

    missing_edge_counts = tuple(
        edge_count
        for edge_count in expected_edge_counts
        if edge_count not in result_by_edge_count
    )

    unexpected_edge_counts = tuple(
        edge_count
        for edge_count in result_by_edge_count
        if edge_count not in expected_edge_counts
    )

    if missing_edge_counts:
        raise ValueError(
            "Missing fixed-edge results: "
            + ", ".join(
                str(edge_count)
                for edge_count in missing_edge_counts
            )
        )

    if unexpected_edge_counts:
        raise ValueError(
            "Unexpected fixed-edge results: "
            + ", ".join(
                str(edge_count)
                for edge_count in unexpected_edge_counts
            )
        )

    for result in result_list:
        if result.configuration_id != result_list[0].configuration_id:
            raise ValueError(
                "All fixed-edge results must use the same configuration."
            )

        if result.configuration_tuple != configuration.configuration_tuple:
            raise ValueError(
                "A fixed-edge result uses the wrong configuration tuple."
            )

        if result.allowed_edge_count != allowed_edge_count:
            raise ValueError(
                "A fixed-edge result uses the wrong allowed-edge count."
            )

    merged_source_records = tuple(
        record
        for edge_count in expected_edge_counts
        for record in result_by_edge_count[edge_count].records
    )

    ordered_source_records = tuple(
        sorted(
            merged_source_records,
            key=lambda record: (
                record.canonical_bitstring,
                record.topology_id,
            ),
        )
    )

    configuration_records = tuple(
        ConfigurationTopologyRecord(
            topology_id=record.topology_id,
            readable_id=format_readable_topology_id(
                configuration,
                topology_ordinal=ordinal,
            ),
            configuration_id=record.configuration_id,
            node_count=record.node_count,
            configuration_tuple=record.configuration_tuple,
            edge_count=record.edge_count,
            canonical_edges=record.canonical_edges,
            canonical_bitstring=record.canonical_bitstring,
            equivalent_labeled_count=(
                record.equivalent_labeled_count
            ),
            labeled_occurrence_count=(
                record.labeled_occurrence_count
            ),
            first_candidate_rank=record.first_candidate_rank,
            source_partition_count=record.source_partition_count,
        )
        for ordinal, record in enumerate(
            ordered_source_records,
            start=1,
        )
    )

    total_candidate_count = sum(
        comb(allowed_edge_count, edge_count)
        for edge_count in expected_edge_counts
    )

    processed_count = sum(
        result.processed_count
        for result in result_list
    )

    root_reachable_count = sum(
        result.root_reachable_count
        for result in result_list
    )

    root_unreachable_count = sum(
        result.root_unreachable_count
        for result in result_list
    )

    unique_canonical_count = len(configuration_records)

    canonical_count_by_edge_count = tuple(
        (
            edge_count,
            result_by_edge_count[
                edge_count
            ].unique_canonical_count,
        )
        for edge_count in expected_edge_counts
    )

    return CompleteConfigurationSearchResult(
        configuration_id=result_list[0].configuration_id,
        node_count=configuration.node_count,
        configuration_tuple=configuration.configuration_tuple,
        allowed_edge_count=allowed_edge_count,
        minimum_edge_count=minimum_edge_count,
        maximum_edge_count=maximum_edge_count,
        total_candidate_count=total_candidate_count,
        processed_count=processed_count,
        root_reachable_count=root_reachable_count,
        root_unreachable_count=root_unreachable_count,
        unique_canonical_count=unique_canonical_count,
        global_isomorphic_duplicate_count=(
            root_reachable_count
            - unique_canonical_count
        ),
        canonical_count_by_edge_count=(
            canonical_count_by_edge_count
        ),
        records=configuration_records,
    )


def run_complete_configuration_search(
    configuration: OODAConfiguration,
    *,
    partition_size: int,
    workspace: str | Path,
    rule_versions: Mapping[str, str],
) -> CompleteConfigurationSearchResult:
    """Run every required edge count of one complete OODA configuration."""

    allowed_edge_count = len(
        generate_allowed_edges(configuration)
    )

    fixed_edge_results = tuple(
        run_fixed_edge_search(
            configuration,
            edge_count=edge_count,
            partition_size=partition_size,
            workspace=workspace,
            rule_versions=rule_versions,
        )
        for edge_count in range(
            configuration.node_count - 1,
            allowed_edge_count + 1,
        )
    )

    return build_configuration_search_result(
        configuration,
        fixed_edge_results,
    )