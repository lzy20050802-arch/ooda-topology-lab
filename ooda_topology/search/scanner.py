"""Exact scanning and local canonical aggregation of topology candidates."""

from dataclasses import dataclass, replace

from ooda_topology.core import (
    Edge,
    build_topology_identity,
    is_root_reachable,
)
from ooda_topology.search.combinations import (
    CombinationPartition,
    edge_combination_from_rank,
)


def _is_full_sha256(value: str) -> bool:
    """Return whether a string is a complete hexadecimal SHA-256 digest."""

    if len(value) != 64:
        return False

    try:
        int(value, 16)
    except ValueError:
        return False

    return True


@dataclass(frozen=True, slots=True)
class CanonicalCandidateRecord:
    """One canonical topology observed inside one search partition."""

    partition_id: str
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

    def __post_init__(self) -> None:
        """Reject malformed candidate records."""

        if not self.partition_id:
            raise ValueError(
                "partition_id must be a non-empty string."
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

        if not _is_full_sha256(self.topology_id):
            raise ValueError(
                "topology_id must be a complete SHA-256 digest."
            )

        if (
            type(self.equivalent_labeled_count) is not int
            or self.equivalent_labeled_count <= 0
        ):
            raise ValueError(
                "equivalent_labeled_count must be a positive integer."
            )

        if (
            type(self.labeled_occurrence_count) is not int
            or self.labeled_occurrence_count <= 0
        ):
            raise ValueError(
                "labeled_occurrence_count must be a positive integer."
            )

        if (
            self.labeled_occurrence_count
            > self.equivalent_labeled_count
        ):
            raise ValueError(
                "A partition occurrence count cannot exceed the complete "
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
        """Convert the record to stable JSON-compatible data."""

        return {
            "partition_id": self.partition_id,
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
        }


@dataclass(frozen=True, slots=True)
class PartitionScanResult:
    """Complete exact scan result for one stable candidate partition."""

    partition: CombinationPartition
    processed_count: int
    root_reachable_count: int
    root_unreachable_count: int
    unique_canonical_count: int
    local_isomorphic_duplicate_count: int
    records: tuple[CanonicalCandidateRecord, ...]

    def __post_init__(self) -> None:
        """Check all scan-count and identity invariants."""

        integer_fields = {
            "processed_count": self.processed_count,
            "root_reachable_count": self.root_reachable_count,
            "root_unreachable_count": self.root_unreachable_count,
            "unique_canonical_count": self.unique_canonical_count,
            "local_isomorphic_duplicate_count": (
                self.local_isomorphic_duplicate_count
            ),
        }

        for field_name, value in integer_fields.items():
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )

        if self.processed_count != self.partition.candidate_count:
            raise ValueError(
                "A completed scan must process every partition candidate."
            )

        if (
            self.root_reachable_count
            + self.root_unreachable_count
            != self.processed_count
        ):
            raise ValueError(
                "Every processed candidate must be classified by "
                "root reachability."
            )

        if self.unique_canonical_count != len(self.records):
            raise ValueError(
                "unique_canonical_count must equal the record count."
            )

        if (
            self.local_isomorphic_duplicate_count
            != self.root_reachable_count
            - self.unique_canonical_count
        ):
            raise ValueError(
                "The local duplicate count is inconsistent."
            )

        if (
            sum(
                record.labeled_occurrence_count
                for record in self.records
            )
            != self.root_reachable_count
        ):
            raise ValueError(
                "Canonical occurrence counts must reproduce the number "
                "of root-reachable labeled candidates."
            )

        topology_ids = [
            record.topology_id
            for record in self.records
        ]

        if len(topology_ids) != len(set(topology_ids)):
            raise ValueError(
                "A scan result cannot contain duplicate topology IDs."
            )

        for record in self.records:
            if record.partition_id != self.partition.partition_id:
                raise ValueError(
                    "Candidate record partition_id is inconsistent."
                )

            if (
                record.configuration_id
                != self.partition.configuration_id
            ):
                raise ValueError(
                    "Candidate record configuration_id is inconsistent."
                )

            if not (
                self.partition.candidate_rank_start
                <= record.first_candidate_rank
                < self.partition.candidate_rank_end
            ):
                raise ValueError(
                    "Candidate record rank lies outside its partition."
                )

    def to_summary_dict(self) -> dict[str, object]:
        """Convert scan statistics to stable JSON-compatible data."""

        return {
            "partition_id": self.partition.partition_id,
            "configuration_id": self.partition.configuration_id,
            "edge_count": self.partition.edge_count,
            "candidate_rank_start": (
                self.partition.candidate_rank_start
            ),
            "candidate_rank_end": (
                self.partition.candidate_rank_end
            ),
            "processed_count": self.processed_count,
            "root_reachable_count": self.root_reachable_count,
            "root_unreachable_count": self.root_unreachable_count,
            "unique_canonical_count": self.unique_canonical_count,
            "local_isomorphic_duplicate_count": (
                self.local_isomorphic_duplicate_count
            ),
        }


def scan_partition(
    partition: CombinationPartition,
) -> PartitionScanResult:
    """Exactly scan and locally aggregate one stable search partition."""

    configuration = partition.configuration

    root_reachable_count = 0
    root_unreachable_count = 0

    records_by_topology_id: dict[
        str,
        CanonicalCandidateRecord,
    ] = {}

    for candidate_rank in range(
        partition.candidate_rank_start,
        partition.candidate_rank_end,
    ):
        edges = edge_combination_from_rank(
            configuration=configuration,
            edge_count=partition.edge_count,
            rank=candidate_rank,
        )

        if not is_root_reachable(
            configuration,
            edges,
        ):
            root_unreachable_count += 1
            continue

        root_reachable_count += 1

        identity = build_topology_identity(
            configuration,
            edges,
        )

        existing_record = records_by_topology_id.get(
            identity.topology_id
        )

        if existing_record is None:
            records_by_topology_id[
                identity.topology_id
            ] = CanonicalCandidateRecord(
                partition_id=partition.partition_id,
                configuration_id=partition.configuration_id,
                node_count=configuration.node_count,
                configuration_tuple=(
                    configuration.configuration_tuple
                ),
                edge_count=partition.edge_count,
                topology_id=identity.topology_id,
                canonical_edges=identity.canonical_edges,
                canonical_bitstring=identity.canonical_bitstring,
                equivalent_labeled_count=(
                    identity.equivalent_labeled_count
                ),
                first_candidate_rank=candidate_rank,
                labeled_occurrence_count=1,
            )
            continue

        if (
            existing_record.canonical_edges
            != identity.canonical_edges
            or existing_record.canonical_bitstring
            != identity.canonical_bitstring
            or existing_record.equivalent_labeled_count
            != identity.equivalent_labeled_count
        ):
            raise RuntimeError(
                "The same topology_id produced inconsistent canonical data."
            )

        records_by_topology_id[
            identity.topology_id
        ] = replace(
            existing_record,
            labeled_occurrence_count=(
                existing_record.labeled_occurrence_count + 1
            ),
        )

    records = tuple(
        sorted(
            records_by_topology_id.values(),
            key=lambda record: (
                record.canonical_bitstring,
                record.topology_id,
            ),
        )
    )

    unique_canonical_count = len(records)

    return PartitionScanResult(
        partition=partition,
        processed_count=partition.candidate_count,
        root_reachable_count=root_reachable_count,
        root_unreachable_count=root_unreachable_count,
        unique_canonical_count=unique_canonical_count,
        local_isomorphic_duplicate_count=(
            root_reachable_count
            - unique_canonical_count
        ),
        records=records,
    )