"""Partition audits, checksums, and safe checkpoints for exact searches."""

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal, TypeAlias


from ooda_topology.search.combinations import CombinationPartition


SEARCH_AUDIT_VERSION: Final[str] = "1.0.0"
CHECKPOINT_VERSION: Final[str] = "1.0.0"

CompletionStatus: TypeAlias = Literal[
    "pending",
    "running",
    "complete",
    "failed",
]

RuleVersions: TypeAlias = tuple[tuple[str, str], ...]


def normalize_rule_versions(
    rule_versions: Mapping[str, str],
) -> RuleVersions:
    """Validate and deterministically order rule-version metadata."""

    normalized: list[tuple[str, str]] = []

    for rule_name, version in rule_versions.items():
        if not isinstance(rule_name, str) or not rule_name:
            raise ValueError(
                "Every rule-version name must be a non-empty string."
            )

        if not isinstance(version, str) or not version:
            raise ValueError(
                "Every rule version must be a non-empty string."
            )

        normalized.append((rule_name, version))

    if not normalized:
        raise ValueError(
            "At least one rule version must be recorded."
        )

    return tuple(sorted(normalized))


def _validate_non_negative_integer(
    field_name: str,
    value: int,
) -> None:
    """Validate an integer counter."""

    if type(value) is not int or value < 0:
        raise ValueError(
            f"{field_name} must be a non-negative integer."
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
class PartitionAuditManifest:
    """Auditable state and counts for one stable search partition."""

    partition_id: str
    configuration_id: str
    node_count: int
    configuration_tuple: tuple[int, int, int, int]
    edge_count: int
    allowed_edge_count: int
    candidate_rank_start: int
    candidate_rank_end: int
    total_candidate_count: int
    processed_count: int
    root_reachable_count: int
    root_unreachable_count: int
    isomorphic_duplicate_count: int
    strict_pruned_count: int
    dynamic_evaluation_count: int
    output_record_count: int
    completion_status: CompletionStatus
    rule_versions: RuleVersions
    output_file: str | None = None
    output_sha256: str | None = None
    audit_version: str = SEARCH_AUDIT_VERSION

    def __post_init__(self) -> None:
        """Reject inconsistent audit records."""

        if not self.partition_id:
            raise ValueError(
                "partition_id must be a non-empty string."
            )

        if not self.configuration_id:
            raise ValueError(
                "configuration_id must be a non-empty string."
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

        integer_fields = {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "allowed_edge_count": self.allowed_edge_count,
            "candidate_rank_start": self.candidate_rank_start,
            "candidate_rank_end": self.candidate_rank_end,
            "total_candidate_count": self.total_candidate_count,
            "processed_count": self.processed_count,
            "root_reachable_count": self.root_reachable_count,
            "root_unreachable_count": self.root_unreachable_count,
            "isomorphic_duplicate_count": (
                self.isomorphic_duplicate_count
            ),
            "strict_pruned_count": self.strict_pruned_count,
            "dynamic_evaluation_count": (
                self.dynamic_evaluation_count
            ),
            "output_record_count": self.output_record_count,
        }

        for field_name, value in integer_fields.items():
            _validate_non_negative_integer(
                field_name,
                value,
            )

        if self.candidate_rank_end <= self.candidate_rank_start:
            raise ValueError(
                "candidate_rank_end must be greater than "
                "candidate_rank_start."
            )

        if self.candidate_rank_end > self.total_candidate_count:
            raise ValueError(
                "The partition range exceeds the total candidate count."
            )

        if self.processed_count > self.candidate_count:
            raise ValueError(
                "processed_count cannot exceed the partition candidate count."
            )

        if (
            self.root_reachable_count
            + self.root_unreachable_count
            > self.processed_count
        ):
            raise ValueError(
                "Reachability counts cannot exceed processed_count."
            )

        bounded_counts = {
            "isomorphic_duplicate_count": (
                self.isomorphic_duplicate_count
            ),
            "strict_pruned_count": self.strict_pruned_count,
            "dynamic_evaluation_count": (
                self.dynamic_evaluation_count
            ),
            "output_record_count": self.output_record_count,
        }

        for field_name, value in bounded_counts.items():
            if value > self.processed_count:
                raise ValueError(
                    f"{field_name} cannot exceed processed_count."
                )

        valid_statuses = {
            "pending",
            "running",
            "complete",
            "failed",
        }

        if self.completion_status not in valid_statuses:
            raise ValueError(
                f"Unsupported completion status "
                f"{self.completion_status!r}."
            )

        if self.completion_status == "complete":
            if self.processed_count != self.candidate_count:
                raise ValueError(
                    "A complete partition must process every assigned "
                    "candidate."
                )

            if (
                self.root_reachable_count
                + self.root_unreachable_count
                != self.processed_count
            ):
                raise ValueError(
                    "A complete partition must classify every processed "
                    "candidate as root-reachable or root-unreachable."
                )

            if self.output_file is None:
                raise ValueError(
                    "A complete partition must identify its output file."
                )

            if (
                self.output_sha256 is None
                or not _is_full_sha256(self.output_sha256)
            ):
                raise ValueError(
                    "A complete partition must contain a full SHA-256 "
                    "output checksum."
                )

        if (self.output_file is None) != (self.output_sha256 is None):
            raise ValueError(
                "output_file and output_sha256 must either both be set "
                "or both be absent."
            )

    @property
    def candidate_count(self) -> int:
        """Return the number of candidate ranks assigned to the partition."""

        return (
            self.candidate_rank_end
            - self.candidate_rank_start
        )

    def to_dict(self) -> dict[str, object]:
        """Convert the audit manifest to a stable JSON-compatible mapping."""

        return {
            "audit_version": self.audit_version,
            "partition_id": self.partition_id,
            "configuration_id": self.configuration_id,
            "node_count": self.node_count,
            "configuration_tuple": list(self.configuration_tuple),
            "edge_count": self.edge_count,
            "allowed_edge_count": self.allowed_edge_count,
            "candidate_rank_start": self.candidate_rank_start,
            "candidate_rank_end": self.candidate_rank_end,
            "total_candidate_count": self.total_candidate_count,
            "processed_count": self.processed_count,
            "root_reachable_count": self.root_reachable_count,
            "root_unreachable_count": self.root_unreachable_count,
            "isomorphic_duplicate_count": (
                self.isomorphic_duplicate_count
            ),
            "strict_pruned_count": self.strict_pruned_count,
            "dynamic_evaluation_count": (
                self.dynamic_evaluation_count
            ),
            "output_record_count": self.output_record_count,
            "completion_status": self.completion_status,
            "rule_versions": {
                name: version
                for name, version in self.rule_versions
            },
            "output_file": self.output_file,
            "output_sha256": self.output_sha256,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, object],
    ) -> "PartitionAuditManifest":
        """Restore and validate an audit manifest from JSON data."""

        rule_versions_raw = payload["rule_versions"]

        if not isinstance(rule_versions_raw, dict):
            raise ValueError(
                "rule_versions must be a JSON object."
            )

        configuration_tuple_raw = payload[
            "configuration_tuple"
        ]

        if not isinstance(configuration_tuple_raw, list):
            raise ValueError(
                "configuration_tuple must be a JSON array."
            )

        return cls(
            audit_version=str(payload["audit_version"]),
            partition_id=str(payload["partition_id"]),
            configuration_id=str(payload["configuration_id"]),
            node_count=int(payload["node_count"]),
            configuration_tuple=tuple(
                int(value)
                for value in configuration_tuple_raw
            ),
            edge_count=int(payload["edge_count"]),
            allowed_edge_count=int(
                payload["allowed_edge_count"]
            ),
            candidate_rank_start=int(
                payload["candidate_rank_start"]
            ),
            candidate_rank_end=int(
                payload["candidate_rank_end"]
            ),
            total_candidate_count=int(
                payload["total_candidate_count"]
            ),
            processed_count=int(payload["processed_count"]),
            root_reachable_count=int(
                payload["root_reachable_count"]
            ),
            root_unreachable_count=int(
                payload["root_unreachable_count"]
            ),
            isomorphic_duplicate_count=int(
                payload["isomorphic_duplicate_count"]
            ),
            strict_pruned_count=int(
                payload["strict_pruned_count"]
            ),
            dynamic_evaluation_count=int(
                payload["dynamic_evaluation_count"]
            ),
            output_record_count=int(
                payload["output_record_count"]
            ),
            completion_status=str(
                payload["completion_status"]
            ),
            rule_versions=normalize_rule_versions(
                {
                    str(name): str(version)
                    for name, version in rule_versions_raw.items()
                }
            ),
            output_file=(
                None
                if payload["output_file"] is None
                else str(payload["output_file"])
            ),
            output_sha256=(
                None
                if payload["output_sha256"] is None
                else str(payload["output_sha256"])
            ),
        )


@dataclass(frozen=True, slots=True)
class PartitionCheckpoint:
    """The exact next rank from which a partition must resume."""

    partition_id: str
    candidate_rank_start: int
    candidate_rank_end: int
    next_candidate_rank: int
    processed_count: int
    completion_status: CompletionStatus
    rule_versions: RuleVersions
    checkpoint_version: str = CHECKPOINT_VERSION

    def __post_init__(self) -> None:
        """Reject checkpoints that could create gaps or repeated work."""

        for field_name, value in {
            "candidate_rank_start": self.candidate_rank_start,
            "candidate_rank_end": self.candidate_rank_end,
            "next_candidate_rank": self.next_candidate_rank,
            "processed_count": self.processed_count,
        }.items():
            _validate_non_negative_integer(
                field_name,
                value,
            )

        if self.candidate_rank_end <= self.candidate_rank_start:
            raise ValueError(
                "candidate_rank_end must exceed candidate_rank_start."
            )

        if not (
            self.candidate_rank_start
            <= self.next_candidate_rank
            <= self.candidate_rank_end
        ):
            raise ValueError(
                "next_candidate_rank must lie inside the partition range."
            )

        expected_processed_count = (
            self.next_candidate_rank
            - self.candidate_rank_start
        )

        if self.processed_count != expected_processed_count:
            raise ValueError(
                "processed_count must exactly match the completed rank "
                "prefix."
            )

        if (
            self.completion_status == "complete"
            and self.next_candidate_rank
            != self.candidate_rank_end
        ):
            raise ValueError(
                "A complete checkpoint must point to the partition end."
            )

    def to_dict(self) -> dict[str, object]:
        """Convert the checkpoint to stable JSON-compatible data."""

        return {
            "checkpoint_version": self.checkpoint_version,
            "partition_id": self.partition_id,
            "candidate_rank_start": self.candidate_rank_start,
            "candidate_rank_end": self.candidate_rank_end,
            "next_candidate_rank": self.next_candidate_rank,
            "processed_count": self.processed_count,
            "completion_status": self.completion_status,
            "rule_versions": {
                name: version
                for name, version in self.rule_versions
            },
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, object],
    ) -> "PartitionCheckpoint":
        """Restore and validate a checkpoint from JSON data."""

        rule_versions_raw = payload["rule_versions"]

        if not isinstance(rule_versions_raw, dict):
            raise ValueError(
                "rule_versions must be a JSON object."
            )

        return cls(
            checkpoint_version=str(
                payload["checkpoint_version"]
            ),
            partition_id=str(payload["partition_id"]),
            candidate_rank_start=int(
                payload["candidate_rank_start"]
            ),
            candidate_rank_end=int(
                payload["candidate_rank_end"]
            ),
            next_candidate_rank=int(
                payload["next_candidate_rank"]
            ),
            processed_count=int(payload["processed_count"]),
            completion_status=str(
                payload["completion_status"]
            ),
            rule_versions=normalize_rule_versions(
                {
                    str(name): str(version)
                    for name, version in rule_versions_raw.items()
                }
            ),
        )


def build_initial_partition_audit(
    partition: CombinationPartition,
    rule_versions: Mapping[str, str],
) -> PartitionAuditManifest:
    """Create a pending zero-count audit for a stable partition."""

    return PartitionAuditManifest(
        partition_id=partition.partition_id,
        configuration_id=partition.configuration_id,
        node_count=partition.configuration.node_count,
        configuration_tuple=(
            partition.configuration.configuration_tuple
        ),
        edge_count=partition.edge_count,
        allowed_edge_count=partition.allowed_edge_count,
        candidate_rank_start=partition.candidate_rank_start,
        candidate_rank_end=partition.candidate_rank_end,
        total_candidate_count=partition.total_candidate_count,
        processed_count=0,
        root_reachable_count=0,
        root_unreachable_count=0,
        isomorphic_duplicate_count=0,
        strict_pruned_count=0,
        dynamic_evaluation_count=0,
        output_record_count=0,
        completion_status="pending",
        rule_versions=normalize_rule_versions(
            rule_versions
        ),
    )


def build_initial_checkpoint(
    partition: CombinationPartition,
    rule_versions: Mapping[str, str],
) -> PartitionCheckpoint:
    """Create a checkpoint positioned at the first candidate rank."""

    return PartitionCheckpoint(
        partition_id=partition.partition_id,
        candidate_rank_start=partition.candidate_rank_start,
        candidate_rank_end=partition.candidate_rank_end,
        next_candidate_rank=partition.candidate_rank_start,
        processed_count=0,
        completion_status="pending",
        rule_versions=normalize_rule_versions(
            rule_versions
        ),
    )


def advance_checkpoint(
    checkpoint: PartitionCheckpoint,
    next_candidate_rank: int,
) -> PartitionCheckpoint:
    """Move a checkpoint forward without permitting gaps or reversal."""

    if (
        type(next_candidate_rank) is not int
        or next_candidate_rank < checkpoint.next_candidate_rank
        or next_candidate_rank > checkpoint.candidate_rank_end
    ):
        raise ValueError(
            "next_candidate_rank must move forward inside the partition."
        )

    completion_status: CompletionStatus

    if next_candidate_rank == checkpoint.candidate_rank_end:
        completion_status = "complete"
    else:
        completion_status = "running"

    return replace(
        checkpoint,
        next_candidate_rank=next_candidate_rank,
        processed_count=(
            next_candidate_rank
            - checkpoint.candidate_rank_start
        ),
        completion_status=completion_status,
    )


def sha256_file(path: str | Path) -> str:
    """Calculate the complete SHA-256 digest of a file."""

    file_path = Path(path)
    digest = sha256()

    with file_path.open("rb") as file_handle:
        while chunk := file_handle.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def write_json_atomic(
    path: str | Path,
    payload: Mapping[str, object],
) -> Path:
    """Write compact JSON atomically in the destination directory."""

    destination = Path(path)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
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


def _read_json_object(
    path: str | Path,
) -> dict[str, object]:
    """Read one JSON object from disk."""

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file_handle:
        payload = json.load(file_handle)

    if not isinstance(payload, dict):
        raise ValueError(
            "The JSON file must contain one object."
        )

    return payload


def write_partition_audit(
    path: str | Path,
    audit: PartitionAuditManifest,
) -> Path:
    """Atomically persist a partition audit manifest."""

    return write_json_atomic(
        path,
        audit.to_dict(),
    )


def read_partition_audit(
    path: str | Path,
) -> PartitionAuditManifest:
    """Read and validate a partition audit manifest."""

    return PartitionAuditManifest.from_dict(
        _read_json_object(path)
    )


def write_partition_checkpoint(
    path: str | Path,
    checkpoint: PartitionCheckpoint,
) -> Path:
    """Atomically persist a partition checkpoint."""

    return write_json_atomic(
        path,
        checkpoint.to_dict(),
    )


def read_partition_checkpoint(
    path: str | Path,
) -> PartitionCheckpoint:
    """Read and validate a partition checkpoint."""

    return PartitionCheckpoint.from_dict(
        _read_json_object(path)
    )


def complete_partition_audit(
    audit: PartitionAuditManifest,
    *,
    root_reachable_count: int,
    root_unreachable_count: int,
    isomorphic_duplicate_count: int,
    strict_pruned_count: int,
    dynamic_evaluation_count: int,
    output_record_count: int,
    output_file: str | Path,
    relative_to: str | Path | None = None,
) -> PartitionAuditManifest:
    """Finalize an audit and attach the output-file checksum."""

    output_path = Path(output_file)

    if not output_path.is_file():
        raise ValueError(
            f"Partition output file does not exist: {output_path}."
        )

    if relative_to is None:
        stored_output_file = output_path.as_posix()
    else:
        stored_output_file = output_path.relative_to(
            Path(relative_to)
        ).as_posix()

    return replace(
        audit,
        processed_count=audit.candidate_count,
        root_reachable_count=root_reachable_count,
        root_unreachable_count=root_unreachable_count,
        isomorphic_duplicate_count=(
            isomorphic_duplicate_count
        ),
        strict_pruned_count=strict_pruned_count,
        dynamic_evaluation_count=(
            dynamic_evaluation_count
        ),
        output_record_count=output_record_count,
        completion_status="complete",
        output_file=stored_output_file,
        output_sha256=sha256_file(output_path),
    )


def verify_partition_output(
    audit: PartitionAuditManifest,
    base_directory: str | Path | None = None,
) -> bool:
    """Verify that a partition output still matches its recorded checksum."""

    if (
        audit.output_file is None
        or audit.output_sha256 is None
    ):
        return False

    output_path = Path(audit.output_file)

    if not output_path.is_absolute():
        if base_directory is None:
            return False

        output_path = Path(base_directory) / output_path

    if not output_path.is_file():
        return False

    return sha256_file(output_path) == audit.output_sha256


def validate_partition_audit_set(
    expected_partitions: Iterable[CombinationPartition],
    audits: Iterable[PartitionAuditManifest],
    *,
    require_complete: bool = True,
    base_directory: str | Path | None = None,
) -> None:
    """Check missing, duplicate, inconsistent, or corrupted partitions."""

    expected_partition_list = tuple(expected_partitions)
    audit_list = tuple(audits)

    expected_by_id = {
        partition.partition_id: partition
        for partition in expected_partition_list
    }

    audit_by_id = {
        audit.partition_id: audit
        for audit in audit_list
    }

    if len(expected_by_id) != len(expected_partition_list):
        raise ValueError(
            "Expected partition definitions contain duplicate IDs."
        )

    if len(audit_by_id) != len(audit_list):
        raise ValueError(
            "Audit manifests contain duplicate partition IDs."
        )

    expected_ids = set(expected_by_id)
    audit_ids = set(audit_by_id)

    missing_ids = sorted(expected_ids - audit_ids)
    unexpected_ids = sorted(audit_ids - expected_ids)

    if missing_ids:
        raise ValueError(
            "Missing partition audits: "
            + ", ".join(missing_ids)
        )

    if unexpected_ids:
        raise ValueError(
            "Unexpected partition audits: "
            + ", ".join(unexpected_ids)
        )

    reference_rule_versions: RuleVersions | None = None

    for partition_id in sorted(expected_ids):
        partition = expected_by_id[partition_id]
        audit = audit_by_id[partition_id]

        expected_metadata = (
            partition.configuration_id,
            partition.configuration.node_count,
            partition.configuration.configuration_tuple,
            partition.edge_count,
            partition.allowed_edge_count,
            partition.candidate_rank_start,
            partition.candidate_rank_end,
            partition.total_candidate_count,
        )

        actual_metadata = (
            audit.configuration_id,
            audit.node_count,
            audit.configuration_tuple,
            audit.edge_count,
            audit.allowed_edge_count,
            audit.candidate_rank_start,
            audit.candidate_rank_end,
            audit.total_candidate_count,
        )

        if actual_metadata != expected_metadata:
            raise ValueError(
                f"Partition metadata mismatch for {partition_id}."
            )

        if reference_rule_versions is None:
            reference_rule_versions = audit.rule_versions
        elif audit.rule_versions != reference_rule_versions:
            raise ValueError(
                "Partition audits use inconsistent rule versions."
            )

        if require_complete:
            if audit.completion_status != "complete":
                raise ValueError(
                    f"Partition {partition_id} is not complete."
                )

            if (
                base_directory is not None
                and not verify_partition_output(
                    audit,
                    base_directory=base_directory,
                )
            ):
                raise ValueError(
                    f"Partition output checksum failed for "
                    f"{partition_id}."
                )