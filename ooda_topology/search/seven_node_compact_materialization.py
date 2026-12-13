"""Compact seven-node structural feature materialization.

This stage reads the verified exact-search checkpoints produced by
``seven_node_exact_search``. For every layer-preserving canonical topology it
computes exact single-edge reachability robustness and an exact labelled
``grounded Laplacian`` code. Results are written as fixed-width, resumable
binary feature shards.

The labelled dynamics code is not yet canonical under arbitrary follower
permutations. Its exact unique count is therefore a safe upper bound on the
number of final global dynamics-equivalence classes.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import multiprocessing
import os
import struct
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np

from ooda_topology.search.seven_node_exact_search import (
    DEFAULT_SEVEN_NODE_PARTITION_SIZE,
    EXPECTED_SEVEN_NODE_PROFILE_COUNT,
    ExactSearchPartitionTask,
    build_exact_search_partition_tasks,
    iter_exact_partition_records,
    load_resumed_partition_result,
    read_exact_partition_header,
)
from ooda_topology.search.seven_node_fast_backend import (
    build_seven_node_bitmask_kernel,
)

SEVEN_NODE_COMPACT_MATERIALIZATION_VERSION: Final[str] = (
    "seven-node-compact-materialization-1.0.0"
)
DEFAULT_SEVEN_NODE_FEATURE_WORKERS: Final[int] = 8
EXPECTED_SEVEN_NODE_CANONICAL_TOPOLOGY_COUNT: Final[int] = 49_757_347
EXPECTED_SEVEN_NODE_PARTITION_COUNT: Final[int] = 1_262

_FEATURE_MAGIC: Final[bytes] = b"N7FEAT01"
_FEATURE_FORMAT_VERSION: Final[int] = 1
_FEATURE_HEADER_STRUCT: Final[struct.Struct] = struct.Struct(
    "<8sIIIIQQQ32s"
)
_FEATURE_RECORD_STRUCT: Final[struct.Struct] = struct.Struct(
    "<IHBBBBQQ"
)
_FEATURE_NUMPY_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("canonical_mask", "<u4"),
        ("equivalent_labeled_count", "<u2"),
        ("single_edge_survive_count", "u1"),
        ("single_edge_survival_total", "u1"),
        ("effective_single_edge_survive_count", "u1"),
        ("effective_single_edge_survival_total", "u1"),
        ("reduced_rank", "<u8"),
        ("raw_dynamics_code", "<u8"),
    ],
    align=False,
)

if _FEATURE_NUMPY_DTYPE.itemsize != _FEATURE_RECORD_STRUCT.size:
    raise RuntimeError("The NumPy feature dtype disagrees with the binary format.")


@dataclass(frozen=True, slots=True)
class CompactFeatureRecord:
    """One exact compact topology feature record."""

    canonical_mask: int
    equivalent_labeled_count: int
    single_edge_survive_count: int
    single_edge_survival_total: int
    effective_single_edge_survive_count: int
    effective_single_edge_survival_total: int
    reduced_rank: int
    raw_dynamics_code: int

    def __post_init__(self) -> None:
        """Reject malformed compact feature records."""

        if not 0 <= self.canonical_mask < (1 << 27):
            raise ValueError("canonical_mask exceeds the seven-node range.")
        if not 1 <= self.equivalent_labeled_count <= 24:
            raise ValueError("Unexpected layer-preserving orbit size.")
        if not 0 <= self.single_edge_survive_count <= 27:
            raise ValueError("Full robustness count is outside its range.")
        if not 0 <= self.single_edge_survival_total <= 27:
            raise ValueError("Full robustness total is outside its range.")
        if not 0 <= self.effective_single_edge_survive_count <= 27:
            raise ValueError("Effective robustness count is outside its range.")
        if not 0 <= self.effective_single_edge_survival_total <= 27:
            raise ValueError("Effective robustness total is outside its range.")
        if self.single_edge_survive_count > self.single_edge_survival_total:
            raise ValueError("Full robustness count exceeds its total.")
        if (
            self.effective_single_edge_survive_count
            > self.effective_single_edge_survival_total
        ):
            raise ValueError("Effective robustness count exceeds its total.")
        if self.reduced_rank < 0:
            raise ValueError("reduced_rank must be non-negative.")
        if not 0 <= self.raw_dynamics_code < (1 << 42):
            raise ValueError("raw_dynamics_code exceeds the six-follower range.")


@dataclass(frozen=True, slots=True)
class CompactFeaturePartitionResult:
    """Verified result for one compact feature checkpoint."""

    partition_id: str
    configuration_id: str
    edge_count: int
    rank_start: int
    rank_end: int
    topology_count: int
    full_survive_sum: int
    full_total_sum: int
    effective_survive_sum: int
    effective_total_sum: int
    source_records_sha256: str
    feature_records_sha256: str
    feature_records_path: str
    audit_path: str
    compact_file_bytes: int
    status: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate one feature-partition result."""

        if self.status not in {"computed", "resumed"}:
            raise ValueError("status must be computed or resumed.")
        if self.topology_count < 0:
            raise ValueError("topology_count cannot be negative.")
        if self.full_survive_sum > self.full_total_sum:
            raise ValueError("Full robustness sums are inconsistent.")
        if self.effective_survive_sum > self.effective_total_sum:
            raise ValueError("Effective robustness sums are inconsistent.")
        for digest in (
            self.source_records_sha256,
            self.feature_records_sha256,
        ):
            if len(digest) != 64:
                raise ValueError("SHA-256 digests must have 64 characters.")


@dataclass(frozen=True, slots=True)
class CompactMaterializationProgress:
    """One parent-process compact-materialization progress event."""

    completed_partition_count: int
    total_partition_count: int
    computed_partition_count: int
    resumed_partition_count: int
    materialized_topology_count: int
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate aggregate progress fields."""

        if not 0 < self.completed_partition_count <= self.total_partition_count:
            raise ValueError("Completed partition count is inconsistent.")
        if (
            self.computed_partition_count
            + self.resumed_partition_count
            != self.completed_partition_count
        ):
            raise ValueError("Computed and resumed counts do not conserve.")
        if self.materialized_topology_count < 0:
            raise ValueError("Materialized topology count cannot be negative.")
        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class CompactMaterializationSummary:
    """Global audit for compact seven-node structural features."""

    materialization_version: str
    partition_count: int
    profile_count: int
    topology_count: int
    raw_dynamic_signature_count: int
    raw_dynamic_reuse_count: int
    raw_dynamic_reuse_ratio: float
    computed_partition_count: int
    resumed_partition_count: int
    requested_worker_count: int
    execution_mode: str
    compact_feature_bytes: int
    feature_coverage_passed: bool
    raw_signature_count_complete: bool
    formal_library_materialized: bool
    metrics_complete: bool
    pareto_complete: bool
    elapsed_seconds: float
    workspace: str
    profile_table_path: str
    global_audit_path: str
    raw_signature_path: str

    def __post_init__(self) -> None:
        """Validate global materialization conservation and boundaries."""

        if self.materialization_version != (
            SEVEN_NODE_COMPACT_MATERIALIZATION_VERSION
        ):
            raise ValueError("Unexpected compact materialization version.")
        if self.partition_count != EXPECTED_SEVEN_NODE_PARTITION_COUNT:
            raise ValueError("Seven-node partition coverage changed.")
        if self.profile_count != EXPECTED_SEVEN_NODE_PROFILE_COUNT:
            raise ValueError("Seven-node profile coverage changed.")
        if self.topology_count != EXPECTED_SEVEN_NODE_CANONICAL_TOPOLOGY_COUNT:
            raise ValueError("Seven-node canonical topology count changed.")
        if not 0 < self.raw_dynamic_signature_count <= self.topology_count:
            raise ValueError("Raw dynamics signature count is inconsistent.")
        if (
            self.raw_dynamic_signature_count
            + self.raw_dynamic_reuse_count
            != self.topology_count
        ):
            raise ValueError("Raw dynamics signature counts do not conserve.")
        if not 0.0 <= self.raw_dynamic_reuse_ratio < 1.0:
            raise ValueError("Raw dynamics reuse ratio is outside [0, 1).")
        if (
            self.computed_partition_count
            + self.resumed_partition_count
            != self.partition_count
        ):
            raise ValueError("Partition statuses do not conserve.")
        if self.execution_mode not in {
            "parallel",
            "sequential",
            "resumed_only",
        }:
            raise ValueError("Unexpected compact materialization mode.")
        if not self.feature_coverage_passed:
            raise ValueError("Compact feature coverage is incomplete.")
        if not self.raw_signature_count_complete:
            raise ValueError("Raw dynamics signature count is incomplete.")
        if self.formal_library_materialized:
            raise ValueError("This step must not claim the formal library.")
        if self.metrics_complete or self.pareto_complete:
            raise ValueError("This stage cannot claim later-stage completion.")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes atomically in the destination directory."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        temporary_file.write(payload)
        temporary_file.flush()
        os.fsync(temporary_file.fileno())

    os.replace(temporary_path, path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    """Write deterministic JSON atomically."""

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, object]],
) -> None:
    """Write deterministic UTF-8 CSV atomically."""

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


def _file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest for one file."""

    digest = hashlib.sha256()

    with path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


def _feature_partition_paths(
    workspace: Path,
    task: ExactSearchPartitionTask,
) -> tuple[Path, Path]:
    """Return deterministic compact feature and audit paths."""

    directory = (
        workspace
        / "partitions"
        / task.configuration_id
        / f"edge_count={task.edge_count:02d}"
    )
    return (
        directory / f"{task.partition_id}.features.bin",
        directory / f"{task.partition_id}.features.json",
    )


def _build_outgoing_masks(
    edge_mask: int,
    *,
    edge_sources: tuple[int, ...],
    edge_target_bits: tuple[int, ...],
    node_count: int,
) -> list[int]:
    """Build compact outgoing adjacency masks for one topology."""

    outgoing_masks = [0] * node_count
    remaining = edge_mask

    while remaining:
        edge_bit = remaining & -remaining
        edge_index = edge_bit.bit_length() - 1
        outgoing_masks[edge_sources[edge_index]] |= edge_target_bits[edge_index]
        remaining ^= edge_bit

    return outgoing_masks


def _target_reachable_after_edge_deletion(
    *,
    outgoing_masks: Sequence[int],
    root_index: int,
    source_index: int,
    target_bit: int,
) -> bool:
    """Test whether one deleted edge's target remains root reachable.

    Removing a single edge can destroy full root reachability only by making
    that edge's target unreachable. If the target remains reachable, every
    original suffix path starting at the target is still available, so every
    other vertex remains reachable as well.
    """

    visited = 1 << root_index

    while True:
        expanded = visited
        frontier = visited

        while frontier:
            node_bit = frontier & -frontier
            node_index = node_bit.bit_length() - 1
            outgoing = outgoing_masks[node_index]

            if node_index == source_index:
                outgoing &= ~target_bit

            expanded |= outgoing
            frontier ^= node_bit

        if expanded & target_bit:
            return True

        if expanded == visited:
            return False

        visited = expanded


def single_edge_survival_counts(
    *,
    edge_mask: int,
    edge_sources: tuple[int, ...],
    edge_target_bits: tuple[int, ...],
    root_index: int,
    node_count: int,
) -> tuple[int, int, int, int]:
    """Return exact full and root-input-excluded single-edge robustness counts."""

    outgoing_masks = _build_outgoing_masks(
        edge_mask,
        edge_sources=edge_sources,
        edge_target_bits=edge_target_bits,
        node_count=node_count,
    )
    root_bit = 1 << root_index
    full_total = edge_mask.bit_count()
    effective_total = 0
    effective_survive = 0
    root_input_count = 0
    remaining = edge_mask

    while remaining:
        edge_bit = remaining & -remaining
        edge_index = edge_bit.bit_length() - 1
        target_bit = edge_target_bits[edge_index]

        if target_bit == root_bit:
            root_input_count += 1
        else:
            effective_total += 1

            if _target_reachable_after_edge_deletion(
                outgoing_masks=outgoing_masks,
                root_index=root_index,
                source_index=edge_sources[edge_index],
                target_bit=target_bit,
            ):
                effective_survive += 1

        remaining ^= edge_bit

    full_survive = effective_survive + root_input_count

    if effective_total + root_input_count != full_total:
        raise RuntimeError("Single-edge robustness totals do not conserve.")

    return (
        full_survive,
        full_total,
        effective_survive,
        effective_total,
    )


def build_raw_dynamics_edge_bits(
    *,
    node_order: tuple[str, ...],
    root_node: str,
    allowed_edges: tuple[tuple[str, str], ...],
) -> tuple[int, ...]:
    """Build exact 42-bit grounded-dynamics contributions for allowed edges."""

    follower_nodes = tuple(node for node in node_order if node != root_node)

    if len(follower_nodes) != 6:
        raise ValueError("A seven-node dynamics code requires six followers.")

    follower_index = {
        node: index
        for index, node in enumerate(follower_nodes)
    }
    contributions: list[int] = []

    for source, target in allowed_edges:
        if target == root_node:
            contributions.append(0)
            continue

        target_index = follower_index[target]
        row_offset = 7 * target_index

        if source == root_node:
            contributions.append(1 << (row_offset + 6))
        else:
            contributions.append(
                1 << (row_offset + follower_index[source])
            )

    return tuple(contributions)


def raw_dynamics_code_from_mask(
    edge_mask: int,
    dynamic_edge_bits: tuple[int, ...],
) -> int:
    """Return the exact labelled grounded-dynamics code for one edge mask."""

    code = 0
    remaining = edge_mask

    while remaining:
        edge_bit = remaining & -remaining
        edge_index = edge_bit.bit_length() - 1
        code |= dynamic_edge_bits[edge_index]
        remaining ^= edge_bit

    return code


def decode_raw_dynamics_code(raw_code: int) -> tuple[tuple[int, ...], ...]:
    """Decode a 42-bit code into the exact six-by-six grounded Laplacian."""

    if not 0 <= raw_code < (1 << 42):
        raise ValueError("raw_code exceeds the six-follower range.")

    rows: list[tuple[int, ...]] = []

    for row_index in range(6):
        block = (raw_code >> (7 * row_index)) & 0x7F
        follower_inputs = block & 0x3F
        root_input = (block >> 6) & 1
        diagonal = follower_inputs.bit_count() + root_input
        row = []

        for column_index in range(6):
            if column_index == row_index:
                row.append(diagonal)
            elif follower_inputs & (1 << column_index):
                row.append(-1)
            else:
                row.append(0)

        rows.append(tuple(row))

    return tuple(rows)


def _build_feature_header(
    *,
    task: ExactSearchPartitionTask,
    record_count: int,
    source_records_sha256: str,
) -> bytes:
    """Build one fixed-width compact feature header."""

    return _FEATURE_HEADER_STRUCT.pack(
        _FEATURE_MAGIC,
        _FEATURE_FORMAT_VERSION,
        task.edge_count,
        task.allowed_edge_count,
        0,
        task.rank_start,
        task.rank_end,
        record_count,
        bytes.fromhex(source_records_sha256),
    )


def read_compact_feature_header(path: Path) -> dict[str, int | str]:
    """Read and validate one compact feature header."""

    with path.open("rb") as file_handle:
        payload = file_handle.read(_FEATURE_HEADER_STRUCT.size)

    if len(payload) != _FEATURE_HEADER_STRUCT.size:
        raise ValueError("Compact feature file is truncated.")

    (
        magic,
        format_version,
        edge_count,
        allowed_edge_count,
        reserved,
        rank_start,
        rank_end,
        record_count,
        source_digest_bytes,
    ) = _FEATURE_HEADER_STRUCT.unpack(payload)

    if magic != _FEATURE_MAGIC or format_version != _FEATURE_FORMAT_VERSION:
        raise ValueError("Unexpected compact feature format.")
    if reserved != 0:
        raise ValueError("Compact feature reserved field is nonzero.")
    if rank_end <= rank_start:
        raise ValueError("Compact feature rank interval is invalid.")
    if not 6 <= edge_count <= allowed_edge_count <= 27:
        raise ValueError("Compact feature edge counts are invalid.")

    expected_size = (
        _FEATURE_HEADER_STRUCT.size
        + record_count * _FEATURE_RECORD_STRUCT.size
    )

    if path.stat().st_size != expected_size:
        raise ValueError("Compact feature file size is inconsistent.")

    return {
        "edge_count": edge_count,
        "allowed_edge_count": allowed_edge_count,
        "rank_start": rank_start,
        "rank_end": rank_end,
        "record_count": record_count,
        "source_records_sha256": source_digest_bytes.hex(),
    }


def iter_compact_feature_records(path: Path) -> Iterator[CompactFeatureRecord]:
    """Stream validated compact feature records."""

    header = read_compact_feature_header(path)
    previous_mask = -1

    with path.open("rb") as file_handle:
        file_handle.seek(_FEATURE_HEADER_STRUCT.size)

        for _ in range(int(header["record_count"])):
            payload = file_handle.read(_FEATURE_RECORD_STRUCT.size)

            if len(payload) != _FEATURE_RECORD_STRUCT.size:
                raise ValueError("Compact feature record is truncated.")

            record = CompactFeatureRecord(*_FEATURE_RECORD_STRUCT.unpack(payload))

            if record.canonical_mask <= previous_mask:
                raise ValueError("Compact feature records are not sorted and unique.")
            if not (
                int(header["rank_start"])
                <= record.reduced_rank
                < int(header["rank_end"])
            ):
                raise ValueError("Compact feature rank lies outside its partition.")

            previous_mask = record.canonical_mask
            yield record


def _load_resumed_feature_result(
    task: ExactSearchPartitionTask,
    *,
    source_records_sha256: str,
    feature_path: Path,
    audit_path: Path,
) -> CompactFeaturePartitionResult | None:
    """Load one valid completed compact feature checkpoint."""

    if not feature_path.is_file() or not audit_path.is_file():
        return None

    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        feature_digest = _file_sha256(feature_path)
        header = read_compact_feature_header(feature_path)
        expected = {
            "materialization_version": (
                SEVEN_NODE_COMPACT_MATERIALIZATION_VERSION
            ),
            "partition_id": task.partition_id,
            "configuration_id": task.configuration_id,
            "edge_count": task.edge_count,
            "allowed_edge_count": task.allowed_edge_count,
            "rank_start": task.rank_start,
            "rank_end": task.rank_end,
            "source_records_sha256": source_records_sha256,
            "feature_records_sha256": feature_digest,
            "status": "complete",
        }

        if any(audit.get(key) != value for key, value in expected.items()):
            return None

        if header["source_records_sha256"] != source_records_sha256:
            return None
        if int(header["edge_count"]) != task.edge_count:
            return None
        if int(header["allowed_edge_count"]) != task.allowed_edge_count:
            return None
        if int(header["rank_start"]) != task.rank_start:
            return None
        if int(header["rank_end"]) != task.rank_end:
            return None

        topology_count = int(header["record_count"])
        full_survive_sum = int(audit["full_survive_sum"])
        full_total_sum = int(audit["full_total_sum"])
        effective_survive_sum = int(audit["effective_survive_sum"])
        effective_total_sum = int(audit["effective_total_sum"])

        if int(audit.get("topology_count", -1)) != topology_count:
            return None
        if full_total_sum != task.edge_count * topology_count:
            return None
        if not 0 <= full_survive_sum <= full_total_sum:
            return None
        if not 0 <= effective_total_sum <= full_total_sum:
            return None
        if not 0 <= effective_survive_sum <= effective_total_sum:
            return None

        return CompactFeaturePartitionResult(
            partition_id=task.partition_id,
            configuration_id=task.configuration_id,
            edge_count=task.edge_count,
            rank_start=task.rank_start,
            rank_end=task.rank_end,
            topology_count=topology_count,
            full_survive_sum=full_survive_sum,
            full_total_sum=full_total_sum,
            effective_survive_sum=effective_survive_sum,
            effective_total_sum=effective_total_sum,
            source_records_sha256=source_records_sha256,
            feature_records_sha256=feature_digest,
            feature_records_path=str(feature_path),
            audit_path=str(audit_path),
            compact_file_bytes=feature_path.stat().st_size,
            status="resumed",
            elapsed_seconds=0.0,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ):
        return None


def run_compact_feature_partition(
    task: ExactSearchPartitionTask,
    *,
    source_workspace: Path,
    feature_workspace: Path,
) -> CompactFeaturePartitionResult:
    """Run or resume one exact compact structural feature partition."""

    source_result = load_resumed_partition_result(
        task,
        workspace=source_workspace,
    )

    if source_result is None:
        raise RuntimeError(
            f"Missing or invalid exact source checkpoint {task.partition_id}."
        )

    source_path = Path(source_result.records_path)
    source_header = read_exact_partition_header(source_path)
    feature_path, audit_path = _feature_partition_paths(
        feature_workspace,
        task,
    )
    resumed = _load_resumed_feature_result(
        task,
        source_records_sha256=source_result.records_sha256,
        feature_path=feature_path,
        audit_path=audit_path,
    )

    if resumed is not None:
        return resumed

    start_time = perf_counter()
    kernel = build_seven_node_bitmask_kernel(task.configuration_tuple)
    root_node = kernel.configuration.root_node
    dynamic_edge_bits = build_raw_dynamics_edge_bits(
        node_order=kernel.node_order,
        root_node=root_node,
        allowed_edges=kernel.allowed_edges,
    )
    header = _build_feature_header(
        task=task,
        record_count=source_header["record_count"],
        source_records_sha256=source_result.records_sha256,
    )
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    full_survive_sum = 0
    full_total_sum = 0
    effective_survive_sum = 0
    effective_total_sum = 0
    record_count = 0
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=feature_path.parent,
            prefix=f".{feature_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(header)

            for source_record in iter_exact_partition_records(source_path):
                (
                    full_survive,
                    full_total,
                    effective_survive,
                    effective_total,
                ) = single_edge_survival_counts(
                    edge_mask=source_record.canonical_mask,
                    edge_sources=kernel.edge_sources,
                    edge_target_bits=kernel.edge_target_bits,
                    root_index=kernel.root_index,
                    node_count=kernel.configuration.node_count,
                )
                raw_code = raw_dynamics_code_from_mask(
                    source_record.canonical_mask,
                    dynamic_edge_bits,
                )
                record = CompactFeatureRecord(
                    canonical_mask=source_record.canonical_mask,
                    equivalent_labeled_count=(
                        source_record.equivalent_labeled_count
                    ),
                    single_edge_survive_count=full_survive,
                    single_edge_survival_total=full_total,
                    effective_single_edge_survive_count=effective_survive,
                    effective_single_edge_survival_total=effective_total,
                    reduced_rank=source_record.reduced_rank,
                    raw_dynamics_code=raw_code,
                )
                temporary_file.write(
                    _FEATURE_RECORD_STRUCT.pack(*asdict(record).values())
                )
                full_survive_sum += full_survive
                full_total_sum += full_total
                effective_survive_sum += effective_survive
                effective_total_sum += effective_total
                record_count += 1

            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        if record_count != source_header["record_count"]:
            raise RuntimeError("Compact feature source record count changed.")

        os.replace(temporary_path, feature_path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    feature_digest = _file_sha256(feature_path)
    elapsed_seconds = perf_counter() - start_time
    audit: dict[str, object] = {
        "materialization_version": (
            SEVEN_NODE_COMPACT_MATERIALIZATION_VERSION
        ),
        "partition_id": task.partition_id,
        "configuration_id": task.configuration_id,
        "configuration_tuple": list(task.configuration_tuple),
        "edge_count": task.edge_count,
        "allowed_edge_count": task.allowed_edge_count,
        "rank_start": task.rank_start,
        "rank_end": task.rank_end,
        "topology_count": record_count,
        "full_survive_sum": full_survive_sum,
        "full_total_sum": full_total_sum,
        "effective_survive_sum": effective_survive_sum,
        "effective_total_sum": effective_total_sum,
        "source_records_sha256": source_result.records_sha256,
        "feature_records_sha256": feature_digest,
        "compact_file_bytes": feature_path.stat().st_size,
        "elapsed_seconds": elapsed_seconds,
        "status": "complete",
    }
    _atomic_write_json(audit_path, audit)
    verified_header = read_compact_feature_header(feature_path)

    if int(verified_header["record_count"]) != record_count:
        raise RuntimeError("Written compact feature verification failed.")

    return CompactFeaturePartitionResult(
        partition_id=task.partition_id,
        configuration_id=task.configuration_id,
        edge_count=task.edge_count,
        rank_start=task.rank_start,
        rank_end=task.rank_end,
        topology_count=record_count,
        full_survive_sum=full_survive_sum,
        full_total_sum=full_total_sum,
        effective_survive_sum=effective_survive_sum,
        effective_total_sum=effective_total_sum,
        source_records_sha256=source_result.records_sha256,
        feature_records_sha256=feature_digest,
        feature_records_path=str(feature_path),
        audit_path=str(audit_path),
        compact_file_bytes=feature_path.stat().st_size,
        status="computed",
        elapsed_seconds=elapsed_seconds,
    )


def _feature_worker_entry(
    payload: tuple[ExactSearchPartitionTask, str, str],
) -> CompactFeaturePartitionResult:
    """Pickle-safe feature materialization worker entry point."""

    task, source_workspace, feature_workspace = payload
    return run_compact_feature_partition(
        task,
        source_workspace=Path(source_workspace),
        feature_workspace=Path(feature_workspace),
    )


def run_compact_feature_partitions(
    tasks: tuple[ExactSearchPartitionTask, ...],
    *,
    source_workspace: Path,
    feature_workspace: Path,
    worker_count: int,
    progress_callback: (
        Callable[[CompactMaterializationProgress], None] | None
    ) = None,
) -> tuple[CompactFeaturePartitionResult, ...]:
    """Run all compact feature partitions with deterministic resume."""

    if not tasks:
        raise ValueError("At least one exact partition task is required.")
    if type(worker_count) is not int or worker_count <= 0:
        raise ValueError("worker_count must be a positive integer.")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None.")

    start_time = perf_counter()
    result_by_id: dict[str, CompactFeaturePartitionResult] = {}
    missing_tasks: list[ExactSearchPartitionTask] = []
    computed_count = 0
    resumed_count = 0
    topology_count = 0

    def report_progress() -> None:
        if progress_callback is None or not result_by_id:
            return
        progress_callback(
            CompactMaterializationProgress(
                completed_partition_count=len(result_by_id),
                total_partition_count=len(tasks),
                computed_partition_count=computed_count,
                resumed_partition_count=resumed_count,
                materialized_topology_count=topology_count,
                elapsed_seconds=perf_counter() - start_time,
            )
        )

    for task in tasks:
        source_result = load_resumed_partition_result(
            task,
            workspace=source_workspace,
        )

        if source_result is None:
            raise RuntimeError(
                f"Invalid exact source checkpoint {task.partition_id}."
            )

        feature_path, audit_path = _feature_partition_paths(
            feature_workspace,
            task,
        )
        resumed = _load_resumed_feature_result(
            task,
            source_records_sha256=source_result.records_sha256,
            feature_path=feature_path,
            audit_path=audit_path,
        )

        if resumed is None:
            missing_tasks.append(task)
            continue

        result_by_id[task.partition_id] = resumed
        resumed_count += 1
        topology_count += resumed.topology_count

    if resumed_count:
        report_progress()

    active_worker_count = min(worker_count, max(1, len(missing_tasks)))

    if missing_tasks and active_worker_count == 1:
        for task in missing_tasks:
            result = run_compact_feature_partition(
                task,
                source_workspace=source_workspace,
                feature_workspace=feature_workspace,
            )
            result_by_id[result.partition_id] = result
            computed_count += 1
            topology_count += result.topology_count
            report_progress()
    elif missing_tasks:
        spawn_context = multiprocessing.get_context("spawn")

        with ProcessPoolExecutor(
            max_workers=active_worker_count,
            mp_context=spawn_context,
        ) as executor:
            future_to_task = {
                executor.submit(
                    _feature_worker_entry,
                    (
                        task,
                        str(source_workspace),
                        str(feature_workspace),
                    ),
                ): task
                for task in missing_tasks
            }

            for future in as_completed(future_to_task):
                task = future_to_task[future]

                try:
                    result = future.result()
                except Exception as error:
                    for pending in future_to_task:
                        pending.cancel()
                    raise RuntimeError(
                        f"Compact materialization failed for {task.partition_id}."
                    ) from error

                result_by_id[result.partition_id] = result
                computed_count += 1
                topology_count += result.topology_count
                report_progress()

    if len(result_by_id) != len(tasks):
        raise RuntimeError("Compact feature partition coverage is incomplete.")

    return tuple(result_by_id[task.partition_id] for task in tasks)


def _feature_numpy_view(path: Path) -> np.memmap:
    """Return a read-only structured NumPy view over one feature shard."""

    header = read_compact_feature_header(path)
    return np.memmap(
        path,
        dtype=_FEATURE_NUMPY_DTYPE,
        mode="r",
        offset=_FEATURE_HEADER_STRUCT.size,
        shape=(int(header["record_count"]),),
    )


def build_exact_raw_dynamic_signature_file(
    results: Sequence[CompactFeaturePartitionResult],
    *,
    workspace: Path,
) -> tuple[Path, int, str]:
    """Build the exact sorted unique labelled dynamics-code array."""

    if not results:
        raise ValueError("At least one compact feature result is required.")

    global_directory = workspace / "global"
    global_directory.mkdir(parents=True, exist_ok=True)
    final_path = global_directory / "raw_dynamic_signatures.npy"
    audit_path = global_directory / "raw_dynamic_signatures.json"
    manifest_digest = sha256(
        json.dumps(
            [
                {
                    "partition_id": result.partition_id,
                    "feature_records_sha256": result.feature_records_sha256,
                }
                for result in results
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    if final_path.is_file() and audit_path.is_file():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            loaded = np.load(final_path, mmap_mode="r", allow_pickle=False)
            digest = _file_sha256(final_path)

            if (
                audit.get("materialization_version")
                == SEVEN_NODE_COMPACT_MATERIALIZATION_VERSION
                and audit.get("feature_manifest_sha256") == manifest_digest
                and audit.get("raw_signature_file_sha256") == digest
                and audit.get("raw_signature_count") == int(loaded.size)
                and loaded.dtype == np.dtype("<u8")
                and (
                    loaded.size == 0
                    or bool(np.all(loaded[1:] > loaded[:-1]))
                )
            ):
                return final_path, int(loaded.size), digest
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
        ):
            pass

    topology_count = sum(result.topology_count for result in results)
    staging_path = global_directory / ".raw_dynamic_codes.uint64.tmp"
    staging = np.memmap(
        staging_path,
        dtype="<u8",
        mode="w+",
        shape=(topology_count,),
    )
    write_start = 0

    try:
        for result in results:
            view = _feature_numpy_view(Path(result.feature_records_path))
            write_stop = write_start + result.topology_count
            staging[write_start:write_stop] = view["raw_dynamics_code"]
            write_start = write_stop
            del view

        if write_start != topology_count:
            raise RuntimeError("Raw dynamics staging count is incomplete.")

        staging.flush()
        unique_codes = np.unique(staging)
        temporary_npy = global_directory / ".raw_dynamic_signatures.npy.tmp"

        with temporary_npy.open("wb") as file_handle:
            np.save(file_handle, unique_codes, allow_pickle=False)
            file_handle.flush()
            os.fsync(file_handle.fileno())

        os.replace(temporary_npy, final_path)
    finally:
        del staging
        if staging_path.exists():
            staging_path.unlink()

    signature_digest = _file_sha256(final_path)
    signature_count = int(unique_codes.size)
    audit = {
        "materialization_version": (
            SEVEN_NODE_COMPACT_MATERIALIZATION_VERSION
        ),
        "feature_manifest_sha256": manifest_digest,
        "topology_count": topology_count,
        "raw_signature_count": signature_count,
        "raw_reuse_count": topology_count - signature_count,
        "raw_reuse_ratio": (
            (topology_count - signature_count) / topology_count
        ),
        "raw_signature_file_sha256": signature_digest,
        "status": "complete",
    }
    _atomic_write_json(audit_path, audit)
    return final_path, signature_count, signature_digest


def _profile_rows(
    tasks: Sequence[ExactSearchPartitionTask],
    results: Sequence[CompactFeaturePartitionResult],
) -> list[dict[str, object]]:
    """Build exact compact-feature summaries for all 404 profiles."""

    grouped: dict[
        tuple[str, int],
        list[tuple[ExactSearchPartitionTask, CompactFeaturePartitionResult]],
    ] = defaultdict(list)

    for task, result in zip(tasks, results, strict=True):
        grouped[task.profile_key].append((task, result))

    rows: list[dict[str, object]] = []

    for profile_key in sorted(grouped):
        pairs = sorted(
            grouped[profile_key],
            key=lambda pair: pair[0].partition_index,
        )
        first_task = pairs[0][0]
        profile_topology_count = sum(pair[1].topology_count for pair in pairs)
        full_survive_sum = sum(pair[1].full_survive_sum for pair in pairs)
        full_total_sum = sum(pair[1].full_total_sum for pair in pairs)
        effective_survive_sum = sum(
            pair[1].effective_survive_sum for pair in pairs
        )
        effective_total_sum = sum(
            pair[1].effective_total_sum for pair in pairs
        )
        rows.append(
            {
                "configuration_id": first_task.configuration_id,
                "configuration_tuple": json.dumps(
                    first_task.configuration_tuple,
                    separators=(",", ":"),
                ),
                "edge_count": first_task.edge_count,
                "allowed_edge_count": first_task.allowed_edge_count,
                "partition_count": len(pairs),
                "canonical_topology_count": profile_topology_count,
                "full_survive_sum": full_survive_sum,
                "full_total_sum": full_total_sum,
                "effective_survive_sum": effective_survive_sum,
                "effective_total_sum": effective_total_sum,
                "mean_single_edge_survival_rate": (
                    full_survive_sum / full_total_sum
                    if full_total_sum
                    else 0.0
                ),
                "mean_effective_single_edge_survival_rate": (
                    effective_survive_sum / effective_total_sum
                    if effective_total_sum
                    else 0.0
                ),
            }
        )

    if len(rows) != EXPECTED_SEVEN_NODE_PROFILE_COUNT:
        raise RuntimeError("Compact feature profile coverage is incomplete.")

    return rows


def run_complete_seven_node_compact_materialization(
    *,
    project_root: Path,
    worker_count: int = DEFAULT_SEVEN_NODE_FEATURE_WORKERS,
    partition_size: int = DEFAULT_SEVEN_NODE_PARTITION_SIZE,
    progress_callback: (
        Callable[[CompactMaterializationProgress], None] | None
    ) = None,
) -> CompactMaterializationSummary:
    """Materialize, resume, verify, and summarize all compact features."""

    if not project_root.is_dir():
        raise ValueError("project_root must be an existing directory.")

    source_workspace = (
        project_root
        / "data"
        / "intermediate"
        / "seven_node_exact_structure_v1"
    )
    feature_workspace = (
        project_root
        / "data"
        / "intermediate"
        / "seven_node_compact_features_v1"
    )
    source_global_audit = (
        project_root
        / "results"
        / "logs"
        / "seven_node_exact_structure_search.json"
    )

    if not source_global_audit.is_file():
        raise RuntimeError("The completed seven-node exact-search audit is missing.")

    source_audit = json.loads(source_global_audit.read_text(encoding="utf-8"))

    if not all(
        source_audit.get(key) is True
        for key in (
            "partition_coverage_passed",
            "canonical_uniqueness_passed",
            "orbit_conservation_passed",
            "exact_structure_search_complete",
        )
    ):
        raise RuntimeError("The exact seven-node source search is not certified.")

    if source_audit.get("canonical_topology_count") != (
        EXPECTED_SEVEN_NODE_CANONICAL_TOPOLOGY_COUNT
    ):
        raise RuntimeError("The exact seven-node topology count changed.")

    start_time = perf_counter()
    tasks = build_exact_search_partition_tasks(partition_size=partition_size)

    if len(tasks) != EXPECTED_SEVEN_NODE_PARTITION_COUNT:
        raise RuntimeError("The exact seven-node partition plan changed.")

    results = run_compact_feature_partitions(
        tasks,
        source_workspace=source_workspace,
        feature_workspace=feature_workspace,
        worker_count=worker_count,
        progress_callback=progress_callback,
    )
    topology_count = sum(result.topology_count for result in results)

    if topology_count != EXPECTED_SEVEN_NODE_CANONICAL_TOPOLOGY_COUNT:
        raise RuntimeError("Compact feature topology coverage is incomplete.")

    profile_rows = _profile_rows(tasks, results)
    profile_table_path = (
        project_root
        / "results"
        / "tables"
        / "seven_node_compact_feature_profiles.csv"
    )
    _atomic_write_csv(
        profile_table_path,
        list(profile_rows[0]),
        profile_rows,
    )
    raw_signature_path, raw_signature_count, raw_signature_digest = (
        build_exact_raw_dynamic_signature_file(
            results,
            workspace=feature_workspace,
        )
    )
    computed_count = sum(result.status == "computed" for result in results)
    resumed_count = sum(result.status == "resumed" for result in results)
    execution_mode = (
        "resumed_only"
        if computed_count == 0
        else "sequential"
        if worker_count == 1
        else "parallel"
    )
    elapsed_seconds = perf_counter() - start_time
    global_audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_compact_feature_materialization.json"
    )
    summary = CompactMaterializationSummary(
        materialization_version=(
            SEVEN_NODE_COMPACT_MATERIALIZATION_VERSION
        ),
        partition_count=len(results),
        profile_count=len(profile_rows),
        topology_count=topology_count,
        raw_dynamic_signature_count=raw_signature_count,
        raw_dynamic_reuse_count=topology_count - raw_signature_count,
        raw_dynamic_reuse_ratio=(
            (topology_count - raw_signature_count) / topology_count
        ),
        computed_partition_count=int(computed_count),
        resumed_partition_count=int(resumed_count),
        requested_worker_count=worker_count,
        execution_mode=execution_mode,
        compact_feature_bytes=sum(
            result.compact_file_bytes for result in results
        ),
        feature_coverage_passed=True,
        raw_signature_count_complete=True,
        formal_library_materialized=False,
        metrics_complete=False,
        pareto_complete=False,
        elapsed_seconds=elapsed_seconds,
        workspace=str(feature_workspace),
        profile_table_path=str(profile_table_path),
        global_audit_path=str(global_audit_path),
        raw_signature_path=str(raw_signature_path),
    )
    payload = asdict(summary)
    payload["raw_signature_file_sha256"] = raw_signature_digest
    payload["feature_manifest_sha256"] = sha256(
        json.dumps(
            [
                {
                    "partition_id": result.partition_id,
                    "feature_records_sha256": result.feature_records_sha256,
                }
                for result in results
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    _atomic_write_json(global_audit_path, payload)
    return summary


@lru_cache(maxsize=1)
def _raw_code_permutation_maps() -> tuple[
    tuple[tuple[int, ...], tuple[int, ...]], ...
]:
    """Return all exact six-follower simultaneous permutation maps."""

    maps: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    for permutation in itertools.permutations(range(6)):
        source_map = [0] * 64

        for old_mask in range(64):
            new_mask = 0

            for new_index, old_index in enumerate(permutation):
                if old_mask & (1 << old_index):
                    new_mask |= 1 << new_index

            source_map[old_mask] = new_mask

        maps.append((permutation, tuple(source_map)))

    return tuple(maps)


def canonicalize_raw_dynamics_code(raw_code: int) -> int:
    """Canonicalize a 42-bit dynamics code under all follower permutations."""

    if not 0 <= raw_code < (1 << 42):
        raise ValueError("raw_code exceeds the six-follower range.")

    best: int | None = None

    for permutation, source_map in _raw_code_permutation_maps():
        candidate = 0

        for new_row, old_row in enumerate(permutation):
            old_block = (raw_code >> (7 * old_row)) & 0x7F
            root_input = old_block & 0x40
            new_block = root_input | source_map[old_block & 0x3F]
            candidate |= new_block << (7 * new_row)

        if best is None or candidate < best:
            best = candidate

    if best is None:
        raise RuntimeError("Raw dynamics canonicalization produced no candidate.")

    return best
