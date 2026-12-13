"""Exact checkpointed structural search for all seven-node OODA topologies.

The search scans the complete reduced candidate space in which every follower
has nonzero in-degree. That reduction is a strict necessary condition for root
reachability. Every remaining candidate is tested exactly for root
reachability and layer-preserving canonicality.

Only a candidate equal to its canonical orbit representative is written. This
removes cross-partition duplicate materialization while preserving an exact
orbit-conservation proof: the sum of canonical orbit sizes must equal the
number of root-reachable labelled candidates in every fixed configuration and
edge-count profile.
"""

from __future__ import annotations

import csv
import heapq
import json
import multiprocessing
import os
import struct
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import Final

from ooda_topology.core import iter_ooda_configurations
from ooda_topology.search.seven_node_fast_backend import (
    SEVEN_NODE_FAST_BACKEND_VERSION,
    build_reduced_combination_partitions,
    build_reduced_fixed_edge_profiles,
    build_seven_node_bitmask_kernel,
)
SEVEN_NODE_EXACT_SEARCH_VERSION: Final[str] = (
    "seven-node-exact-structure-search-1.0.0"
)
DEFAULT_SEVEN_NODE_SEARCH_WORKERS: Final[int] = 8
DEFAULT_SEVEN_NODE_PARTITION_SIZE: Final[int] = 500_000
EXPECTED_SEVEN_NODE_CONFIGURATION_COUNT: Final[int] = 20
EXPECTED_SEVEN_NODE_PROFILE_COUNT: Final[int] = 404
EXPECTED_SEVEN_NODE_REDUCED_CANDIDATE_COUNT: Final[int] = 490_363_398

_MAGIC: Final[bytes] = b"N7EXACT1"
_FORMAT_VERSION: Final[int] = 1
_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<8sIQQQQQQQQ")
_RECORD_STRUCT: Final[struct.Struct] = struct.Struct("<IHQ")


@dataclass(frozen=True, slots=True)
class ExactSearchPartitionTask:
    """One stable reduced-rank partition in the exact seven-node search."""

    partition_id: str
    configuration_tuple: tuple[int, int, int, int]
    configuration_id: str
    edge_count: int
    allowed_edge_count: int
    rank_start: int
    rank_end: int
    profile_candidate_count: int
    partition_index: int
    partition_count: int

    def __post_init__(self) -> None:
        """Validate exact partition identity and coverage fields."""

        if not self.partition_id:
            raise ValueError("partition_id must be nonempty.")

        if sum(self.configuration_tuple) != 7:
            raise ValueError("configuration_tuple must sum to seven.")

        if self.edge_count < 6:
            raise ValueError("edge_count must be at least six.")

        if self.allowed_edge_count not in {24, 25, 27}:
            raise ValueError("Unexpected seven-node allowed-edge count.")

        if self.rank_start < 0 or self.rank_end <= self.rank_start:
            raise ValueError("Partition rank interval is invalid.")

        if self.rank_end > self.profile_candidate_count:
            raise ValueError("Partition exceeds its exact profile space.")

        if not 1 <= self.partition_index <= self.partition_count:
            raise ValueError("partition_index is outside its valid range.")

    @property
    def candidate_count(self) -> int:
        """Return the exact number of reduced candidates in the partition."""

        return self.rank_end - self.rank_start

    @property
    def profile_key(self) -> tuple[str, int]:
        """Return the stable configuration-edge-count profile key."""

        return self.configuration_id, self.edge_count


@dataclass(frozen=True, slots=True)
class ExactCanonicalRecord:
    """One canonical topology record in compact structural form."""

    canonical_mask: int
    equivalent_labeled_count: int
    reduced_rank: int

    def __post_init__(self) -> None:
        """Reject malformed compact canonical records."""

        if not 0 <= self.canonical_mask < (1 << 27):
            raise ValueError("canonical_mask exceeds the seven-node range.")

        if not 1 <= self.equivalent_labeled_count <= 24:
            raise ValueError("Unexpected layer-preserving orbit size.")

        if self.reduced_rank < 0:
            raise ValueError("reduced_rank must be non-negative.")


@dataclass(frozen=True, slots=True)
class ExactSearchPartitionResult:
    """Verified result for one exact-search partition checkpoint."""

    partition_id: str
    configuration_id: str
    edge_count: int
    rank_start: int
    rank_end: int
    processed_count: int
    root_reachable_count: int
    root_unreachable_count: int
    canonical_topology_count: int
    canonical_orbit_labeled_count: int
    records_sha256: str
    records_path: str
    audit_path: str
    compact_file_bytes: int
    status: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate exact per-partition conservation."""

        if self.status not in {"computed", "resumed"}:
            raise ValueError("status must be computed or resumed.")

        if self.processed_count != self.rank_end - self.rank_start:
            raise ValueError("Processed count disagrees with rank coverage.")

        if (
            self.root_reachable_count
            + self.root_unreachable_count
            != self.processed_count
        ):
            raise ValueError("Reachability counts do not conserve.")

        if self.canonical_topology_count < 0:
            raise ValueError("canonical_topology_count cannot be negative.")

        if self.canonical_orbit_labeled_count < 0:
            raise ValueError("Orbit-labelled count cannot be negative.")


@dataclass(frozen=True, slots=True)
class ExactSearchProgress:
    """One parent-process progress event."""

    completed_partition_count: int
    total_partition_count: int
    computed_partition_count: int
    resumed_partition_count: int
    processed_candidate_count: int
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate monotone aggregate progress fields."""

        if not 0 < self.completed_partition_count <= self.total_partition_count:
            raise ValueError("Completed partition count is inconsistent.")

        if (
            self.computed_partition_count
            + self.resumed_partition_count
            != self.completed_partition_count
        ):
            raise ValueError("Computed and resumed counts do not conserve.")

        if self.processed_candidate_count <= 0:
            raise ValueError("Processed candidate count must be positive.")

        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class ExactProfileAudit:
    """Exact orbit and partition audit for one fixed search profile."""

    configuration_id: str
    configuration_tuple: tuple[int, int, int, int]
    edge_count: int
    allowed_edge_count: int
    partition_count: int
    reduced_candidate_count: int
    root_reachable_labeled_count: int
    root_unreachable_labeled_count: int
    canonical_topology_count: int
    canonical_orbit_labeled_count: int
    coverage_complete: bool
    canonical_unique: bool
    orbit_conservation_passed: bool
    profile_manifest_sha256: str
    audit_path: str

    def __post_init__(self) -> None:
        """Validate profile-level exact conservation."""

        if (
            self.root_reachable_labeled_count
            + self.root_unreachable_labeled_count
            != self.reduced_candidate_count
        ):
            raise ValueError("Profile reachability counts do not conserve.")

        if not self.coverage_complete:
            raise ValueError("Profile partition coverage is incomplete.")

        if not self.canonical_unique:
            raise ValueError("Profile contains duplicate canonical masks.")

        if not self.orbit_conservation_passed:
            raise ValueError("Profile orbit conservation failed.")

        if (
            self.canonical_orbit_labeled_count
            != self.root_reachable_labeled_count
        ):
            raise ValueError("Profile orbit sum disagrees with reachability.")


@dataclass(frozen=True, slots=True)
class ExactSevenNodeSearchSummary:
    """Global exact structural-search audit for all seven-node profiles."""

    search_version: str
    backend_version: str
    configuration_count: int
    profile_count: int
    partition_count: int
    reduced_candidate_count: int
    processed_candidate_count: int
    root_reachable_labeled_count: int
    root_unreachable_labeled_count: int
    canonical_topology_count: int
    canonical_orbit_labeled_count: int
    computed_partition_count: int
    resumed_partition_count: int
    requested_worker_count: int
    active_worker_count: int
    execution_mode: str
    partition_coverage_passed: bool
    canonical_uniqueness_passed: bool
    orbit_conservation_passed: bool
    exact_structure_search_complete: bool
    formal_library_materialized: bool
    metrics_complete: bool
    pareto_complete: bool
    elapsed_seconds: float
    workspace: str
    profile_table_path: str
    global_audit_path: str

    def __post_init__(self) -> None:
        """Validate full exact-search coverage and completion boundaries."""

        if self.search_version != SEVEN_NODE_EXACT_SEARCH_VERSION:
            raise ValueError("Unexpected seven-node search version.")

        if self.backend_version != SEVEN_NODE_FAST_BACKEND_VERSION:
            raise ValueError("Unexpected seven-node backend version.")

        if self.configuration_count != EXPECTED_SEVEN_NODE_CONFIGURATION_COUNT:
            raise ValueError("Seven-node configuration coverage is incomplete.")

        if self.profile_count != EXPECTED_SEVEN_NODE_PROFILE_COUNT:
            raise ValueError("Seven-node profile coverage is incomplete.")

        if (
            self.reduced_candidate_count
            != EXPECTED_SEVEN_NODE_REDUCED_CANDIDATE_COUNT
        ):
            raise ValueError("Seven-node reduced candidate coverage changed.")

        if self.processed_candidate_count != self.reduced_candidate_count:
            raise ValueError("Global candidate processing is incomplete.")

        if (
            self.root_reachable_labeled_count
            + self.root_unreachable_labeled_count
            != self.processed_candidate_count
        ):
            raise ValueError("Global reachability counts do not conserve.")

        if (
            self.computed_partition_count
            + self.resumed_partition_count
            != self.partition_count
        ):
            raise ValueError("Global partition statuses do not conserve.")

        if not all(
            (
                self.partition_coverage_passed,
                self.canonical_uniqueness_passed,
                self.orbit_conservation_passed,
                self.exact_structure_search_complete,
            )
        ):
            raise ValueError("The exact seven-node structural search is incomplete.")

        if self.formal_library_materialized:
            raise ValueError("This step must not claim a materialized formal library.")

        if self.metrics_complete or self.pareto_complete:
            raise ValueError("Structural search cannot claim later-stage completion.")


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
    """Write stable JSON atomically."""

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
    """Write one deterministic UTF-8 CSV atomically."""

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


def build_exact_search_partition_tasks(
    *,
    partition_size: int = DEFAULT_SEVEN_NODE_PARTITION_SIZE,
) -> tuple[ExactSearchPartitionTask, ...]:
    """Build stable partitions covering all exact reduced candidates."""

    if type(partition_size) is not int or partition_size <= 0:
        raise ValueError("partition_size must be a positive integer.")

    tasks: list[ExactSearchPartitionTask] = []
    profile_count = 0
    reduced_total = 0

    for configuration in iter_ooda_configurations(7):
        for profile in build_reduced_fixed_edge_profiles(configuration):
            if profile.reduced_candidate_count == 0:
                continue

            profile_count += 1
            reduced_total += profile.reduced_candidate_count
            partitions = build_reduced_combination_partitions(
                configuration,
                edge_count=profile.edge_count,
                partition_size=partition_size,
            )

            expected_start = 0

            for partition in partitions:
                if partition.candidate_rank_start != expected_start:
                    raise RuntimeError("Reduced partition coverage has a gap.")

                tasks.append(
                    ExactSearchPartitionTask(
                        partition_id=partition.partition_id,
                        configuration_tuple=(
                            configuration.configuration_tuple
                        ),
                        configuration_id=partition.configuration_id,
                        edge_count=partition.edge_count,
                        allowed_edge_count=partition.allowed_edge_count,
                        rank_start=partition.candidate_rank_start,
                        rank_end=partition.candidate_rank_end,
                        profile_candidate_count=(
                            partition.total_candidate_count
                        ),
                        partition_index=partition.partition_index,
                        partition_count=partition.partition_count,
                    )
                )
                expected_start = partition.candidate_rank_end

            if expected_start != profile.reduced_candidate_count:
                raise RuntimeError("Reduced profile coverage is incomplete.")

    if profile_count != EXPECTED_SEVEN_NODE_PROFILE_COUNT:
        raise RuntimeError("Seven-node profile count changed.")

    if reduced_total != EXPECTED_SEVEN_NODE_REDUCED_CANDIDATE_COUNT:
        raise RuntimeError("Seven-node reduced candidate total changed.")

    if len({task.partition_id for task in tasks}) != len(tasks):
        raise RuntimeError("Seven-node partition IDs are not unique.")

    return tuple(tasks)


def _partition_paths(
    workspace: Path,
    task: ExactSearchPartitionTask,
) -> tuple[Path, Path]:
    """Return deterministic checkpoint and audit paths."""

    directory = (
        workspace
        / "partitions"
        / task.configuration_id
        / f"edge_count={task.edge_count:02d}"
    )
    return (
        directory / f"{task.partition_id}.bin",
        directory / f"{task.partition_id}.json",
    )


def _build_partition_payload(
    task: ExactSearchPartitionTask,
    *,
    reachable_count: int,
    unreachable_count: int,
    records: Sequence[ExactCanonicalRecord],
) -> bytes:
    """Serialize one exact fixed-width partition checkpoint."""

    orbit_labeled_count = sum(
        record.equivalent_labeled_count
        for record in records
    )
    header = _HEADER_STRUCT.pack(
        _MAGIC,
        _FORMAT_VERSION,
        task.rank_start,
        task.rank_end,
        task.candidate_count,
        reachable_count,
        unreachable_count,
        len(records),
        orbit_labeled_count,
        len(records),
    )
    body = bytearray()

    for record in records:
        body.extend(
            _RECORD_STRUCT.pack(
                record.canonical_mask,
                record.equivalent_labeled_count,
                record.reduced_rank,
            )
        )

    return header + bytes(body)


def read_exact_partition_header(path: Path) -> dict[str, int]:
    """Read and validate one exact partition header without loading records."""

    with path.open("rb") as file_handle:
        payload = file_handle.read(_HEADER_STRUCT.size)

    if len(payload) != _HEADER_STRUCT.size:
        raise ValueError("Exact partition checkpoint is truncated.")

    (
        magic,
        format_version,
        rank_start,
        rank_end,
        processed_count,
        reachable_count,
        unreachable_count,
        canonical_count,
        orbit_labeled_count,
        record_count,
    ) = _HEADER_STRUCT.unpack(payload)

    if magic != _MAGIC or format_version != _FORMAT_VERSION:
        raise ValueError("Unexpected exact partition format.")

    if rank_end <= rank_start:
        raise ValueError("Exact partition rank interval is invalid.")

    if processed_count != rank_end - rank_start:
        raise ValueError("Exact partition processed count is inconsistent.")

    if reachable_count + unreachable_count != processed_count:
        raise ValueError("Exact partition reachability does not conserve.")

    if canonical_count != record_count:
        raise ValueError("Exact partition canonical count is inconsistent.")

    expected_size = _HEADER_STRUCT.size + record_count * _RECORD_STRUCT.size

    if path.stat().st_size != expected_size:
        raise ValueError("Exact partition checkpoint size is inconsistent.")

    return {
        "rank_start": rank_start,
        "rank_end": rank_end,
        "processed_count": processed_count,
        "reachable_count": reachable_count,
        "unreachable_count": unreachable_count,
        "canonical_count": canonical_count,
        "orbit_labeled_count": orbit_labeled_count,
        "record_count": record_count,
    }


def iter_exact_partition_records(
    path: Path,
) -> Iterator[ExactCanonicalRecord]:
    """Stream validated, strictly sorted canonical records from one partition."""

    header = read_exact_partition_header(path)
    previous_mask = -1

    with path.open("rb") as file_handle:
        file_handle.seek(_HEADER_STRUCT.size)

        for _ in range(header["record_count"]):
            payload = file_handle.read(_RECORD_STRUCT.size)

            if len(payload) != _RECORD_STRUCT.size:
                raise ValueError("Exact partition record is truncated.")

            canonical_mask, orbit_size, reduced_rank = _RECORD_STRUCT.unpack(
                payload
            )
            record = ExactCanonicalRecord(
                canonical_mask=canonical_mask,
                equivalent_labeled_count=orbit_size,
                reduced_rank=reduced_rank,
            )

            if record.canonical_mask <= previous_mask:
                raise ValueError("Partition canonical records are not unique and sorted.")

            if not header["rank_start"] <= reduced_rank < header["rank_end"]:
                raise ValueError("Canonical record rank lies outside its partition.")

            previous_mask = record.canonical_mask
            yield record


def _load_resumed_partition_result(
    task: ExactSearchPartitionTask,
    records_path: Path,
    audit_path: Path,
) -> ExactSearchPartitionResult | None:
    """Load one valid completed partition without modifying it."""

    if not records_path.is_file() or not audit_path.is_file():
        return None

    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        digest = sha256(records_path.read_bytes()).hexdigest()
        header = read_exact_partition_header(records_path)

        expected_fields = {
            "search_version": SEVEN_NODE_EXACT_SEARCH_VERSION,
            "backend_version": SEVEN_NODE_FAST_BACKEND_VERSION,
            "partition_id": task.partition_id,
            "configuration_id": task.configuration_id,
            "configuration_tuple": list(task.configuration_tuple),
            "edge_count": task.edge_count,
            "allowed_edge_count": task.allowed_edge_count,
            "rank_start": task.rank_start,
            "rank_end": task.rank_end,
            "profile_candidate_count": task.profile_candidate_count,
            "partition_index": task.partition_index,
            "partition_count": task.partition_count,
            "records_sha256": digest,
            "status": "complete",
        }

        if any(audit.get(key) != value for key, value in expected_fields.items()):
            return None

        if header["processed_count"] != task.candidate_count:
            return None

        return ExactSearchPartitionResult(
            partition_id=task.partition_id,
            configuration_id=task.configuration_id,
            edge_count=task.edge_count,
            rank_start=task.rank_start,
            rank_end=task.rank_end,
            processed_count=header["processed_count"],
            root_reachable_count=header["reachable_count"],
            root_unreachable_count=header["unreachable_count"],
            canonical_topology_count=header["canonical_count"],
            canonical_orbit_labeled_count=header["orbit_labeled_count"],
            records_sha256=digest,
            records_path=str(records_path),
            audit_path=str(audit_path),
            compact_file_bytes=records_path.stat().st_size,
            status="resumed",
            elapsed_seconds=0.0,
        )
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def load_resumed_partition_result(
    task: ExactSearchPartitionTask,
    *,
    workspace: Path,
) -> ExactSearchPartitionResult | None:
    """Return a valid resumed result for one task when available."""

    records_path, audit_path = _partition_paths(workspace, task)
    return _load_resumed_partition_result(task, records_path, audit_path)


def run_exact_search_partition(
    task: ExactSearchPartitionTask,
    *,
    workspace: Path,
) -> ExactSearchPartitionResult:
    """Run or resume one exact reduced-rank search partition."""

    records_path, audit_path = _partition_paths(workspace, task)
    resumed = _load_resumed_partition_result(
        task,
        records_path,
        audit_path,
    )

    if resumed is not None:
        return resumed

    start_time = perf_counter()
    kernel = build_seven_node_bitmask_kernel(task.configuration_tuple)
    indexer = kernel.build_indexer(task.edge_count)

    if indexer.total_count != task.profile_candidate_count:
        raise RuntimeError("Exact reduced profile size changed during execution.")

    reachable_count = 0
    unreachable_count = 0
    records: list[ExactCanonicalRecord] = []

    for rank in range(task.rank_start, task.rank_end):
        edge_mask = indexer.unrank_mask(rank)

        if not kernel.is_root_reachable(edge_mask):
            unreachable_count += 1
            continue

        reachable_count += 1
        canonical = kernel.canonicalize_mask(edge_mask)

        if edge_mask == canonical.canonical_mask:
            records.append(
                ExactCanonicalRecord(
                    canonical_mask=edge_mask,
                    equivalent_labeled_count=(
                        canonical.equivalent_labeled_count
                    ),
                    reduced_rank=rank,
                )
            )

    records.sort(key=lambda record: record.canonical_mask)

    if any(
        left.canonical_mask >= right.canonical_mask
        for left, right in zip(records, records[1:], strict=False)
    ):
        raise RuntimeError("A partition emitted duplicate canonical masks.")

    payload = _build_partition_payload(
        task,
        reachable_count=reachable_count,
        unreachable_count=unreachable_count,
        records=records,
    )
    _atomic_write_bytes(records_path, payload)
    digest = sha256(payload).hexdigest()
    elapsed_seconds = perf_counter() - start_time
    orbit_labeled_count = sum(
        record.equivalent_labeled_count
        for record in records
    )
    audit: dict[str, object] = {
        "search_version": SEVEN_NODE_EXACT_SEARCH_VERSION,
        "backend_version": SEVEN_NODE_FAST_BACKEND_VERSION,
        "partition_id": task.partition_id,
        "configuration_id": task.configuration_id,
        "configuration_tuple": list(task.configuration_tuple),
        "edge_count": task.edge_count,
        "allowed_edge_count": task.allowed_edge_count,
        "rank_start": task.rank_start,
        "rank_end": task.rank_end,
        "profile_candidate_count": task.profile_candidate_count,
        "partition_index": task.partition_index,
        "partition_count": task.partition_count,
        "processed_count": task.candidate_count,
        "root_reachable_count": reachable_count,
        "root_unreachable_count": unreachable_count,
        "canonical_topology_count": len(records),
        "canonical_orbit_labeled_count": orbit_labeled_count,
        "compact_file_bytes": len(payload),
        "records_sha256": digest,
        "elapsed_seconds": elapsed_seconds,
        "status": "complete",
    }
    _atomic_write_json(audit_path, audit)

    verified_header = read_exact_partition_header(records_path)

    if verified_header["canonical_count"] != len(records):
        raise RuntimeError("Written partition verification failed.")

    return ExactSearchPartitionResult(
        partition_id=task.partition_id,
        configuration_id=task.configuration_id,
        edge_count=task.edge_count,
        rank_start=task.rank_start,
        rank_end=task.rank_end,
        processed_count=task.candidate_count,
        root_reachable_count=reachable_count,
        root_unreachable_count=unreachable_count,
        canonical_topology_count=len(records),
        canonical_orbit_labeled_count=orbit_labeled_count,
        records_sha256=digest,
        records_path=str(records_path),
        audit_path=str(audit_path),
        compact_file_bytes=len(payload),
        status="computed",
        elapsed_seconds=elapsed_seconds,
    )


def _worker_entry(
    payload: tuple[ExactSearchPartitionTask, str],
) -> ExactSearchPartitionResult:
    """Pickle-safe exact-search process-pool entry point."""

    task, workspace = payload
    return run_exact_search_partition(task, workspace=Path(workspace))


def run_exact_search_partitions(
    tasks: tuple[ExactSearchPartitionTask, ...],
    *,
    workspace: Path,
    worker_count: int,
    progress_callback: Callable[[ExactSearchProgress], None] | None = None,
) -> tuple[ExactSearchPartitionResult, ...]:
    """Run all exact partitions with deterministic checkpoint resume."""

    if not tasks:
        raise ValueError("At least one exact search task is required.")

    if type(worker_count) is not int or worker_count <= 0:
        raise ValueError("worker_count must be a positive integer.")

    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None.")

    start_time = perf_counter()
    result_by_id: dict[str, ExactSearchPartitionResult] = {}
    missing_tasks: list[ExactSearchPartitionTask] = []
    processed_candidate_count = 0
    resumed_count = 0
    computed_count = 0

    def report_progress() -> None:
        completed = len(result_by_id)

        if progress_callback is not None and completed > 0:
            progress_callback(
                ExactSearchProgress(
                    completed_partition_count=completed,
                    total_partition_count=len(tasks),
                    computed_partition_count=computed_count,
                    resumed_partition_count=resumed_count,
                    processed_candidate_count=processed_candidate_count,
                    elapsed_seconds=perf_counter() - start_time,
                )
            )

    for task in tasks:
        resumed = load_resumed_partition_result(task, workspace=workspace)

        if resumed is None:
            missing_tasks.append(task)
            continue

        result_by_id[task.partition_id] = resumed
        resumed_count += 1
        processed_candidate_count += resumed.processed_count

    if resumed_count:
        report_progress()

    active_worker_count = min(worker_count, max(1, len(missing_tasks)))

    if missing_tasks and active_worker_count == 1:
        for task in missing_tasks:
            result = run_exact_search_partition(task, workspace=workspace)
            result_by_id[result.partition_id] = result
            computed_count += 1
            processed_candidate_count += result.processed_count
            report_progress()
    elif missing_tasks:
        spawn_context = multiprocessing.get_context("spawn")

        with ProcessPoolExecutor(
            max_workers=active_worker_count,
            mp_context=spawn_context,
        ) as executor:
            future_to_task = {
                executor.submit(
                    _worker_entry,
                    (task, str(workspace)),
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
                        f"Seven-node search failed for {task.partition_id}."
                    ) from error

                result_by_id[result.partition_id] = result
                computed_count += 1
                processed_candidate_count += result.processed_count
                report_progress()

    if len(result_by_id) != len(tasks):
        raise RuntimeError("Exact partition result coverage is incomplete.")

    return tuple(result_by_id[task.partition_id] for task in tasks)


def _profile_audit_path(
    workspace: Path,
    configuration_id: str,
    edge_count: int,
) -> Path:
    """Return the deterministic exact profile audit path."""

    return (
        workspace
        / "profiles"
        / configuration_id
        / f"edge_count={edge_count:02d}"
        / "profile_audit.json"
    )


def _profile_manifest_digest(
    tasks: Sequence[ExactSearchPartitionTask],
    results: Sequence[ExactSearchPartitionResult],
) -> str:
    """Hash exact partition identities and checkpoint digests in rank order."""

    payload = [
        {
            "partition_id": task.partition_id,
            "rank_start": task.rank_start,
            "rank_end": task.rank_end,
            "records_sha256": result.records_sha256,
        }
        for task, result in zip(tasks, results, strict=True)
    ]
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def build_exact_profile_audit(
    tasks: Sequence[ExactSearchPartitionTask],
    results: Sequence[ExactSearchPartitionResult],
    *,
    workspace: Path,
) -> ExactProfileAudit:
    """Verify one profile by coverage, uniqueness, and orbit conservation."""

    if not tasks or len(tasks) != len(results):
        raise ValueError("Profile tasks and results must be nonempty and aligned.")

    ordered_pairs = sorted(
        zip(tasks, results, strict=True),
        key=lambda pair: pair[0].partition_index,
    )
    ordered_tasks = tuple(pair[0] for pair in ordered_pairs)
    ordered_results = tuple(pair[1] for pair in ordered_pairs)
    first = ordered_tasks[0]

    if any(task.profile_key != first.profile_key for task in ordered_tasks):
        raise ValueError("Profile tasks do not share one profile key.")

    if any(
        result.partition_id != task.partition_id
        for task, result in zip(ordered_tasks, ordered_results, strict=True)
    ):
        raise ValueError("Profile task and result identities are misaligned.")

    expected_start = 0

    for expected_index, task in enumerate(ordered_tasks, start=1):
        if task.partition_index != expected_index:
            raise ValueError("Profile partition indices are incomplete.")

        if task.rank_start != expected_start:
            raise ValueError("Profile partition coverage has a gap or overlap.")

        expected_start = task.rank_end

    if expected_start != first.profile_candidate_count:
        raise ValueError("Profile partition coverage does not reach its end.")

    record_iterators = [
        iter_exact_partition_records(Path(result.records_path))
        for result in ordered_results
    ]
    merged_records = heapq.merge(
        *record_iterators,
        key=lambda record: record.canonical_mask,
    )
    previous_mask = -1
    canonical_count = 0
    record_orbit_sum = 0

    for record in merged_records:
        if record.canonical_mask <= previous_mask:
            raise ValueError("Duplicate canonical mask across partitions.")

        previous_mask = record.canonical_mask
        canonical_count += 1
        record_orbit_sum += record.equivalent_labeled_count

    reachable_count = sum(
        result.root_reachable_count
        for result in ordered_results
    )
    unreachable_count = sum(
        result.root_unreachable_count
        for result in ordered_results
    )
    result_canonical_count = sum(
        result.canonical_topology_count
        for result in ordered_results
    )
    result_orbit_sum = sum(
        result.canonical_orbit_labeled_count
        for result in ordered_results
    )

    if canonical_count != result_canonical_count:
        raise ValueError("Profile canonical record count changed during merge.")

    if record_orbit_sum != result_orbit_sum:
        raise ValueError("Profile canonical orbit sum changed during merge.")

    if reachable_count + unreachable_count != first.profile_candidate_count:
        raise ValueError("Profile reachability counts do not conserve.")

    if record_orbit_sum != reachable_count:
        raise ValueError("Profile orbit conservation failed.")

    audit_path = _profile_audit_path(
        workspace,
        first.configuration_id,
        first.edge_count,
    )
    manifest_digest = _profile_manifest_digest(
        ordered_tasks,
        ordered_results,
    )
    payload: dict[str, object] = {
        "search_version": SEVEN_NODE_EXACT_SEARCH_VERSION,
        "backend_version": SEVEN_NODE_FAST_BACKEND_VERSION,
        "configuration_id": first.configuration_id,
        "configuration_tuple": list(first.configuration_tuple),
        "edge_count": first.edge_count,
        "allowed_edge_count": first.allowed_edge_count,
        "partition_count": len(ordered_tasks),
        "reduced_candidate_count": first.profile_candidate_count,
        "root_reachable_labeled_count": reachable_count,
        "root_unreachable_labeled_count": unreachable_count,
        "canonical_topology_count": canonical_count,
        "canonical_orbit_labeled_count": record_orbit_sum,
        "coverage_complete": True,
        "canonical_unique": True,
        "orbit_conservation_passed": True,
        "profile_manifest_sha256": manifest_digest,
        "status": "complete",
    }
    _atomic_write_json(audit_path, payload)

    return ExactProfileAudit(
        configuration_id=first.configuration_id,
        configuration_tuple=first.configuration_tuple,
        edge_count=first.edge_count,
        allowed_edge_count=first.allowed_edge_count,
        partition_count=len(ordered_tasks),
        reduced_candidate_count=first.profile_candidate_count,
        root_reachable_labeled_count=reachable_count,
        root_unreachable_labeled_count=unreachable_count,
        canonical_topology_count=canonical_count,
        canonical_orbit_labeled_count=record_orbit_sum,
        coverage_complete=True,
        canonical_unique=True,
        orbit_conservation_passed=True,
        profile_manifest_sha256=manifest_digest,
        audit_path=str(audit_path),
    )


def build_all_exact_profile_audits(
    tasks: tuple[ExactSearchPartitionTask, ...],
    results: tuple[ExactSearchPartitionResult, ...],
    *,
    workspace: Path,
) -> tuple[ExactProfileAudit, ...]:
    """Build exact audits for all 404 configuration-edge-count profiles."""

    if len(tasks) != len(results):
        raise ValueError("Global task and result counts must match.")

    grouped_tasks: dict[
        tuple[str, int],
        list[ExactSearchPartitionTask],
    ] = defaultdict(list)
    grouped_results: dict[
        tuple[str, int],
        list[ExactSearchPartitionResult],
    ] = defaultdict(list)

    for task, result in zip(tasks, results, strict=True):
        grouped_tasks[task.profile_key].append(task)
        grouped_results[task.profile_key].append(result)

    if set(grouped_tasks) != set(grouped_results):
        raise RuntimeError("Global profile task and result keys differ.")

    audits = tuple(
        build_exact_profile_audit(
            grouped_tasks[key],
            grouped_results[key],
            workspace=workspace,
        )
        for key in sorted(grouped_tasks)
    )

    if len(audits) != EXPECTED_SEVEN_NODE_PROFILE_COUNT:
        raise RuntimeError("Exact profile audit coverage is incomplete.")

    return audits


def _write_global_outputs(
    *,
    project_root: Path,
    workspace: Path,
    profile_audits: tuple[ExactProfileAudit, ...],
    partition_results: tuple[ExactSearchPartitionResult, ...],
    worker_count: int,
    elapsed_seconds: float,
) -> ExactSevenNodeSearchSummary:
    """Write the exact profile table and global structural-search audit."""

    profile_table_path = (
        project_root
        / "results"
        / "tables"
        / "seven_node_exact_structure_profiles.csv"
    )
    global_audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_exact_structure_search.json"
    )
    profile_rows = [
        {
            **asdict(audit),
            "configuration_tuple": json.dumps(
                audit.configuration_tuple,
                separators=(",", ":"),
            ),
        }
        for audit in profile_audits
    ]
    fieldnames = list(profile_rows[0])
    _atomic_write_csv(profile_table_path, fieldnames, profile_rows)

    processed_count = sum(
        audit.reduced_candidate_count
        for audit in profile_audits
    )
    reachable_count = sum(
        audit.root_reachable_labeled_count
        for audit in profile_audits
    )
    unreachable_count = sum(
        audit.root_unreachable_labeled_count
        for audit in profile_audits
    )
    canonical_count = sum(
        audit.canonical_topology_count
        for audit in profile_audits
    )
    orbit_sum = sum(
        audit.canonical_orbit_labeled_count
        for audit in profile_audits
    )
    computed_count = sum(
        result.status == "computed"
        for result in partition_results
    )
    resumed_count = sum(
        result.status == "resumed"
        for result in partition_results
    )

    if computed_count == 0:
        execution_mode = "resumed_only"
        active_worker_count = 0
    elif worker_count == 1:
        execution_mode = "sequential"
        active_worker_count = 1
    else:
        execution_mode = "parallel"
        active_worker_count = worker_count

    summary = ExactSevenNodeSearchSummary(
        search_version=SEVEN_NODE_EXACT_SEARCH_VERSION,
        backend_version=SEVEN_NODE_FAST_BACKEND_VERSION,
        configuration_count=len(
            {audit.configuration_id for audit in profile_audits}
        ),
        profile_count=len(profile_audits),
        partition_count=len(partition_results),
        reduced_candidate_count=(
            EXPECTED_SEVEN_NODE_REDUCED_CANDIDATE_COUNT
        ),
        processed_candidate_count=processed_count,
        root_reachable_labeled_count=reachable_count,
        root_unreachable_labeled_count=unreachable_count,
        canonical_topology_count=canonical_count,
        canonical_orbit_labeled_count=orbit_sum,
        computed_partition_count=int(computed_count),
        resumed_partition_count=int(resumed_count),
        requested_worker_count=worker_count,
        active_worker_count=active_worker_count,
        execution_mode=execution_mode,
        partition_coverage_passed=True,
        canonical_uniqueness_passed=True,
        orbit_conservation_passed=(orbit_sum == reachable_count),
        exact_structure_search_complete=True,
        formal_library_materialized=False,
        metrics_complete=False,
        pareto_complete=False,
        elapsed_seconds=elapsed_seconds,
        workspace=str(workspace),
        profile_table_path=str(profile_table_path),
        global_audit_path=str(global_audit_path),
    )
    payload = asdict(summary)
    payload["profile_manifest_sha256"] = sha256(
        json.dumps(
            [audit.profile_manifest_sha256 for audit in profile_audits],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    payload["compact_partition_bytes"] = sum(
        result.compact_file_bytes
        for result in partition_results
    )
    _atomic_write_json(global_audit_path, payload)
    return summary


def run_complete_exact_seven_node_structure_search(
    *,
    project_root: Path,
    partition_size: int = DEFAULT_SEVEN_NODE_PARTITION_SIZE,
    worker_count: int = DEFAULT_SEVEN_NODE_SEARCH_WORKERS,
    progress_callback: Callable[[ExactSearchProgress], None] | None = None,
) -> ExactSevenNodeSearchSummary:
    """Run, resume, verify, and audit the complete exact structural search."""

    if not project_root.is_dir():
        raise ValueError("project_root must be an existing directory.")

    workspace = (
        project_root
        / "data"
        / "intermediate"
        / "seven_node_exact_structure_v1"
    )
    start_time = perf_counter()
    tasks = build_exact_search_partition_tasks(
        partition_size=partition_size
    )
    partition_results = run_exact_search_partitions(
        tasks,
        workspace=workspace,
        worker_count=worker_count,
        progress_callback=progress_callback,
    )
    profile_audits = build_all_exact_profile_audits(
        tasks,
        partition_results,
        workspace=workspace,
    )
    elapsed_seconds = perf_counter() - start_time
    return _write_global_outputs(
        project_root=project_root,
        workspace=workspace,
        profile_audits=profile_audits,
        partition_results=partition_results,
        worker_count=worker_count,
        elapsed_seconds=elapsed_seconds,
    )
