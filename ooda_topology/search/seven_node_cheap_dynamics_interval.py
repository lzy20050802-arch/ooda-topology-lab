"""Cheap seven-node dynamics materialization and safe interval screening.

This stage evaluates every permutation-canonical seven-node grounded-Laplacian
signature with the inexpensive Lyapunov metric bundle.  It stores the formal
worst-case error energy together with a rigorous lower bound and a certified
upper bound for the strict ``0.02`` settling time.

The resulting intervals are then used for conservative four-objective
screening.  A signature is removed only when every relevant structural skyline
record is certified dominated and it is also certified unable to become the
fastest representative.  Configuration and global scopes are both retained.
No strict settling-time approximation is substituted for the formal metric.
"""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from io import StringIO
from math import log
from pathlib import Path
from time import perf_counter, sleep
from typing import Final

import numpy as np

from ooda_topology.metrics import (
    SETTLING_TIME_ATOL,
    SETTLING_TIME_RTOL,
    WORST_CASE_ERROR_ENERGY_ATOL,
    WORST_CASE_ERROR_ENERGY_RTOL,
    build_lyapunov_tail_bound,
)
from ooda_topology.search.seven_node_compact_materialization import (
    decode_raw_dynamics_code,
)

SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION: Final[str] = (
    "seven-node-cheap-dynamics-interval-1.0.0"
)
EXPECTED_TOPOLOGY_COUNT: Final[int] = 49_757_347
EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT: Final[int] = 21_495_310
EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT: Final[int] = 5_778_323
EXPECTED_SOURCE_PARTITION_COUNT: Final[int] = 1_262
EXPECTED_CONFIGURATION_COUNT: Final[int] = 20
MIN_EDGE_COUNT: Final[int] = 6
MAX_EDGE_COUNT: Final[int] = 27
EDGE_COUNT_WIDTH: Final[int] = MAX_EDGE_COUNT - MIN_EDGE_COUNT + 1
DEFAULT_METRIC_PARTITION_SIZE: Final[int] = 20_000
DEFAULT_METRIC_WORKERS: Final[int] = 8
DEFAULT_INTERVAL_BLOCK_SIZE: Final[int] = 16_384
MINIMUM_FREE_DISK_GIB: Final[float] = 80.0
_ATOMIC_REPLACE_MAX_ATTEMPTS: Final[int] = 20
_ATOMIC_REPLACE_INITIAL_DELAY_SECONDS: Final[float] = 0.05
_ATOMIC_REPLACE_MAX_DELAY_SECONDS: Final[float] = 1.0
_FEATURE_HEADER_SIZE: Final[int] = 80

CHEAP_DYNAMICS_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("worst_case_error_energy", "<f8"),
        ("settling_lower_bound_eps_0_02", "<f8"),
        ("settling_upper_bound_eps_0_02", "<f8"),
        ("lyapunov_min_eigenvalue", "<f8"),
        ("lyapunov_residual_relative", "<f8"),
    ],
    align=False,
)

_FEATURE_DTYPE: Final[np.dtype] = np.dtype(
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

if CHEAP_DYNAMICS_DTYPE.itemsize != 40:
    raise RuntimeError("Unexpected cheap dynamics record width.")
if _FEATURE_DTYPE.itemsize != 26:
    raise RuntimeError("Unexpected compact feature record width.")


@dataclass(frozen=True, slots=True)
class CheapMetricPartitionTask:
    """One stable canonical-signature metric partition."""

    partition_id: str
    rank_start: int
    rank_end: int

    def __post_init__(self) -> None:
        """Validate a stable half-open source range."""

        if not self.partition_id:
            raise ValueError("partition_id cannot be empty.")
        if not 0 <= self.rank_start < self.rank_end:
            raise ValueError("Metric partition range is invalid.")
        if self.rank_end > EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT:
            raise ValueError("Metric partition exceeds the source count.")

    @property
    def signature_count(self) -> int:
        """Return the exact number of source signatures."""

        return self.rank_end - self.rank_start


@dataclass(frozen=True, slots=True)
class CheapMetricPartitionResult:
    """Verified result for one cheap-metric partition."""

    partition_id: str
    rank_start: int
    rank_end: int
    signature_count: int
    output_path: str
    output_sha256: str
    maximum_lyapunov_residual_relative: float
    status: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate partition conservation and status."""

        if self.status not in {"computed", "resumed"}:
            raise ValueError("Unexpected metric partition status.")
        if self.signature_count != self.rank_end - self.rank_start:
            raise ValueError("Metric partition count is inconsistent.")
        if len(self.output_sha256) != 64:
            raise ValueError("Metric partition digest must be SHA-256.")
        if not np.isfinite(self.maximum_lyapunov_residual_relative):
            raise ValueError("Lyapunov residual summary must be finite.")
        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class CheapMetricProgress:
    """One cheap-dynamics execution progress event."""

    completed_partition_count: int
    total_partition_count: int
    computed_partition_count: int
    resumed_partition_count: int
    processed_signature_count: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class IntervalScopeSummary:
    """Conservative interval-screening result for one scope."""

    scope_id: str
    source_topology_count: int
    present_signature_count: int
    structural_skyline_pair_count: int
    pareto_possible_signature_count: int
    fastest_possible_signature_count: int
    required_signature_count: int
    certified_pareto_screened_signature_count: int
    certified_fastest_screened_signature_count: int
    screening_block_size: int
    output_flags_path: str
    output_flags_sha256: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate one conservative scope result."""

        if not self.scope_id:
            raise ValueError("scope_id cannot be empty.")
        counts = (
            self.source_topology_count,
            self.present_signature_count,
            self.structural_skyline_pair_count,
            self.pareto_possible_signature_count,
            self.fastest_possible_signature_count,
            self.required_signature_count,
            self.certified_pareto_screened_signature_count,
            self.certified_fastest_screened_signature_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("Interval-screening counts cannot be negative.")
        if self.required_signature_count > self.present_signature_count:
            raise ValueError("Required scope count exceeds present signatures.")
        if self.screening_block_size <= 0:
            raise ValueError("screening_block_size must be positive.")
        if len(self.output_flags_sha256) != 64:
            raise ValueError("Scope flag digest must be SHA-256.")
        if self.elapsed_seconds < 0.0:
            raise ValueError("Scope elapsed time cannot be negative.")


@dataclass(frozen=True, slots=True)
class CheapDynamicsIntervalSummary:
    """Global stage result and exact boundary audit."""

    stage_version: str
    topology_count: int
    canonical_dynamic_signature_count: int
    source_partition_count: int
    configuration_count: int
    metric_partition_count: int
    computed_metric_partition_count: int
    resumed_metric_partition_count: int
    cheap_metric_signature_count: int
    cheap_metric_signatures_per_second: float
    maximum_lyapunov_residual_relative: float
    interval_required_signature_count: int
    interval_screened_signature_count: int
    interval_required_signature_ratio: float
    projected_strict_eps_0_02_hours: float
    projected_strict_eps_0_02_within_twelve_hours: bool
    cheap_metrics_complete: bool
    interval_screening_complete: bool
    source_coverage_passed: bool
    formal_library_materialized: bool
    metrics_complete: bool
    pareto_complete: bool
    elapsed_seconds: float
    workspace: str
    cheap_metrics_path: str
    interval_required_flags_path: str
    scope_summary_path: str
    global_audit_path: str

    def __post_init__(self) -> None:
        """Validate final count conservation and stage boundaries."""

        if self.stage_version != SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION:
            raise ValueError("Unexpected stage version.")
        if self.topology_count != EXPECTED_TOPOLOGY_COUNT:
            raise ValueError("Seven-node topology count changed.")
        if self.canonical_dynamic_signature_count != (
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ):
            raise ValueError("Seven-node dynamics signature count changed.")
        if self.source_partition_count != EXPECTED_SOURCE_PARTITION_COUNT:
            raise ValueError("Seven-node source partition count changed.")
        if self.configuration_count != EXPECTED_CONFIGURATION_COUNT:
            raise ValueError("Seven-node configuration count changed.")
        if self.cheap_metric_signature_count != self.canonical_dynamic_signature_count:
            raise ValueError("Cheap metric coverage is incomplete.")
        if (
            self.computed_metric_partition_count
            + self.resumed_metric_partition_count
            != self.metric_partition_count
        ):
            raise ValueError("Metric partition status counts do not conserve.")
        if (
            not np.isfinite(self.maximum_lyapunov_residual_relative)
            or self.maximum_lyapunov_residual_relative < 0.0
        ):
            raise ValueError("Maximum Lyapunov residual is invalid.")
        if (
            self.interval_required_signature_count
            + self.interval_screened_signature_count
            != self.canonical_dynamic_signature_count
        ):
            raise ValueError("Interval screening counts do not conserve.")
        if not 0 < self.interval_required_signature_count:
            raise ValueError("Interval screening retained no signatures.")
        if not 0.0 < self.interval_required_signature_ratio <= 1.0:
            raise ValueError("Interval required ratio is invalid.")
        if self.cheap_metric_signatures_per_second <= 0.0:
            raise ValueError("Cheap metric throughput must be positive.")
        if self.projected_strict_eps_0_02_hours < 0.0:
            raise ValueError("Projected strict time cannot be negative.")
        if not (
            self.cheap_metrics_complete
            and self.interval_screening_complete
            and self.source_coverage_passed
        ):
            raise ValueError("A required stage audit flag is false.")
        if self.formal_library_materialized:
            raise ValueError("This stage must not claim formal materialization.")
        if self.metrics_complete or self.pareto_complete:
            raise ValueError("This stage must not claim later-stage completion.")


def build_cheap_metric_partition_tasks(
    *,
    partition_size: int = DEFAULT_METRIC_PARTITION_SIZE,
    signature_count: int = EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
) -> tuple[CheapMetricPartitionTask, ...]:
    """Build stable consecutive partitions over canonical signatures."""

    if type(partition_size) is not int or partition_size <= 0:
        raise ValueError("partition_size must be a positive integer.")
    if type(signature_count) is not int or signature_count <= 0:
        raise ValueError("signature_count must be a positive integer.")
    if signature_count > EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT:
        raise ValueError("signature_count exceeds the sealed source count.")

    tasks = []

    for partition_index, start in enumerate(range(0, signature_count, partition_size)):
        stop = min(signature_count, start + partition_size)
        tasks.append(
            CheapMetricPartitionTask(
                partition_id=f"N7_DYN_CHEAP_P{partition_index:06d}",
                rank_start=start,
                rank_end=stop,
            )
        )

    return tuple(tasks)


def _replace_path_with_retry(
    source_path: Path,
    destination_path: Path,
    *,
    max_attempts: int = _ATOMIC_REPLACE_MAX_ATTEMPTS,
    initial_delay_seconds: float = _ATOMIC_REPLACE_INITIAL_DELAY_SECONDS,
    maximum_delay_seconds: float = _ATOMIC_REPLACE_MAX_DELAY_SECONDS,
) -> None:
    """Atomically replace one path, retrying transient Windows locks."""

    delay_seconds = initial_delay_seconds

    for attempt_index in range(max_attempts):
        try:
            os.replace(source_path, destination_path)
            return
        except PermissionError:
            if attempt_index + 1 >= max_attempts:
                raise
        except OSError as error:
            retryable = (
                os.name == "nt"
                and getattr(error, "winerror", None) in {5, 32, 33}
            )
            if not retryable or attempt_index + 1 >= max_attempts:
                raise

        sleep(delay_seconds)
        delay_seconds = min(
            maximum_delay_seconds,
            max(initial_delay_seconds, delay_seconds * 2.0),
        )

    raise RuntimeError("Atomic replacement exhausted all attempts.")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write one payload atomically with durable temporary-file flush."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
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

        _replace_path_with_retry(temporary_path, path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    """Write deterministic UTF-8 JSON atomically."""

    _atomic_write_bytes(
        path,
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        ).encode("utf-8"),
    )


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


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Save one NumPy array atomically and without pickle."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.save(temporary_file, array, allow_pickle=False)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        _replace_path_with_retry(temporary_path, path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def _file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest."""

    digest = hashlib.sha256()

    with path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


def certified_trace_lower_bound(
    grounded_laplacian: np.ndarray,
    *,
    threshold: float = 0.02,
) -> float:
    """Return a downward-rounded rigorous settling-time lower bound."""

    matrix = np.asarray(grounded_laplacian, dtype=np.float64)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("grounded_laplacian must be a nonempty square matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("grounded_laplacian must contain finite values.")
    if isinstance(threshold, bool) or not 0.0 < float(threshold) < 1.0:
        raise ValueError("threshold must lie strictly between zero and one.")

    average_eigenvalue = float(np.trace(matrix) / matrix.shape[0])

    if average_eigenvalue <= 0.0:
        raise ValueError("The grounded-Laplacian trace is nonpositive.")

    value = float(log(1.0 / float(threshold)) / average_eigenvalue)
    return float(max(0.0, np.nextafter(value, -np.inf)))


def evaluate_cheap_dynamics_code(code: int) -> np.void:
    """Evaluate energy and certified settling bounds for one exact code."""

    matrix = np.asarray(decode_raw_dynamics_code(int(code)), dtype=np.float64)
    tail_bound = build_lyapunov_tail_bound(matrix)
    lower_bound = certified_trace_lower_bound(matrix, threshold=0.02)
    upper_bound = float(
        np.nextafter(tail_bound.threshold_time(0.02), np.inf)
    )

    if lower_bound > upper_bound:
        raise RuntimeError("Certified settling bounds are inconsistent.")

    record = np.zeros((), dtype=CHEAP_DYNAMICS_DTYPE)
    record["worst_case_error_energy"] = tail_bound.lyapunov_max_eigenvalue
    record["settling_lower_bound_eps_0_02"] = lower_bound
    record["settling_upper_bound_eps_0_02"] = upper_bound
    record["lyapunov_min_eigenvalue"] = tail_bound.lyapunov_min_eigenvalue
    record["lyapunov_residual_relative"] = tail_bound.lyapunov_residual_relative
    return record


def _metric_partition_paths(workspace: Path, task: CheapMetricPartitionTask) -> tuple[Path, Path]:
    """Return deterministic output and audit paths for one task."""

    output_path = workspace / "partitions" / f"{task.partition_id}.metrics.npy"
    return output_path, output_path.with_suffix(".json")


def _compute_metric_partition_worker(
    source_path_text: str,
    source_manifest: str,
    workspace_text: str,
    task: CheapMetricPartitionTask,
) -> CheapMetricPartitionResult:
    """Compute and atomically persist one cheap-metric partition."""

    start_time = perf_counter()
    source_path = Path(source_path_text)
    workspace = Path(workspace_text)
    output_path, audit_path = _metric_partition_paths(workspace, task)
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    codes = np.asarray(source[task.rank_start : task.rank_end], dtype=np.uint64)
    output = np.empty(task.signature_count, dtype=CHEAP_DYNAMICS_DTYPE)

    for offset, code in enumerate(codes):
        output[offset] = evaluate_cheap_dynamics_code(int(code))

    lower = output["settling_lower_bound_eps_0_02"]
    upper = output["settling_upper_bound_eps_0_02"]

    if not np.isfinite(output.view(np.float64)).all():
        raise RuntimeError("Cheap metric partition contains non-finite values.")
    if bool(np.any(lower > upper)):
        raise RuntimeError("Cheap metric partition contains invalid bounds.")

    _atomic_save_npy(output_path, output)
    output_digest = _file_sha256(output_path)
    elapsed_seconds = perf_counter() - start_time
    result = CheapMetricPartitionResult(
        partition_id=task.partition_id,
        rank_start=task.rank_start,
        rank_end=task.rank_end,
        signature_count=task.signature_count,
        output_path=str(output_path),
        output_sha256=output_digest,
        maximum_lyapunov_residual_relative=float(
            np.max(output["lyapunov_residual_relative"], initial=0.0)
        ),
        status="computed",
        elapsed_seconds=elapsed_seconds,
    )
    payload = asdict(result)
    payload["stage_version"] = SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION
    payload["source_manifest_sha256"] = source_manifest
    _atomic_write_json(audit_path, payload)
    return result


def _load_resumed_metric_partition(
    workspace: Path,
    task: CheapMetricPartitionTask,
    *,
    source_manifest: str,
) -> CheapMetricPartitionResult | None:
    """Return one verified completed metric partition, if present."""

    output_path, audit_path = _metric_partition_paths(workspace, task)

    if not output_path.is_file() or not audit_path.is_file():
        return None

    try:
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
        expectations = {
            "stage_version": SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION,
            "source_manifest_sha256": source_manifest,
            "partition_id": task.partition_id,
            "rank_start": task.rank_start,
            "rank_end": task.rank_end,
            "signature_count": task.signature_count,
        }
        if any(payload.get(key) != value for key, value in expectations.items()):
            return None
        if _file_sha256(output_path) != payload.get("output_sha256"):
            return None
        array = np.load(output_path, mmap_mode="r", allow_pickle=False)
        if array.shape != (task.signature_count,) or array.dtype != CHEAP_DYNAMICS_DTYPE:
            return None
        if not np.isfinite(array.view(np.float64)).all():
            return None
        if bool(
            np.any(
                array["settling_lower_bound_eps_0_02"]
                > array["settling_upper_bound_eps_0_02"]
            )
        ):
            return None
        return CheapMetricPartitionResult(
            partition_id=task.partition_id,
            rank_start=task.rank_start,
            rank_end=task.rank_end,
            signature_count=task.signature_count,
            output_path=str(output_path),
            output_sha256=str(payload["output_sha256"]),
            maximum_lyapunov_residual_relative=float(
                payload["maximum_lyapunov_residual_relative"]
            ),
            status="resumed",
            elapsed_seconds=0.0,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _materialize_cheap_metrics(
    *,
    canonical_signature_path: Path,
    source_manifest: str,
    workspace: Path,
    worker_count: int,
    partition_size: int,
    progress_callback: Callable[[CheapMetricProgress], None] | None,
) -> tuple[Path, tuple[CheapMetricPartitionResult, ...], float]:
    """Compute or resume all cheap metrics and consolidate one global array."""

    if type(worker_count) is not int or worker_count <= 0:
        raise ValueError("worker_count must be a positive integer.")

    tasks = build_cheap_metric_partition_tasks(partition_size=partition_size)
    results: dict[str, CheapMetricPartitionResult] = {}
    missing_tasks = []
    resumed_count = 0
    processed_count = 0
    start_time = perf_counter()

    for task in tasks:
        resumed = _load_resumed_metric_partition(
            workspace,
            task,
            source_manifest=source_manifest,
        )
        if resumed is None:
            missing_tasks.append(task)
        else:
            results[task.partition_id] = resumed
            resumed_count += 1
            processed_count += task.signature_count

    computed_count = 0

    def report() -> None:
        if progress_callback is not None:
            progress_callback(
                CheapMetricProgress(
                    completed_partition_count=len(results),
                    total_partition_count=len(tasks),
                    computed_partition_count=computed_count,
                    resumed_partition_count=resumed_count,
                    processed_signature_count=processed_count,
                    elapsed_seconds=perf_counter() - start_time,
                )
            )

    if resumed_count:
        report()

    if worker_count == 1:
        for task in missing_tasks:
            result = _compute_metric_partition_worker(
                str(canonical_signature_path),
                source_manifest,
                str(workspace),
                task,
            )
            results[task.partition_id] = result
            computed_count += 1
            processed_count += task.signature_count
            report()
    elif missing_tasks:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=context,
        ) as executor:
            future_to_task = {
                executor.submit(
                    _compute_metric_partition_worker,
                    str(canonical_signature_path),
                    source_manifest,
                    str(workspace),
                    task,
                ): task
                for task in missing_tasks
            }
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                result = future.result()
                results[task.partition_id] = result
                computed_count += 1
                processed_count += task.signature_count
                report()

    ordered_results = tuple(results[task.partition_id] for task in tasks)

    if len(ordered_results) != len(tasks):
        raise RuntimeError("Cheap metric partition coverage is incomplete.")
    if sum(result.signature_count for result in ordered_results) != (
        EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
    ):
        raise RuntimeError("Cheap metric signature coverage is incomplete.")

    global_directory = workspace / "global"
    global_directory.mkdir(parents=True, exist_ok=True)
    global_path = global_directory / "cheap_dynamics_metrics.npy"
    global_audit_path = global_directory / "cheap_dynamics_metrics.json"
    partition_manifest = hashlib.sha256(
        json.dumps(
            [
                {
                    "partition_id": result.partition_id,
                    "output_sha256": result.output_sha256,
                }
                for result in ordered_results
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    global_valid = False
    if global_path.is_file() and global_audit_path.is_file():
        try:
            audit = json.loads(global_audit_path.read_text(encoding="utf-8"))
            global_valid = (
                audit.get("stage_version")
                == SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION
                and audit.get("source_manifest_sha256") == source_manifest
                and audit.get("partition_manifest_sha256") == partition_manifest
                and _file_sha256(global_path) == audit.get("global_metrics_sha256")
            )
            if global_valid:
                global_array = np.load(global_path, mmap_mode="r", allow_pickle=False)
                global_valid = (
                    global_array.shape
                    == (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,)
                    and global_array.dtype == CHEAP_DYNAMICS_DTYPE
                )
        except (OSError, ValueError, json.JSONDecodeError):
            global_valid = False

    if not global_valid:
        temporary_path = global_directory / ".cheap_dynamics_metrics.build.npy"
        temporary_path.unlink(missing_ok=True)
        target = np.lib.format.open_memmap(
            temporary_path,
            mode="w+",
            dtype=CHEAP_DYNAMICS_DTYPE,
            shape=(EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,),
        )
        for result in ordered_results:
            source = np.load(result.output_path, mmap_mode="r", allow_pickle=False)
            target[result.rank_start : result.rank_end] = source
        target.flush()
        del target
        _replace_path_with_retry(temporary_path, global_path)
        global_digest = _file_sha256(global_path)
        _atomic_write_json(
            global_audit_path,
            {
                "stage_version": SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION,
                "source_manifest_sha256": source_manifest,
                "partition_manifest_sha256": partition_manifest,
                "global_metrics_sha256": global_digest,
                "signature_count": EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
                "dtype": CHEAP_DYNAMICS_DTYPE.descr,
            },
        )

    elapsed_seconds = perf_counter() - start_time
    return global_path, ordered_results, elapsed_seconds


def _build_structural_group_tables() -> dict[str, object]:
    """Build exact finite cost-robustness group relations."""

    groups = []
    lookup = np.full((EDGE_COUNT_WIDTH, MAX_EDGE_COUNT + 1), -1, dtype=np.int16)

    for offset, edge_count in enumerate(range(MIN_EDGE_COUNT, MAX_EDGE_COUNT + 1)):
        for numerator in range(edge_count + 1):
            group_id = len(groups)
            groups.append((edge_count, numerator))
            lookup[offset, numerator] = group_id

    no_worse_indices = []
    strict_structural_indices = []

    for target_edge, target_numerator in groups:
        no_worse = []
        strict = []
        for candidate_id, (candidate_edge, candidate_numerator) in enumerate(groups):
            structurally_no_worse = (
                candidate_edge <= target_edge
                and candidate_numerator * target_edge
                >= target_numerator * candidate_edge
            )
            if structurally_no_worse:
                no_worse.append(candidate_id)
                if (
                    candidate_edge < target_edge
                    or candidate_numerator * target_edge
                    > target_numerator * candidate_edge
                ):
                    strict.append(candidate_id)
        no_worse_indices.append(np.asarray(no_worse, dtype=np.int16))
        strict_structural_indices.append(np.asarray(strict, dtype=np.int16))

    return {
        "groups": tuple(groups),
        "lookup": lookup,
        "no_worse_indices": tuple(no_worse_indices),
        "strict_structural_indices": tuple(strict_structural_indices),
    }


_GROUP_TABLES: Final[dict[str, object]] = _build_structural_group_tables()


def _energy_no_worse_limit(value: float) -> float:
    """Return the exact upper energy limit for a formal no-worse comparison."""

    return float(
        (value + WORST_CASE_ERROR_ENERGY_ATOL)
        / (1.0 - WORST_CASE_ERROR_ENERGY_RTOL)
    )


def _energy_strict_limit(value: float) -> float:
    """Return the exclusive upper limit for formal strict energy improvement."""

    return float(
        value * (1.0 - WORST_CASE_ERROR_ENERGY_RTOL)
        - WORST_CASE_ERROR_ENERGY_ATOL
    )


def _settling_no_worse_limit(value: np.ndarray) -> np.ndarray:
    """Return formal no-worse upper limits against target lower bounds."""

    return (
        np.asarray(value, dtype=np.float64) + SETTLING_TIME_ATOL
    ) / (1.0 - SETTLING_TIME_RTOL)


def _settling_strict_limit(value: np.ndarray) -> np.ndarray:
    """Return exclusive strict-improvement limits for settling bounds."""

    return (
        np.asarray(value, dtype=np.float64)
        * (1.0 - SETTLING_TIME_RTOL)
        - SETTLING_TIME_ATOL
    )


def _update_group_minima(
    group_minima: np.ndarray,
    signature_indices: np.ndarray,
    *,
    skyline_masks: np.ndarray,
    best_survival_plus_one: np.ndarray,
    upper_bounds: np.ndarray,
) -> None:
    """Update exact structural-group minimum upper bounds."""

    lookup = np.asarray(_GROUP_TABLES["lookup"])
    indices = np.asarray(signature_indices, dtype=np.int64)

    if indices.size == 0:
        return

    masks = np.asarray(skyline_masks[indices], dtype=np.uint32)

    for offset in range(EDGE_COUNT_WIDTH):
        active = (masks & np.uint32(1 << offset)) != 0
        if not bool(np.any(active)):
            continue
        active_indices = indices[active]
        numerators = (
            np.asarray(best_survival_plus_one[active_indices, offset], dtype=np.int16)
            - 1
        )
        group_ids = lookup[offset, numerators]
        if bool(np.any(group_ids < 0)):
            raise RuntimeError("A structural skyline pair has an invalid group.")
        np.minimum.at(group_minima, group_ids, upper_bounds[active_indices])


def _closure_minima(
    group_minima: np.ndarray,
    relation: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Return one exact structural relation closure of minimum bounds."""

    output = np.full(len(relation), np.inf, dtype=np.float64)

    for group_id, candidate_ids in enumerate(relation):
        if candidate_ids.size:
            output[group_id] = float(np.min(group_minima[candidate_ids]))

    return output


def screen_scope_with_certified_intervals(
    best_survival_plus_one: np.ndarray,
    skyline_masks: np.ndarray,
    cheap_metrics: np.ndarray,
    *,
    block_size: int = DEFAULT_INTERVAL_BLOCK_SIZE,
) -> tuple[np.ndarray, dict[str, int]]:
    """Conservatively retain all possible Pareto and fastest signatures.

    Energy-sorted blocks intentionally use the smallest energy threshold inside
    each block.  This can retain extra signatures, but it can never screen an
    uncertified signature.  Setting ``block_size=1`` gives the strongest result
    from the implemented interval rule.
    """

    best = np.asarray(best_survival_plus_one)
    masks = np.asarray(skyline_masks, dtype=np.uint32)
    metrics = np.asarray(cheap_metrics)

    if best.ndim != 2 or best.shape[1] != EDGE_COUNT_WIDTH:
        raise ValueError("best_survival_plus_one has an invalid shape.")
    if masks.shape != (best.shape[0],):
        raise ValueError("skyline_masks shape is inconsistent.")
    if metrics.shape != (best.shape[0],) or metrics.dtype != CHEAP_DYNAMICS_DTYPE:
        raise ValueError("cheap_metrics shape or dtype is inconsistent.")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer.")

    present_indices = np.flatnonzero(masks)
    flags = np.zeros(best.shape[0], dtype=np.uint8)

    if present_indices.size == 0:
        return flags, {
            "present_signature_count": 0,
            "structural_skyline_pair_count": 0,
            "pareto_possible_signature_count": 0,
            "fastest_possible_signature_count": 0,
            "required_signature_count": 0,
        }

    energy = np.asarray(metrics["worst_case_error_energy"], dtype=np.float64)
    lower = np.asarray(metrics["settling_lower_bound_eps_0_02"], dtype=np.float64)
    upper = np.asarray(metrics["settling_upper_bound_eps_0_02"], dtype=np.float64)
    local_order = np.argsort(energy[present_indices], kind="stable")
    ordered = present_indices[local_order]
    ordered_energy = energy[ordered]
    pareto_possible = np.zeros(best.shape[0], dtype=np.uint8)
    group_count = len(_GROUP_TABLES["groups"])
    no_worse_group_min = np.full(group_count, np.inf, dtype=np.float64)
    strict_energy_group_min = np.full(group_count, np.inf, dtype=np.float64)
    no_worse_pointer = 0
    strict_pointer = 0
    lookup = np.asarray(_GROUP_TABLES["lookup"])
    no_worse_relation = _GROUP_TABLES["no_worse_indices"]
    strict_relation = _GROUP_TABLES["strict_structural_indices"]

    for block_start in range(0, ordered.size, block_size):
        block_stop = min(ordered.size, block_start + block_size)
        target_indices = ordered[block_start:block_stop]
        minimum_target_energy = float(ordered_energy[block_start])
        no_worse_stop = int(
            np.searchsorted(
                ordered_energy,
                _energy_no_worse_limit(minimum_target_energy),
                side="right",
            )
        )
        strict_stop = int(
            np.searchsorted(
                ordered_energy,
                _energy_strict_limit(minimum_target_energy),
                side="left",
            )
        )
        _update_group_minima(
            no_worse_group_min,
            ordered[no_worse_pointer:no_worse_stop],
            skyline_masks=masks,
            best_survival_plus_one=best,
            upper_bounds=upper,
        )
        no_worse_pointer = no_worse_stop
        _update_group_minima(
            strict_energy_group_min,
            ordered[strict_pointer:strict_stop],
            skyline_masks=masks,
            best_survival_plus_one=best,
            upper_bounds=upper,
        )
        strict_pointer = strict_stop
        strict_structural_closure = _closure_minima(
            no_worse_group_min,
            strict_relation,
        )
        strict_energy_closure = _closure_minima(
            strict_energy_group_min,
            no_worse_relation,
        )
        no_worse_closure = _closure_minima(
            no_worse_group_min,
            no_worse_relation,
        )
        target_masks = masks[target_indices]
        all_pairs_dominated = np.ones(target_indices.size, dtype=bool)
        no_worse_time_limit = _settling_no_worse_limit(lower[target_indices])
        strict_time_limit = _settling_strict_limit(lower[target_indices])

        for offset in range(EDGE_COUNT_WIDTH):
            active = (target_masks & np.uint32(1 << offset)) != 0
            if not bool(np.any(active)):
                continue
            active_indices = target_indices[active]
            numerators = (
                np.asarray(best[active_indices, offset], dtype=np.int16) - 1
            )
            group_ids = lookup[offset, numerators]
            dominated = (
                strict_structural_closure[group_ids]
                <= no_worse_time_limit[active]
            ) | (
                strict_energy_closure[group_ids]
                <= no_worse_time_limit[active]
            ) | (
                no_worse_closure[group_ids]
                < strict_time_limit[active]
            )
            block_condition = np.ones(target_indices.size, dtype=bool)
            block_condition[active] = dominated
            all_pairs_dominated &= block_condition

        pareto_possible[target_indices[~all_pairs_dominated]] = 1

    scope_min_upper = float(np.min(upper[present_indices]))
    fastest_possible_local = scope_min_upper >= _settling_strict_limit(
        lower[present_indices]
    )
    fastest_possible = np.zeros(best.shape[0], dtype=np.uint8)
    fastest_possible[present_indices[fastest_possible_local]] = 1
    flags[:] = np.maximum(pareto_possible, fastest_possible)
    pair_count = 0

    for offset in range(EDGE_COUNT_WIDTH):
        pair_count += int(np.count_nonzero(masks & np.uint32(1 << offset)))

    summary = {
        "present_signature_count": int(present_indices.size),
        "structural_skyline_pair_count": pair_count,
        "pareto_possible_signature_count": int(np.count_nonzero(pareto_possible)),
        "fastest_possible_signature_count": int(np.count_nonzero(fastest_possible)),
        "required_signature_count": int(np.count_nonzero(flags)),
    }
    return flags, summary


def _load_validated_sources(project_root: Path) -> dict[str, object]:
    """Load and verify all sealed stage-30 through stage-32 sources."""

    compact_audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_compact_feature_materialization.json"
    )
    canonical_audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_dynamics_canonicalization.json"
    )
    screening_audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_dynamics_screening_analysis.json"
    )

    for path in (compact_audit_path, canonical_audit_path, screening_audit_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required seven-node audit is missing: {path}")

    compact = json.loads(compact_audit_path.read_text(encoding="utf-8"))
    canonical = json.loads(canonical_audit_path.read_text(encoding="utf-8"))
    screening = json.loads(screening_audit_path.read_text(encoding="utf-8"))

    expectations = (
        (compact, "topology_count", EXPECTED_TOPOLOGY_COUNT),
        (compact, "raw_dynamic_signature_count", EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT),
        (compact, "feature_coverage_passed", True),
        (canonical, "topology_count", EXPECTED_TOPOLOGY_COUNT),
        (
            canonical,
            "permutation_canonical_signature_count",
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        ),
        (canonical, "canonical_mapping_complete", True),
        (
            screening,
            "canonical_dynamic_signature_count",
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        ),
        (screening, "source_partition_count", EXPECTED_SOURCE_PARTITION_COUNT),
        (screening, "structural_screening_complete", True),
        (screening, "benchmark_complete", True),
    )

    if any(payload.get(key) != value for payload, key, value in expectations):
        raise RuntimeError("A sealed seven-node source audit is inconsistent.")

    canonical_signature_path = Path(str(canonical["canonical_signature_path"]))
    raw_signature_path = Path(str(compact["raw_signature_path"]))
    mapping_path = Path(str(canonical["canonical_mapping_path"]))
    global_best_path = Path(str(screening["global_best_survival_path"]))
    global_masks_path = Path(str(screening["global_skyline_masks_path"]))

    digest_pairs = (
        (canonical_signature_path, canonical["canonical_signature_sha256"]),
        (raw_signature_path, compact["raw_signature_file_sha256"]),
        (mapping_path, canonical["canonical_mapping_sha256"]),
        (global_best_path, screening["global_best_survival_sha256"]),
        (global_masks_path, screening["global_skyline_masks_sha256"]),
    )

    for path, expected_digest in digest_pairs:
        if not path.is_file() or _file_sha256(path) != expected_digest:
            raise RuntimeError(f"Seven-node source digest failed: {path}")

    canonical_signatures = np.load(
        canonical_signature_path,
        mmap_mode="r",
        allow_pickle=False,
    )
    raw_signatures = np.load(raw_signature_path, mmap_mode="r", allow_pickle=False)
    mapping = np.load(mapping_path, mmap_mode="r", allow_pickle=False)
    global_best = np.load(global_best_path, mmap_mode="r", allow_pickle=False)
    global_masks = np.load(global_masks_path, mmap_mode="r", allow_pickle=False)

    if canonical_signatures.shape != (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,):
        raise RuntimeError("Canonical signature source shape changed.")
    if raw_signatures.shape != (EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,):
        raise RuntimeError("Raw signature source shape changed.")
    if mapping.shape != (EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,):
        raise RuntimeError("Canonical mapping source shape changed.")
    if global_best.shape != (
        EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        EDGE_COUNT_WIDTH,
    ):
        raise RuntimeError("Global structural table shape changed.")
    if global_masks.shape != (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,):
        raise RuntimeError("Global structural mask shape changed.")

    source_manifest = hashlib.sha256(
        json.dumps(
            {
                "canonical_signature_sha256": canonical["canonical_signature_sha256"],
                "canonical_mapping_sha256": canonical["canonical_mapping_sha256"],
                "raw_signature_sha256": compact["raw_signature_file_sha256"],
                "feature_manifest_sha256": compact["feature_manifest_sha256"],
                "global_best_survival_sha256": screening[
                    "global_best_survival_sha256"
                ],
                "global_skyline_masks_sha256": screening[
                    "global_skyline_masks_sha256"
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return {
        "compact_audit": compact,
        "canonical_audit": canonical,
        "screening_audit": screening,
        "canonical_signature_path": canonical_signature_path,
        "canonical_signatures": canonical_signatures,
        "raw_signatures": raw_signatures,
        "mapping": mapping,
        "global_best": global_best,
        "global_masks": global_masks,
        "source_manifest": source_manifest,
    }


def _feature_paths(feature_workspace: Path, task: object) -> tuple[Path, Path]:
    """Return one deterministic compact feature and audit path."""

    feature_path = (
        feature_workspace
        / "partitions"
        / str(task.configuration_id)
        / f"edge_count={int(task.edge_count):02d}"
        / f"{task.partition_id}.features.bin"
    )
    return feature_path, feature_path.with_suffix(".json")


def _read_feature_array(path: Path, record_count: int) -> np.memmap:
    """Open one compact feature shard after size validation."""

    expected_size = _FEATURE_HEADER_SIZE + record_count * _FEATURE_DTYPE.itemsize
    if path.stat().st_size != expected_size:
        raise RuntimeError(f"Compact feature size changed: {path}")
    return np.memmap(
        path,
        dtype=_FEATURE_DTYPE,
        mode="r",
        offset=_FEATURE_HEADER_SIZE,
        shape=(record_count,),
    )


def _update_configuration_best(
    configuration_best: np.ndarray,
    *,
    feature_array: np.ndarray,
    edge_count: int,
    raw_signatures: np.ndarray,
    mapping: np.ndarray,
    canonical_signatures: np.ndarray,
) -> int:
    """Map one feature shard into one exact configuration table."""

    raw_codes = np.asarray(feature_array["raw_dynamics_code"], dtype=np.uint64)
    raw_indices = np.searchsorted(raw_signatures, raw_codes)
    if bool(np.any(raw_indices >= raw_signatures.size)):
        raise RuntimeError("A feature raw code is absent from the source.")
    if not bool(np.all(raw_signatures[raw_indices] == raw_codes)):
        raise RuntimeError("A feature raw code failed exact lookup.")
    canonical_codes = np.asarray(mapping[raw_indices], dtype=np.uint64)
    canonical_indices = np.searchsorted(canonical_signatures, canonical_codes)
    if bool(np.any(canonical_indices >= canonical_signatures.size)):
        raise RuntimeError("A canonical feature code is absent from the source.")
    if not bool(np.all(canonical_signatures[canonical_indices] == canonical_codes)):
        raise RuntimeError("A canonical feature code failed exact lookup.")
    totals = np.asarray(feature_array["single_edge_survival_total"], dtype=np.uint8)
    if not bool(np.all(totals == edge_count)):
        raise RuntimeError("A structural robustness denominator changed.")
    encoded = (
        np.asarray(feature_array["single_edge_survive_count"], dtype=np.uint8)
        + np.uint8(1)
    )
    np.maximum.at(
        configuration_best[:, edge_count - MIN_EDGE_COUNT],
        canonical_indices,
        encoded,
    )
    return int(feature_array.size)


def _compute_skyline_masks(best: np.ndarray) -> np.ndarray:
    """Compute exact cost-robustness skyline masks for one dense scope."""

    source = np.asarray(best)
    masks = np.zeros(source.shape[0], dtype=np.uint32)
    best_num = np.zeros(source.shape[0], dtype=np.int16)
    best_den = np.zeros(source.shape[0], dtype=np.int16)

    for offset in range(EDGE_COUNT_WIDTH):
        edge_count = MIN_EDGE_COUNT + offset
        encoded = np.asarray(source[:, offset], dtype=np.int16)
        valid = encoded > 0
        numerator = encoded - 1
        previous = best_den > 0
        dominated = (
            valid
            & previous
            & (best_num * edge_count >= numerator * best_den)
        )
        keep = valid & ~dominated
        masks[keep] |= np.uint32(1 << offset)
        better = valid & (
            ~previous | (numerator * best_den > best_num * edge_count)
        )
        best_num[better] = numerator[better]
        best_den[better] = edge_count

    return masks


def _write_scope_result(
    *,
    scope_id: str,
    workspace: Path,
    flags: np.ndarray,
    counts: dict[str, int],
    source_topology_count: int,
    structural_pair_count: int,
    block_size: int,
    elapsed_seconds: float,
    source_manifest: str,
    metrics_sha256: str,
) -> IntervalScopeSummary:
    """Persist one scope flag array and audit."""

    scope_directory = workspace / "interval_scopes"
    scope_directory.mkdir(parents=True, exist_ok=True)
    flags_path = scope_directory / f"{scope_id}.required_flags.npy"
    audit_path = scope_directory / f"{scope_id}.json"
    _atomic_save_npy(flags_path, np.asarray(flags, dtype=np.uint8))
    flags_digest = _file_sha256(flags_path)
    summary = IntervalScopeSummary(
        scope_id=scope_id,
        source_topology_count=source_topology_count,
        present_signature_count=counts["present_signature_count"],
        structural_skyline_pair_count=structural_pair_count,
        pareto_possible_signature_count=counts["pareto_possible_signature_count"],
        fastest_possible_signature_count=counts["fastest_possible_signature_count"],
        required_signature_count=counts["required_signature_count"],
        certified_pareto_screened_signature_count=(
            counts["present_signature_count"]
            - counts["pareto_possible_signature_count"]
        ),
        certified_fastest_screened_signature_count=(
            counts["present_signature_count"]
            - counts["fastest_possible_signature_count"]
        ),
        screening_block_size=block_size,
        output_flags_path=str(flags_path),
        output_flags_sha256=flags_digest,
        elapsed_seconds=elapsed_seconds,
    )
    payload = asdict(summary)
    payload["stage_version"] = SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION
    payload["source_manifest_sha256"] = source_manifest
    payload["cheap_metrics_sha256"] = metrics_sha256
    _atomic_write_json(audit_path, payload)
    return summary


def _load_scope_result(
    *,
    scope_id: str,
    workspace: Path,
    source_manifest: str,
    metrics_sha256: str,
) -> tuple[IntervalScopeSummary, np.ndarray] | None:
    """Load one completed interval-scope checkpoint if valid."""

    scope_directory = workspace / "interval_scopes"
    audit_path = scope_directory / f"{scope_id}.json"

    if not audit_path.is_file():
        return None

    try:
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
        if payload.get("stage_version") != SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION:
            return None
        if payload.get("source_manifest_sha256") != source_manifest:
            return None
        if payload.get("cheap_metrics_sha256") != metrics_sha256:
            return None
        flags_path = Path(str(payload["output_flags_path"]))
        if not flags_path.is_file() or _file_sha256(flags_path) != payload.get(
            "output_flags_sha256"
        ):
            return None
        flags = np.load(flags_path, mmap_mode="r", allow_pickle=False)
        if flags.shape != (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,):
            return None
        summary_fields = {
            field.name: payload[field.name]
            for field in IntervalScopeSummary.__dataclass_fields__.values()
        }
        return IntervalScopeSummary(**summary_fields), flags
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def run_complete_seven_node_cheap_dynamics_interval_screening(
    *,
    project_root: str | Path,
    worker_count: int = DEFAULT_METRIC_WORKERS,
    metric_partition_size: int = DEFAULT_METRIC_PARTITION_SIZE,
    interval_block_size: int = DEFAULT_INTERVAL_BLOCK_SIZE,
    metric_progress_callback: Callable[[CheapMetricProgress], None] | None = None,
    scope_progress_callback: Callable[[str, int, int], None] | None = None,
) -> CheapDynamicsIntervalSummary:
    """Run all cheap dynamics and conservative global/configuration screening."""

    from ooda_topology.search.seven_node_exact_search import (
        DEFAULT_SEVEN_NODE_PARTITION_SIZE,
        build_exact_search_partition_tasks,
    )

    root = Path(project_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError("project_root does not exist.")
    if shutil.disk_usage(root).free / (1024.0**3) < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError("Free disk space is below the stage safety floor.")
    if scope_progress_callback is not None and not callable(scope_progress_callback):
        raise ValueError("scope_progress_callback must be callable or None.")

    start_time = perf_counter()
    sources = _load_validated_sources(root)
    source_manifest = str(sources["source_manifest"])
    workspace = (
        root
        / "data"
        / "intermediate"
        / "seven_node_cheap_dynamics_interval_v1"
    )
    workspace.mkdir(parents=True, exist_ok=True)
    metrics_path, metric_results, metric_elapsed = _materialize_cheap_metrics(
        canonical_signature_path=Path(sources["canonical_signature_path"]),
        source_manifest=source_manifest,
        workspace=workspace,
        worker_count=worker_count,
        partition_size=metric_partition_size,
        progress_callback=metric_progress_callback,
    )
    metrics_sha256 = _file_sha256(metrics_path)
    metrics = np.load(metrics_path, mmap_mode="r", allow_pickle=False)
    maximum_residual = max(
        result.maximum_lyapunov_residual_relative for result in metric_results
    )
    computed_metric_count = sum(result.status == "computed" for result in metric_results)
    resumed_metric_count = sum(result.status == "resumed" for result in metric_results)
    metric_throughput = EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT / max(
        metric_elapsed,
        np.finfo(np.float64).tiny,
    )
    global_required = np.zeros(
        EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        dtype=np.uint8,
    )
    scope_summaries: list[IntervalScopeSummary] = []
    global_loaded = _load_scope_result(
        scope_id="GLOBAL",
        workspace=workspace,
        source_manifest=source_manifest,
        metrics_sha256=metrics_sha256,
    )

    if global_loaded is None:
        scope_start = perf_counter()
        global_flags, counts = screen_scope_with_certified_intervals(
            sources["global_best"],
            sources["global_masks"],
            metrics,
            block_size=interval_block_size,
        )
        global_summary = _write_scope_result(
            scope_id="GLOBAL",
            workspace=workspace,
            flags=global_flags,
            counts=counts,
            source_topology_count=EXPECTED_TOPOLOGY_COUNT,
            structural_pair_count=counts["structural_skyline_pair_count"],
            block_size=interval_block_size,
            elapsed_seconds=perf_counter() - scope_start,
            source_manifest=source_manifest,
            metrics_sha256=metrics_sha256,
        )
    else:
        global_summary, global_flags = global_loaded

    global_required[:] = np.maximum(global_required, np.asarray(global_flags))
    scope_summaries.append(global_summary)
    tasks = build_exact_search_partition_tasks(
        partition_size=DEFAULT_SEVEN_NODE_PARTITION_SIZE,
    )
    tasks_by_configuration: dict[str, list[object]] = defaultdict(list)

    for task in tasks:
        tasks_by_configuration[str(task.configuration_id)].append(task)

    compact_audit = dict(sources["compact_audit"])
    feature_workspace = Path(str(compact_audit["workspace"]))
    configuration_ids = sorted(tasks_by_configuration)

    for configuration_index, configuration_id in enumerate(configuration_ids, start=1):
        loaded = _load_scope_result(
            scope_id=configuration_id,
            workspace=workspace,
            source_manifest=source_manifest,
            metrics_sha256=metrics_sha256,
        )
        if loaded is not None:
            scope_summary, scope_flags = loaded
        else:
            scope_start = perf_counter()
            best_path = workspace / "staging" / f"{configuration_id}.best.npy"
            best_path.parent.mkdir(parents=True, exist_ok=True)
            best_path.unlink(missing_ok=True)
            configuration_best = np.lib.format.open_memmap(
                best_path,
                mode="w+",
                dtype="u1",
                shape=(
                    EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
                    EDGE_COUNT_WIDTH,
                ),
            )
            configuration_best[:] = 0
            configuration_best.flush()
            topology_count = 0

            for task in sorted(
                tasks_by_configuration[configuration_id],
                key=lambda item: (
                    int(item.edge_count),
                    int(item.rank_start),
                    str(item.partition_id),
                ),
            ):
                feature_path, audit_path = _feature_paths(feature_workspace, task)
                if not feature_path.is_file() or not audit_path.is_file():
                    raise FileNotFoundError(
                        f"Compact feature source is missing: {task.partition_id}"
                    )
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                record_count = int(audit.get("topology_count", -1))
                if record_count < 0 or audit.get("partition_id") != task.partition_id:
                    raise RuntimeError("A compact feature audit is invalid.")
                if audit.get("configuration_id") != configuration_id:
                    raise RuntimeError("A compact feature configuration changed.")
                if _file_sha256(feature_path) != audit.get("feature_records_sha256"):
                    raise RuntimeError("A compact feature digest changed.")
                feature_array = _read_feature_array(feature_path, record_count)
                topology_count += _update_configuration_best(
                    configuration_best,
                    feature_array=feature_array,
                    edge_count=int(task.edge_count),
                    raw_signatures=sources["raw_signatures"],
                    mapping=sources["mapping"],
                    canonical_signatures=sources["canonical_signatures"],
                )
                del feature_array

            configuration_best.flush()
            configuration_masks = _compute_skyline_masks(configuration_best)
            scope_flags, counts = screen_scope_with_certified_intervals(
                configuration_best,
                configuration_masks,
                metrics,
                block_size=interval_block_size,
            )
            scope_summary = _write_scope_result(
                scope_id=configuration_id,
                workspace=workspace,
                flags=scope_flags,
                counts=counts,
                source_topology_count=topology_count,
                structural_pair_count=counts["structural_skyline_pair_count"],
                block_size=interval_block_size,
                elapsed_seconds=perf_counter() - scope_start,
                source_manifest=source_manifest,
                metrics_sha256=metrics_sha256,
            )
            del configuration_masks
            del configuration_best
            best_path.unlink(missing_ok=True)
            if topology_count <= 0:
                raise RuntimeError("A configuration contains no topology records.")

        global_required[:] = np.maximum(global_required, np.asarray(scope_flags))
        scope_summaries.append(scope_summary)
        if scope_progress_callback is not None:
            scope_progress_callback(
                configuration_id,
                configuration_index,
                len(configuration_ids),
            )

    configuration_topology_total = sum(
        summary.source_topology_count
        for summary in scope_summaries
        if summary.scope_id != "GLOBAL"
    )
    if configuration_topology_total != EXPECTED_TOPOLOGY_COUNT:
        raise RuntimeError("Configuration interval source coverage is incomplete.")

    required_flags_path = workspace / "global" / "interval_required_flags.npy"
    _atomic_save_npy(required_flags_path, global_required)
    required_flags_sha256 = _file_sha256(required_flags_path)
    required_count = int(np.count_nonzero(global_required))
    screened_count = EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT - required_count
    screening_audit = dict(sources["screening_audit"])
    strict_throughput = float(screening_audit["best_strict_signatures_per_second"])
    projected_hours = required_count / strict_throughput / 3600.0
    scope_summary_path = (
        root
        / "results"
        / "tables"
        / "seven_node_interval_screening_scopes.csv"
    )
    scope_payload = [asdict(summary) for summary in scope_summaries]
    _atomic_write_csv(
        scope_summary_path,
        fieldnames=list(scope_payload[0]),
        rows=scope_payload,
    )
    elapsed_seconds = perf_counter() - start_time
    global_audit_path = (
        root
        / "results"
        / "logs"
        / "seven_node_cheap_dynamics_interval_screening.json"
    )
    summary = CheapDynamicsIntervalSummary(
        stage_version=SEVEN_NODE_CHEAP_DYNAMICS_INTERVAL_VERSION,
        topology_count=EXPECTED_TOPOLOGY_COUNT,
        canonical_dynamic_signature_count=EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        source_partition_count=EXPECTED_SOURCE_PARTITION_COUNT,
        configuration_count=EXPECTED_CONFIGURATION_COUNT,
        metric_partition_count=len(metric_results),
        computed_metric_partition_count=int(computed_metric_count),
        resumed_metric_partition_count=int(resumed_metric_count),
        cheap_metric_signature_count=EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        cheap_metric_signatures_per_second=metric_throughput,
        maximum_lyapunov_residual_relative=maximum_residual,
        interval_required_signature_count=required_count,
        interval_screened_signature_count=screened_count,
        interval_required_signature_ratio=(
            required_count / EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ),
        projected_strict_eps_0_02_hours=projected_hours,
        projected_strict_eps_0_02_within_twelve_hours=projected_hours <= 12.0,
        cheap_metrics_complete=True,
        interval_screening_complete=True,
        source_coverage_passed=True,
        formal_library_materialized=False,
        metrics_complete=False,
        pareto_complete=False,
        elapsed_seconds=elapsed_seconds,
        workspace=str(workspace),
        cheap_metrics_path=str(metrics_path),
        interval_required_flags_path=str(required_flags_path),
        scope_summary_path=str(scope_summary_path),
        global_audit_path=str(global_audit_path),
    )
    payload = asdict(summary)
    payload["source_manifest_sha256"] = source_manifest
    payload["cheap_metrics_sha256"] = metrics_sha256
    payload["interval_required_flags_sha256"] = required_flags_sha256
    payload["scope_summaries"] = scope_payload
    payload["strict_throughput_source_audit"] = str(
        screening_audit["global_audit_path"]
    )
    _atomic_write_json(global_audit_path, payload)
    return summary
