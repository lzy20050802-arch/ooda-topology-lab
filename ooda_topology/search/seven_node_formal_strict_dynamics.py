"""Resumable formal strict-settling computation for seven-node dynamics.

This stage computes the certified mathematical worst-case settling time at
``epsilon = 0.02`` for every permutation-canonical seven-node grounded-
Laplacian signature.  It reuses three exact equivalences:

* positive-definite symmetric-part certificates use the validated fast solver;
* transpose-equivalent full matrices share the same singular-value trajectory;
* block-direct-sum matrices use the maximum settling time of their components.

All remaining tasks use the frozen non-monotone strict solver.  Partition files,
SHA-256 manifests, and deterministic task arrays make the stage resumable and
auditable on Windows.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import multiprocessing
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np

from ooda_topology.metrics.exact_positive_contraction import (
    exact_symmetric_part_positive_definite_certificate,
    strict_worst_case_settling_time_exact_pd,
)
from ooda_topology.metrics.numerical_policy import (
    FORMAL_SETTLING_TIME_TOLERANCE,
    NUMERICAL_POLICY_VERSION,
)
from ooda_topology.metrics.settling import (
    StrictSettlingTimeResult,
    strict_worst_case_settling_time,
)
from ooda_topology.metrics.transition import (
    build_lyapunov_tail_bound,
    state_transition_worst_case_norm,
)
from ooda_topology.search.seven_node_compact_materialization import (
    decode_raw_dynamics_code,
)

SEVEN_NODE_FORMAL_STRICT_DYNAMICS_VERSION: Final[str] = (
    "seven-node-formal-strict-dynamics-1.0.0"
)
THRESHOLD: Final[float] = 0.02
EXPECTED_SIGNATURE_COUNT: Final[int] = 5_778_323
EXPECTED_TRANSPOSE_REPRESENTATIVE_COUNT: Final[int] = 5_772_208
EXPECTED_TRANSPOSE_REUSE_COUNT: Final[int] = 6_115
EXPECTED_POSITIVE_DEFINITE_REPRESENTATIVE_COUNT: Final[int] = 4_333_583
EXPECTED_FALLBACK_REPRESENTATIVE_COUNT: Final[int] = 1_438_625
EXPECTED_CONNECTED_FALLBACK_COUNT: Final[int] = 1_426_200
EXPECTED_DECOMPOSABLE_FALLBACK_COUNT: Final[int] = 12_425
EXPECTED_SMALL_COMPONENT_OCCURRENCE_COUNT: Final[int] = 24_986
EXPECTED_UNIQUE_SMALL_COMPONENT_COUNT: Final[int] = 12_052
EXPECTED_POSITIVE_DEFINITE_SMALL_COMPONENT_COUNT: Final[int] = 5
EXPECTED_GENERAL_TASK_COUNT: Final[int] = 1_438_247
DEFAULT_FAST_PARTITION_SIZE: Final[int] = 50_000
DEFAULT_GENERAL_PARTITION_SIZE: Final[int] = 5_000
DEFAULT_GENERAL_WORKER_COUNT: Final[int] = 8
MINIMUM_FREE_DISK_GIB: Final[float] = 10.0
_ATOMIC_REPLACE_ATTEMPTS: Final[int] = 20
_ATOMIC_INITIAL_DELAY_SECONDS: Final[float] = 0.05
_ATOMIC_MAX_DELAY_SECONDS: Final[float] = 1.0
GENERAL_SUBDIVISION_BUDGETS: Final[tuple[int, ...]] = (
    200_000,
    1_000_000,
    5_000_000,
    25_000_000,
    100_000_000,
)
_MAXIMUM_SUBDIVISIONS_ERROR: Final[str] = (
    "The strict settling-time search exceeded maximum_subdivisions."
)
_UINT32_SENTINEL: Final[int] = int(np.iinfo(np.uint32).max)
_UINT64_SENTINEL: Final[int] = int(np.iinfo(np.uint64).max)

TASK_FULL_FAST: Final[int] = 1
TASK_SMALL_FAST: Final[int] = 2
TASK_FULL_GENERAL: Final[int] = 3
TASK_SMALL_GENERAL: Final[int] = 4

SOLVER_EXACT_PD: Final[int] = 1
SOLVER_GENERAL: Final[int] = 2
SOLVER_DIRECT_SUM: Final[int] = 3
SOLVER_TRANSPOSE_REUSE: Final[int] = 4

REFERENCE_FULL_SIGNATURE: Final[int] = 1
REFERENCE_SMALL_COMPONENT: Final[int] = 2

FORMAL_TASK_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("task_kind", "u1"),
        ("source_index", "<u4"),
    ],
    align=False,
)

SMALL_COMPONENT_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("matrix_size", "u1"),
        ("matrix_flat", "i1", (36,)),
        ("positive_definite", "u1"),
    ],
    align=False,
)

COMPONENT_REFERENCE_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("reference_kind", "u1"),
        ("source_index", "<u4"),
    ],
    align=False,
)

FORMAL_RESULT_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("settling_time_upper_bound", "<f8"),
        ("last_uncertified_interval_start", "<f8"),
        ("crossing_estimate", "<f8"),
        ("latest_observed_above_time", "<f8"),
        ("tail_certification_time", "<f8"),
        ("norm_at_certified_upper", "<f8"),
        ("tail_bound_at_certification", "<f8"),
        ("crossing_residual", "<f8"),
        ("function_evaluation_count", "<u4"),
        ("interval_subdivision_count", "<u4"),
        ("certified_interval_count", "<u4"),
        ("solver_kind", "u1"),
        ("component_count", "u1"),
    ],
    align=False,
)

CANONICAL_STRICT_METRIC_DTYPE: Final[np.dtype] = np.dtype(
    FORMAL_RESULT_DTYPE.descr + [("representative_index", "<u4")],
    align=False,
)

if FORMAL_TASK_DTYPE.itemsize != 5:
    raise RuntimeError("Unexpected formal task record width.")
if SMALL_COMPONENT_DTYPE.itemsize != 38:
    raise RuntimeError("Unexpected small-component record width.")
if COMPONENT_REFERENCE_DTYPE.itemsize != 5:
    raise RuntimeError("Unexpected component-reference record width.")
if FORMAL_RESULT_DTYPE.itemsize != 78:
    raise RuntimeError("Unexpected formal result record width.")
if CANONICAL_STRICT_METRIC_DTYPE.itemsize != 82:
    raise RuntimeError("Unexpected canonical strict-metric record width.")


@dataclass(frozen=True, slots=True)
class FormalStrictPartitionTask:
    """One stable half-open task-array partition."""

    partition_id: str
    family: str
    rank_start: int
    rank_end: int
    partition_index: int
    partition_count: int

    @property
    def task_count(self) -> int:
        """Return the number of formal solver tasks."""

        return self.rank_end - self.rank_start


@dataclass(frozen=True, slots=True)
class FormalStrictPartitionResult:
    """One verified completed formal solver shard."""

    partition_id: str
    family: str
    rank_start: int
    rank_end: int
    task_count: int
    output_path: str
    output_sha256: str
    maximum_uncertainty_width: float
    status: str
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class FormalExecutionPlanSummary:
    """Stable execution-plan paths and exact source counts."""

    stage_version: str
    canonical_signature_count: int
    transpose_representative_count: int
    transpose_reuse_count: int
    positive_definite_representative_count: int
    fallback_representative_count: int
    connected_fallback_count: int
    decomposable_fallback_count: int
    small_component_occurrence_count: int
    unique_small_component_count: int
    positive_definite_small_component_count: int
    small_component_equivalence_mode: str
    fast_task_count: int
    general_task_count: int
    source_coverage_passed: bool
    direct_sum_counts_match_sealed_analysis: bool
    workspace: str
    positive_definite_indices_path: str
    fallback_indices_path: str
    connected_fallback_indices_path: str
    component_counts_path: str
    component_offsets_path: str
    component_references_path: str
    small_component_catalog_path: str
    fast_tasks_path: str
    general_tasks_path: str
    plan_audit_path: str


@dataclass(frozen=True, slots=True)
class FormalStrictProgress:
    """User-facing progress for one solver family."""

    family: str
    completed_partition_count: int
    total_partition_count: int
    computed_partition_count: int
    resumed_partition_count: int
    processed_task_count: int
    total_task_count: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class FormalStrictDynamicsSummary:
    """Global formal seven-node strict-settling completion summary."""

    stage_version: str
    numerical_policy_version: str
    threshold: float
    canonical_signature_count: int
    transpose_representative_count: int
    transpose_reuse_count: int
    positive_definite_representative_count: int
    fallback_representative_count: int
    connected_fallback_count: int
    decomposable_fallback_count: int
    unique_small_component_count: int
    fast_task_count: int
    general_task_count: int
    computed_fast_partition_count: int
    resumed_fast_partition_count: int
    computed_general_partition_count: int
    resumed_general_partition_count: int
    exact_pd_result_count: int
    general_result_count: int
    direct_sum_result_count: int
    transpose_reuse_result_count: int
    maximum_uncertainty_width: float
    maximum_cheap_lower_bound_violation: float
    maximum_cheap_upper_bound_violation: float
    source_coverage_passed: bool
    direct_sum_identity_passed: bool
    transpose_identity_passed: bool
    certified_interval_width_passed: bool
    cheap_bound_consistency_passed: bool
    formal_metrics_complete: bool
    formal_library_modified: bool
    pareto_complete: bool
    elapsed_seconds: float
    workspace: str
    canonical_metrics_path: str
    canonical_metrics_sha256: str
    fast_task_results_path: str
    general_task_results_path: str
    partition_summary_path: str
    global_audit_path: str


def _file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _close_memmap(array: np.memmap) -> None:
    """Flush and explicitly close a NumPy memmap on every platform."""

    array.flush()
    mmap_handle = getattr(array, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()


def _replace_with_retry(source: Path, destination: Path) -> None:
    """Atomically replace one file with transient Windows-lock retries."""

    delay = _ATOMIC_INITIAL_DELAY_SECONDS
    for attempt in range(_ATOMIC_REPLACE_ATTEMPTS):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == _ATOMIC_REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(delay)
            delay = min(_ATOMIC_MAX_DELAY_SECONDS, 2.0 * delay)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes atomically."""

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
        _replace_with_retry(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    """Write deterministic JSON atomically."""

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _atomic_write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    """Write deterministic CSV atomically."""

    if not rows:
        raise ValueError("rows cannot be empty.")
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Atomically save one NumPy array without pickle."""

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
        _replace_with_retry(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _load_json(path: Path) -> dict[str, object]:
    """Load one JSON object."""

    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}.")
    return payload


def _resolve_recorded_path(
    root: Path,
    recorded: object,
    fallback: Path,
) -> Path:
    """Resolve an audit-recorded path, with a project-root fallback."""

    if recorded is not None:
        candidate = Path(str(recorded))
        if candidate.is_file():
            return candidate
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Required source file is missing: {fallback}")


def direct_sum_components(
    grounded_laplacian: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Return exact block-direct-sum components in deterministic order.

    Two follower indices are adjacent when either directed off-diagonal entry
    between them is nonzero.  Connected components of this undirected sparsity
    graph are exactly the simultaneous row/column blocks of the matrix.
    """

    matrix = np.asarray(grounded_laplacian)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("grounded_laplacian must be a nonempty square matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("grounded_laplacian must contain finite values.")
    rounded = np.rint(matrix)
    if not np.array_equal(matrix, rounded):
        raise ValueError("Direct-sum analysis requires an exact integer matrix.")
    integer_matrix = np.asarray(rounded, dtype=np.int8)
    size = integer_matrix.shape[0]
    unvisited = set(range(size))
    cells: list[tuple[int, ...]] = []

    while unvisited:
        root = min(unvisited)
        stack = [root]
        unvisited.remove(root)
        cell: list[int] = []
        while stack:
            current = stack.pop()
            cell.append(current)
            neighbours = [
                candidate
                for candidate in tuple(unvisited)
                if (
                    integer_matrix[current, candidate] != 0
                    or integer_matrix[candidate, current] != 0
                )
            ]
            for neighbour in neighbours:
                unvisited.remove(neighbour)
                stack.append(neighbour)
        cells.append(tuple(sorted(cell)))

    cells.sort(key=lambda value: value[0])
    return tuple(
        np.asarray(integer_matrix[np.ix_(cell, cell)], dtype=np.int8)
        for cell in cells
    )


def _canonical_small_component_values(
    component: np.ndarray,
    *,
    include_permutations: bool,
    include_transpose: bool,
) -> tuple[int, tuple[int, ...]]:
    """Return one exact canonical component representation."""

    matrix = np.asarray(component)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("component must be a nonempty square matrix.")
    if matrix.shape[0] > 5:
        raise ValueError(
            "A proper component of a six-follower direct sum has size at most five."
        )
    rounded = np.rint(matrix)
    if not np.array_equal(matrix, rounded):
        raise ValueError("component must be exactly integer-valued.")
    integer_matrix = np.asarray(rounded, dtype=np.int8)
    size = int(integer_matrix.shape[0])
    permutations: Iterable[tuple[int, ...]]
    if include_permutations:
        permutations = itertools.permutations(range(size))
    else:
        permutations = (tuple(range(size)),)
    best: tuple[int, ...] | None = None

    for permutation in permutations:
        indices = np.asarray(permutation, dtype=np.intp)
        permuted = integer_matrix[np.ix_(indices, indices)]
        candidate_matrices = (permuted, permuted.T) if include_transpose else (permuted,)
        for candidate_matrix in candidate_matrices:
            candidate = tuple(int(value) for value in candidate_matrix.ravel(order="C"))
            if best is None or candidate < best:
                best = candidate

    if best is None:
        raise RuntimeError("Small-component canonicalization produced no candidate.")
    return size, best


def canonicalize_small_component(
    component: np.ndarray,
) -> tuple[int, tuple[int, ...]]:
    """Canonicalize one component under permutation and transpose equivalence."""

    return _canonical_small_component_values(
        component,
        include_permutations=True,
        include_transpose=True,
    )


def _small_component_key(
    component: np.ndarray,
    *,
    mode: str = "permutation_transpose",
) -> bytes:
    """Return a stable key under one exact equivalence mode."""

    mode_flags = {
        "permutation_transpose": (True, True),
        "permutation_only": (True, False),
        "labeled_transpose": (False, True),
        "labeled_only": (False, False),
    }
    if mode not in mode_flags:
        raise ValueError("Unknown small-component equivalence mode.")
    include_permutations, include_transpose = mode_flags[mode]
    size, flattened = _canonical_small_component_values(
        component,
        include_permutations=include_permutations,
        include_transpose=include_transpose,
    )
    padded = np.zeros(36, dtype=np.int8)
    padded[: size * size] = np.asarray(flattened, dtype=np.int8)
    return bytes([size]) + padded.view(np.uint8).tobytes()


def _small_component_from_key(key: bytes) -> np.ndarray:
    """Decode one stable small-component key."""

    if len(key) != 37:
        raise ValueError("Unexpected small-component key width.")
    size = key[0]
    if not 1 <= size <= 5:
        raise ValueError("Unexpected small-component matrix size.")
    values = np.frombuffer(key[1:], dtype=np.uint8).view(np.int8)
    return np.asarray(values[: size * size].reshape((size, size)), dtype=np.int8)


def build_formal_partition_tasks(
    *,
    family: str,
    source_count: int,
    partition_size: int,
) -> tuple[FormalStrictPartitionTask, ...]:
    """Build stable contiguous formal solver partitions."""

    if family not in {"fast", "general"}:
        raise ValueError("family must be 'fast' or 'general'.")
    if type(source_count) is not int or source_count <= 0:
        raise ValueError("source_count must be positive.")
    if type(partition_size) is not int or partition_size <= 0:
        raise ValueError("partition_size must be positive.")
    partition_count = (source_count + partition_size - 1) // partition_size
    tasks = []
    prefix = "FAST" if family == "fast" else "GENERAL"
    for zero_based_index, start in enumerate(range(0, source_count, partition_size)):
        stop = min(source_count, start + partition_size)
        partition_index = zero_based_index + 1
        tasks.append(
            FormalStrictPartitionTask(
                partition_id=f"N7_FORMAL_{prefix}_P{partition_index:06d}",
                family=family,
                rank_start=start,
                rank_end=stop,
                partition_index=partition_index,
                partition_count=partition_count,
            )
        )
    return tuple(tasks)


def _result_record(
    result: StrictSettlingTimeResult,
    *,
    solver_kind: int,
    component_count: int = 1,
) -> np.void:
    """Convert one certified solver result to the formal fixed-width dtype."""

    record = np.zeros((), dtype=FORMAL_RESULT_DTYPE)
    record["settling_time_upper_bound"] = result.settling_time_upper_bound
    record["last_uncertified_interval_start"] = result.last_uncertified_interval_start
    record["crossing_estimate"] = result.crossing_estimate
    record["latest_observed_above_time"] = result.latest_observed_above_time
    record["tail_certification_time"] = result.tail_certification_time
    record["norm_at_certified_upper"] = result.norm_at_certified_upper
    record["tail_bound_at_certification"] = result.tail_bound_at_certification
    record["crossing_residual"] = result.crossing_residual
    record["function_evaluation_count"] = result.function_evaluation_count
    record["interval_subdivision_count"] = result.interval_subdivision_count
    record["certified_interval_count"] = result.certified_interval_count
    record["solver_kind"] = solver_kind
    record["component_count"] = component_count
    return record


def _strict_general_with_escalating_subdivision_budget(
    matrix: np.ndarray,
) -> StrictSettlingTimeResult:
    """Run the frozen strict solver with deterministic resource escalation.

    ``maximum_subdivisions`` is an algorithmic safety budget, not a numerical
    tolerance. Increasing it does not relax the frozen certification rule; it
    only permits rare difficult matrices to finish the same proof search.
    """

    for attempt_index, subdivision_budget in enumerate(
        GENERAL_SUBDIVISION_BUDGETS
    ):
        try:
            return strict_worst_case_settling_time(
                matrix,
                THRESHOLD,
                time_tolerance=FORMAL_SETTLING_TIME_TOLERANCE,
                maximum_subdivisions=subdivision_budget,
            )
        except RuntimeError as error:
            is_budget_exhaustion = str(error) == _MAXIMUM_SUBDIVISIONS_ERROR
            is_last_attempt = (
                attempt_index == len(GENERAL_SUBDIVISION_BUDGETS) - 1
            )
            if not is_budget_exhaustion or is_last_attempt:
                raise

    raise RuntimeError("Unreachable subdivision-budget escalation state.")


def evaluate_formal_matrix(
    grounded_laplacian: np.ndarray,
    *,
    use_exact_pd: bool,
) -> np.void:
    """Evaluate one matrix with the frozen formal solver policy."""

    matrix = np.asarray(grounded_laplacian, dtype=np.float64)
    if use_exact_pd:
        result = strict_worst_case_settling_time_exact_pd(
            matrix,
            THRESHOLD,
            time_tolerance=FORMAL_SETTLING_TIME_TOLERANCE,
        )
        return _result_record(result, solver_kind=SOLVER_EXACT_PD)
    result = _strict_general_with_escalating_subdivision_budget(matrix)
    return _result_record(result, solver_kind=SOLVER_GENERAL)


def aggregate_direct_sum_results(
    component_results: Sequence[np.void],
    component_matrices: Sequence[np.ndarray],
) -> np.void:
    """Construct the certified result for one exact block direct sum."""

    if len(component_results) < 2:
        raise ValueError("A direct sum must contain at least two components.")
    if len(component_results) != len(component_matrices):
        raise ValueError("component_results and component_matrices must align.")
    uppers = np.asarray(
        [float(record["settling_time_upper_bound"]) for record in component_results],
        dtype=np.float64,
    )
    lowers = np.asarray(
        [float(record["last_uncertified_interval_start"]) for record in component_results],
        dtype=np.float64,
    )
    upper = float(np.max(uppers))
    lower = float(np.max(lowers))
    crossing = float(
        max(float(record["crossing_estimate"]) for record in component_results)
    )
    latest_above = float(
        max(float(record["latest_observed_above_time"]) for record in component_results)
    )
    tail_time = float(
        max(float(record["tail_certification_time"]) for record in component_results)
    )
    norm_at_upper = max(
        state_transition_worst_case_norm(
            np.asarray(matrix, dtype=np.float64),
            upper,
        )
        for matrix in component_matrices
    )
    norm_at_crossing = max(
        state_transition_worst_case_norm(
            np.asarray(matrix, dtype=np.float64),
            crossing,
        )
        for matrix in component_matrices
    )
    tail_value = max(
        build_lyapunov_tail_bound(np.asarray(matrix, dtype=np.float64)).evaluate(tail_time)
        for matrix in component_matrices
    )
    if upper - lower > FORMAL_SETTLING_TIME_TOLERANCE + 1e-12:
        raise RuntimeError("Direct-sum uncertainty interval exceeds the frozen tolerance.")
    numerical_margin = 4096.0 * np.finfo(np.float64).eps
    if norm_at_upper > THRESHOLD + numerical_margin:
        raise RuntimeError("Direct-sum certified upper endpoint exceeds the threshold.")
    record = np.zeros((), dtype=FORMAL_RESULT_DTYPE)
    record["settling_time_upper_bound"] = upper
    record["last_uncertified_interval_start"] = lower
    record["crossing_estimate"] = crossing
    record["latest_observed_above_time"] = latest_above
    record["tail_certification_time"] = tail_time
    record["norm_at_certified_upper"] = norm_at_upper
    record["tail_bound_at_certification"] = tail_value
    record["crossing_residual"] = abs(norm_at_crossing - THRESHOLD)
    record["function_evaluation_count"] = min(
        _UINT32_SENTINEL,
        sum(int(value["function_evaluation_count"]) for value in component_results),
    )
    record["interval_subdivision_count"] = min(
        _UINT32_SENTINEL,
        sum(int(value["interval_subdivision_count"]) for value in component_results),
    )
    record["certified_interval_count"] = min(
        _UINT32_SENTINEL,
        sum(int(value["certified_interval_count"]) for value in component_results),
    )
    record["solver_kind"] = SOLVER_DIRECT_SUM
    record["component_count"] = len(component_results)
    return record


def _plan_paths(workspace: Path) -> dict[str, Path]:
    """Return deterministic formal execution-plan paths."""

    planning = workspace / "planning"
    return {
        "pd_indices": planning / "positive_definite_representative_indices.npy",
        "fallback_indices": planning / "fallback_representative_indices.npy",
        "connected_indices": planning / "connected_fallback_representative_indices.npy",
        "component_counts": planning / "fallback_component_counts.npy",
        "component_offsets": planning / "fallback_component_offsets.npy",
        "component_references": planning / "fallback_component_references.npy",
        "small_catalog": planning / "small_component_catalog.npy",
        "fast_tasks": planning / "fast_tasks.npy",
        "general_tasks": planning / "general_tasks.npy",
        "audit": planning / "execution_plan.json",
    }


def _validate_source_audits(project_root: Path) -> dict[str, object]:
    """Load and validate all sealed source arrays used by the formal stage."""

    logs = project_root / "results" / "logs"
    canonical_audit = _load_json(logs / "seven_node_dynamics_canonicalization.json")
    strict_audit = _load_json(logs / "seven_node_strict_solver_analysis.json")
    pd_audit = _load_json(logs / "seven_node_exact_pd_contraction_analysis.json")
    cheap_audit = _load_json(logs / "seven_node_cheap_dynamics_interval_screening.json")
    direct_sum_audit = _load_json(logs / "seven_node_direct_sum_fallback_analysis.json")

    required_true = {
        "strict source coverage": strict_audit.get("source_coverage_passed"),
        "strict transpose involution": strict_audit.get("transpose_involution_passed"),
        "PD source coverage": pd_audit.get("source_coverage_passed"),
        "PD benchmark equivalence": pd_audit.get("benchmark_equivalence_passed"),
        "cheap metrics complete": cheap_audit.get("cheap_metrics_complete"),
        "cheap source coverage": cheap_audit.get("source_coverage_passed"),
        "direct-sum identity": direct_sum_audit.get("direct_sum_identity_passed"),
        "direct-sum frozen equivalence": direct_sum_audit.get("frozen_policy_equivalence_passed"),
        "direct-sum source coverage": direct_sum_audit.get("source_coverage_passed"),
    }
    failed = [name for name, value in required_true.items() if value is not True]
    if failed:
        raise RuntimeError("Sealed source audits failed: " + ", ".join(failed))

    source_path = _resolve_recorded_path(
        project_root,
        canonical_audit.get("canonical_signature_path")
        or canonical_audit.get("canonical_signatures"),
        project_root
        / "data"
        / "intermediate"
        / "seven_node_dynamics_canonical_v1"
        / "global"
        / "permutation_canonical_signatures.npy",
    )
    representative_flags_path = _resolve_recorded_path(
        project_root,
        strict_audit.get("representative_flags_path"),
        project_root
        / "data"
        / "intermediate"
        / "seven_node_strict_solver_analysis_v1"
        / "global"
        / "strict_t_representative_flags.npy",
    )
    transpose_mates_path = _resolve_recorded_path(
        project_root,
        strict_audit.get("transpose_mates_path"),
        project_root
        / "data"
        / "intermediate"
        / "seven_node_strict_solver_analysis_v1"
        / "global"
        / "transpose_canonical_mates.npy",
    )
    pd_flags_path = _resolve_recorded_path(
        project_root,
        pd_audit.get("positive_definite_flags_path"),
        project_root
        / "data"
        / "intermediate"
        / "seven_node_exact_pd_contraction_analysis_v1"
        / "global"
        / "positive_definite_contraction_flags.npy",
    )
    cheap_metrics_path = _resolve_recorded_path(
        project_root,
        cheap_audit.get("cheap_metrics_path"),
        project_root
        / "data"
        / "intermediate"
        / "seven_node_cheap_dynamics_interval_v1"
        / "global"
        / "cheap_dynamics_metrics.npy",
    )

    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    representative_flags = np.load(
        representative_flags_path,
        mmap_mode="r",
        allow_pickle=False,
    )
    transpose_mates = np.load(transpose_mates_path, mmap_mode="r", allow_pickle=False)
    pd_flags = np.load(pd_flags_path, mmap_mode="r", allow_pickle=False)
    cheap_metrics = np.load(cheap_metrics_path, mmap_mode="r", allow_pickle=False)
    if source.dtype != np.dtype("<u8") or source.shape != (EXPECTED_SIGNATURE_COUNT,):
        raise RuntimeError("Canonical signature source shape or dtype changed.")
    for name, array in {
        "representative flags": representative_flags,
        "PD flags": pd_flags,
    }.items():
        if array.dtype != np.dtype("u1") or array.shape != (EXPECTED_SIGNATURE_COUNT,):
            raise RuntimeError(f"{name} shape or dtype changed.")
    if transpose_mates.dtype != np.dtype("<u8") or transpose_mates.shape != (
        EXPECTED_SIGNATURE_COUNT,
    ):
        raise RuntimeError("Transpose mate array shape or dtype changed.")
    if cheap_metrics.shape != (EXPECTED_SIGNATURE_COUNT,):
        raise RuntimeError("Cheap metric array shape changed.")
    required_cheap_fields = {
        "settling_lower_bound_eps_0_02",
        "settling_upper_bound_eps_0_02",
    }
    if cheap_metrics.dtype.names is None or not required_cheap_fields.issubset(
        cheap_metrics.dtype.names
    ):
        raise RuntimeError("Cheap metric dtype lacks certified settling bounds.")
    return {
        "source_path": source_path,
        "representative_flags_path": representative_flags_path,
        "transpose_mates_path": transpose_mates_path,
        "pd_flags_path": pd_flags_path,
        "cheap_metrics_path": cheap_metrics_path,
        "source_sha256": _file_sha256(source_path),
        "representative_flags_sha256": _file_sha256(representative_flags_path),
        "transpose_mates_sha256": _file_sha256(transpose_mates_path),
        "pd_flags_sha256": _file_sha256(pd_flags_path),
        "cheap_metrics_sha256": _file_sha256(cheap_metrics_path),
        "direct_sum_audit_path": logs / "seven_node_direct_sum_fallback_analysis.json",
        "direct_sum_audit_sha256": _file_sha256(
            logs / "seven_node_direct_sum_fallback_analysis.json"
        ),
        "direct_sum_audit": direct_sum_audit,
    }


def _plan_summary_from_audit(payload: dict[str, object]) -> FormalExecutionPlanSummary:
    """Build one typed plan summary from a verified audit payload."""

    return FormalExecutionPlanSummary(
        **{
            field: payload[field]
            for field in FormalExecutionPlanSummary.__dataclass_fields__
        }
    )


def _load_valid_plan(
    workspace: Path,
    *,
    source_manifest: dict[str, object],
) -> FormalExecutionPlanSummary | None:
    """Return a verified completed execution plan, when available."""

    paths = _plan_paths(workspace)
    audit_path = paths["audit"]
    if not audit_path.is_file():
        return None
    try:
        payload = _load_json(audit_path)
        if payload.get("stage_version") != SEVEN_NODE_FORMAL_STRICT_DYNAMICS_VERSION:
            return None
        for key in (
            "source_sha256",
            "representative_flags_sha256",
            "transpose_mates_sha256",
            "pd_flags_sha256",
            "direct_sum_audit_sha256",
        ):
            if payload.get(key) != source_manifest[key]:
                return None
        for logical_name, path in paths.items():
            if logical_name == "audit":
                continue
            if not path.is_file():
                return None
            digest_key = f"{logical_name}_sha256"
            if payload.get(digest_key) != _file_sha256(path):
                return None
        summary = _plan_summary_from_audit(payload)
        if not summary.source_coverage_passed:
            return None
        if not summary.direct_sum_counts_match_sealed_analysis:
            return None
        return summary
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, json.JSONDecodeError):
        return None


def build_or_resume_formal_execution_plan(
    *,
    project_root: str | Path,
    workspace: str | Path,
    source_manifest: dict[str, object] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> FormalExecutionPlanSummary:
    """Build the exact fast/general/direct-sum task plan, or resume it."""

    root = Path(project_root).resolve()
    stage_workspace = Path(workspace).resolve()
    manifest = source_manifest or _validate_source_audits(root)
    resumed = _load_valid_plan(stage_workspace, source_manifest=manifest)
    if resumed is not None:
        return resumed

    paths = _plan_paths(stage_workspace)
    source = np.load(manifest["source_path"], mmap_mode="r", allow_pickle=False)
    representative_flags = np.load(
        manifest["representative_flags_path"],
        mmap_mode="r",
        allow_pickle=False,
    )
    pd_flags = np.load(manifest["pd_flags_path"], mmap_mode="r", allow_pickle=False)
    representative_mask = np.asarray(representative_flags, dtype=bool)
    pd_mask = np.asarray(pd_flags, dtype=bool)
    pd_indices = np.flatnonzero(representative_mask & pd_mask).astype(np.uint32)
    fallback_indices = np.flatnonzero(representative_mask & ~pd_mask).astype(np.uint32)
    transpose_representative_count = int(np.count_nonzero(representative_mask))
    transpose_reuse_count = EXPECTED_SIGNATURE_COUNT - transpose_representative_count

    if transpose_representative_count != EXPECTED_TRANSPOSE_REPRESENTATIVE_COUNT:
        raise RuntimeError("Transpose representative count changed.")
    if transpose_reuse_count != EXPECTED_TRANSPOSE_REUSE_COUNT:
        raise RuntimeError("Transpose reuse count changed.")
    if pd_indices.size != EXPECTED_POSITIVE_DEFINITE_REPRESENTATIVE_COUNT:
        raise RuntimeError("Positive-definite representative count changed.")
    if fallback_indices.size != EXPECTED_FALLBACK_REPRESENTATIVE_COUNT:
        raise RuntimeError("Fallback representative count changed.")

    _atomic_save_npy(paths["pd_indices"], pd_indices)
    _atomic_save_npy(paths["fallback_indices"], fallback_indices)
    fallback_count = int(fallback_indices.size)
    component_counts = np.empty(fallback_count, dtype=np.uint8)
    connected_indices = np.empty(fallback_count, dtype=np.uint32)
    connected_count = 0
    decomposable_count = 0
    small_occurrence_count = 0
    small_component_occurrences: list[np.ndarray] = []

    for position, source_index in enumerate(fallback_indices):
        matrix = np.asarray(
            decode_raw_dynamics_code(int(source[int(source_index)])),
            dtype=np.int8,
        )
        components = direct_sum_components(matrix)
        component_counts[position] = len(components)
        if len(components) == 1:
            connected_indices[connected_count] = source_index
            connected_count += 1
        else:
            decomposable_count += 1
            small_occurrence_count += len(components)
            for component in components:
                small_component_occurrences.append(
                    np.asarray(component, dtype=np.int8).copy()
                )
        if progress_callback is not None and (
            (position + 1) % 50_000 == 0 or position + 1 == fallback_count
        ):
            progress_callback(position + 1, fallback_count)

    connected_indices = connected_indices[:connected_count]
    direct_sum_audit = manifest["direct_sum_audit"]
    sealed_unique_count = int(direct_sum_audit.get("unique_smaller_component_count", -1))
    sealed_pd_small_count = int(
        direct_sum_audit.get("positive_definite_smaller_representative_count", -1)
    )
    sealed_general_count = int(
        direct_sum_audit.get("strict_nonpositive_component_task_count", -1)
    )
    selected_mode: str | None = None
    sorted_small_keys: list[bytes] = []
    small_catalog = np.empty(0, dtype=SMALL_COMPONENT_DTYPE)
    for candidate_mode in (
        "permutation_transpose",
        "permutation_only",
        "labeled_transpose",
        "labeled_only",
    ):
        candidate_keys = sorted(
            {
                _small_component_key(component, mode=candidate_mode)
                for component in small_component_occurrences
            }
        )
        candidate_catalog = np.zeros(
            len(candidate_keys),
            dtype=SMALL_COMPONENT_DTYPE,
        )
        for small_index, key in enumerate(candidate_keys):
            matrix = _small_component_from_key(key)
            size = matrix.shape[0]
            candidate_catalog["matrix_size"][small_index] = size
            candidate_catalog["matrix_flat"][
                small_index, : size * size
            ] = matrix.ravel(order="C")
            certificate = exact_symmetric_part_positive_definite_certificate(
                np.asarray(matrix, dtype=np.float64)
            )
            candidate_catalog["positive_definite"][small_index] = int(
                certificate.certified
            )
        candidate_pd_count = int(
            np.count_nonzero(candidate_catalog["positive_definite"])
        )
        candidate_general_count = connected_count + len(candidate_keys) - candidate_pd_count
        if (
            len(candidate_keys) == sealed_unique_count
            and candidate_pd_count == sealed_pd_small_count
            and candidate_general_count == sealed_general_count
        ):
            selected_mode = candidate_mode
            sorted_small_keys = candidate_keys
            small_catalog = candidate_catalog
            break
    if selected_mode is None:
        raise RuntimeError(
            "No exact small-component equivalence mode reproduces the sealed Step 36 counts."
        )
    key_to_index = {key: index for index, key in enumerate(sorted_small_keys)}

    offsets = np.zeros(fallback_count + 1, dtype=np.uint64)
    np.cumsum(component_counts, dtype=np.uint64, out=offsets[1:])
    references = np.empty(int(offsets[-1]), dtype=COMPONENT_REFERENCE_DTYPE)
    write_position = 0
    for source_index in fallback_indices:
        matrix = np.asarray(
            decode_raw_dynamics_code(int(source[int(source_index)])),
            dtype=np.int8,
        )
        components = direct_sum_components(matrix)
        if len(components) == 1:
            references[write_position]["reference_kind"] = REFERENCE_FULL_SIGNATURE
            references[write_position]["source_index"] = source_index
            write_position += 1
        else:
            for component in components:
                references[write_position]["reference_kind"] = REFERENCE_SMALL_COMPONENT
                references[write_position]["source_index"] = key_to_index[
                    _small_component_key(component, mode=selected_mode)
                ]
                write_position += 1
    if write_position != references.size:
        raise RuntimeError("Direct-sum component-reference coverage is incomplete.")

    small_pd_indices = np.flatnonzero(
        np.asarray(small_catalog["positive_definite"], dtype=bool)
    ).astype(np.uint32)
    small_general_indices = np.flatnonzero(
        ~np.asarray(small_catalog["positive_definite"], dtype=bool)
    ).astype(np.uint32)
    fast_tasks = np.empty(pd_indices.size + small_pd_indices.size, dtype=FORMAL_TASK_DTYPE)
    fast_tasks["task_kind"][: pd_indices.size] = TASK_FULL_FAST
    fast_tasks["source_index"][: pd_indices.size] = pd_indices
    fast_tasks["task_kind"][pd_indices.size :] = TASK_SMALL_FAST
    fast_tasks["source_index"][pd_indices.size :] = small_pd_indices
    general_tasks = np.empty(
        connected_indices.size + small_general_indices.size,
        dtype=FORMAL_TASK_DTYPE,
    )
    general_tasks["task_kind"][: connected_indices.size] = TASK_FULL_GENERAL
    general_tasks["source_index"][: connected_indices.size] = connected_indices
    general_tasks["task_kind"][connected_indices.size :] = TASK_SMALL_GENERAL
    general_tasks["source_index"][connected_indices.size :] = small_general_indices

    _atomic_save_npy(paths["connected_indices"], connected_indices)
    _atomic_save_npy(paths["component_counts"], component_counts)
    _atomic_save_npy(paths["component_offsets"], offsets)
    _atomic_save_npy(paths["component_references"], references)
    _atomic_save_npy(paths["small_catalog"], small_catalog)
    _atomic_save_npy(paths["fast_tasks"], fast_tasks)
    _atomic_save_npy(paths["general_tasks"], general_tasks)

    exact_counts = {
        "fallback_representative_count": fallback_count,
        "connected_fallback_count": connected_count,
        "decomposable_fallback_count": decomposable_count,
        "small_component_occurrence_count": small_occurrence_count,
        "unique_small_component_count": int(small_catalog.size),
        "positive_definite_small_component_count": int(small_pd_indices.size),
        "general_task_count": int(general_tasks.size),
    }
    expected_counts = {
        "fallback_representative_count": EXPECTED_FALLBACK_REPRESENTATIVE_COUNT,
        "connected_fallback_count": EXPECTED_CONNECTED_FALLBACK_COUNT,
        "decomposable_fallback_count": EXPECTED_DECOMPOSABLE_FALLBACK_COUNT,
        "small_component_occurrence_count": EXPECTED_SMALL_COMPONENT_OCCURRENCE_COUNT,
        "unique_small_component_count": EXPECTED_UNIQUE_SMALL_COMPONENT_COUNT,
        "positive_definite_small_component_count": (
            EXPECTED_POSITIVE_DEFINITE_SMALL_COMPONENT_COUNT
        ),
        "general_task_count": EXPECTED_GENERAL_TASK_COUNT,
    }
    sealed_field_map = {
        "fallback_representative_count": "fallback_representative_count",
        "connected_fallback_count": "connected_fallback_count",
        "decomposable_fallback_count": "decomposable_fallback_count",
        "small_component_occurrence_count": "smaller_component_occurrence_count",
        "unique_small_component_count": "unique_smaller_component_count",
        "positive_definite_small_component_count": (
            "positive_definite_smaller_representative_count"
        ),
        "general_task_count": "strict_nonpositive_component_task_count",
    }
    counts_match_constants = exact_counts == expected_counts
    counts_match_sealed = all(
        int(direct_sum_audit.get(sealed_field_map[name], -1)) == value
        for name, value in exact_counts.items()
    )
    if not counts_match_constants or not counts_match_sealed:
        raise RuntimeError(
            "Reconstructed direct-sum plan does not match the sealed Step 36 audit."
        )
    source_coverage_passed = bool(
        pd_indices.size + fallback_indices.size == transpose_representative_count
        and connected_count + decomposable_count == fallback_count
        and references.size == connected_count + small_occurrence_count
        and general_tasks.size == EXPECTED_GENERAL_TASK_COUNT
    )
    if not source_coverage_passed:
        raise RuntimeError("Formal execution-plan source coverage failed.")

    summary = FormalExecutionPlanSummary(
        stage_version=SEVEN_NODE_FORMAL_STRICT_DYNAMICS_VERSION,
        canonical_signature_count=EXPECTED_SIGNATURE_COUNT,
        transpose_representative_count=transpose_representative_count,
        transpose_reuse_count=transpose_reuse_count,
        positive_definite_representative_count=int(pd_indices.size),
        fallback_representative_count=fallback_count,
        connected_fallback_count=connected_count,
        decomposable_fallback_count=decomposable_count,
        small_component_occurrence_count=small_occurrence_count,
        unique_small_component_count=int(small_catalog.size),
        positive_definite_small_component_count=int(small_pd_indices.size),
        small_component_equivalence_mode=selected_mode,
        fast_task_count=int(fast_tasks.size),
        general_task_count=int(general_tasks.size),
        source_coverage_passed=source_coverage_passed,
        direct_sum_counts_match_sealed_analysis=counts_match_sealed,
        workspace=str(stage_workspace),
        positive_definite_indices_path=str(paths["pd_indices"]),
        fallback_indices_path=str(paths["fallback_indices"]),
        connected_fallback_indices_path=str(paths["connected_indices"]),
        component_counts_path=str(paths["component_counts"]),
        component_offsets_path=str(paths["component_offsets"]),
        component_references_path=str(paths["component_references"]),
        small_component_catalog_path=str(paths["small_catalog"]),
        fast_tasks_path=str(paths["fast_tasks"]),
        general_tasks_path=str(paths["general_tasks"]),
        plan_audit_path=str(paths["audit"]),
    )
    payload = asdict(summary)
    for key in (
        "source_sha256",
        "representative_flags_sha256",
        "transpose_mates_sha256",
        "pd_flags_sha256",
        "direct_sum_audit_sha256",
    ):
        payload[key] = manifest[key]
    for logical_name, path in paths.items():
        if logical_name != "audit":
            payload[f"{logical_name}_sha256"] = _file_sha256(path)
    _atomic_write_json(paths["audit"], payload)
    return summary


def _partition_paths(workspace: Path, task: FormalStrictPartitionTask) -> tuple[Path, Path]:
    """Return deterministic shard and audit paths."""

    output = workspace / "partitions" / task.family / f"{task.partition_id}.npy"
    return output, output.with_suffix(".json")


def _validate_partition_output(array: np.ndarray, task: FormalStrictPartitionTask) -> None:
    """Validate one formal result shard."""

    if array.shape != (task.task_count,) or array.dtype != FORMAL_RESULT_DTYPE:
        raise RuntimeError("Formal partition shape or dtype changed.")
    float_fields = [
        name
        for name in FORMAL_RESULT_DTYPE.names or ()
        if array.dtype[name].kind == "f"
    ]
    for name in float_fields:
        if not np.isfinite(array[name]).all():
            raise RuntimeError(f"Formal partition contains nonfinite {name} values.")
    widths = (
        np.asarray(array["settling_time_upper_bound"], dtype=np.float64)
        - np.asarray(array["last_uncertified_interval_start"], dtype=np.float64)
    )
    if bool(np.any(widths < -1e-12)):
        raise RuntimeError("Formal partition contains reversed uncertainty intervals.")
    if bool(np.any(widths > FORMAL_SETTLING_TIME_TOLERANCE + 1e-12)):
        raise RuntimeError("Formal partition exceeds the frozen uncertainty tolerance.")


def _compute_partition(
    task: FormalStrictPartitionTask,
    *,
    source_path: Path,
    source_sha256: str,
    task_array_path: Path,
    task_array_sha256: str,
    small_catalog_path: Path,
    small_catalog_sha256: str,
    workspace: Path,
) -> FormalStrictPartitionResult:
    """Compute and atomically persist one formal solver partition."""

    start_time = perf_counter()
    output_path, audit_path = _partition_paths(workspace, task)
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    task_array = np.load(task_array_path, mmap_mode="r", allow_pickle=False)
    small_catalog = np.load(small_catalog_path, mmap_mode="r", allow_pickle=False)
    selected_tasks = np.asarray(
        task_array[task.rank_start : task.rank_end],
        dtype=FORMAL_TASK_DTYPE,
    )
    output = np.empty(task.task_count, dtype=FORMAL_RESULT_DTYPE)

    for offset, task_record in enumerate(selected_tasks):
        kind = int(task_record["task_kind"])
        source_index = int(task_record["source_index"])
        if kind in {TASK_FULL_FAST, TASK_FULL_GENERAL}:
            matrix = np.asarray(
                decode_raw_dynamics_code(int(source[source_index])),
                dtype=np.float64,
            )
        elif kind in {TASK_SMALL_FAST, TASK_SMALL_GENERAL}:
            catalog_record = small_catalog[source_index]
            size = int(catalog_record["matrix_size"])
            matrix = np.asarray(
                catalog_record["matrix_flat"][: size * size].reshape((size, size)),
                dtype=np.float64,
            )
        else:
            raise RuntimeError("Unknown formal task kind.")
        try:
            output[offset] = evaluate_formal_matrix(
                matrix,
                use_exact_pd=kind in {TASK_FULL_FAST, TASK_SMALL_FAST},
            )
        except Exception as error:
            global_task_rank = task.rank_start + offset
            failure_path = (
                workspace
                / "failures"
                / f"{task.partition_id}_R{global_task_rank:09d}.json"
            )
            _atomic_write_json(
                failure_path,
                {
                    "partition_id": task.partition_id,
                    "family": task.family,
                    "global_task_rank": global_task_rank,
                    "partition_offset": offset,
                    "task_kind": kind,
                    "source_index": source_index,
                    "matrix": matrix.tolist(),
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "subdivision_budgets": list(
                        GENERAL_SUBDIVISION_BUDGETS
                    ),
                },
            )
            raise RuntimeError(
                "Formal strict task failed after deterministic retries: "
                f"partition_id={task.partition_id}, "
                f"global_task_rank={global_task_rank}, "
                f"task_kind={kind}, source_index={source_index}, "
                f"diagnostic={failure_path}."
            ) from error

    _validate_partition_output(output, task)
    _atomic_save_npy(output_path, output)
    output_digest = _file_sha256(output_path)
    widths = output["settling_time_upper_bound"] - output[
        "last_uncertified_interval_start"
    ]
    result = FormalStrictPartitionResult(
        partition_id=task.partition_id,
        family=task.family,
        rank_start=task.rank_start,
        rank_end=task.rank_end,
        task_count=task.task_count,
        output_path=str(output_path),
        output_sha256=output_digest,
        maximum_uncertainty_width=float(np.max(widths, initial=0.0)),
        status="computed",
        elapsed_seconds=perf_counter() - start_time,
    )
    payload = asdict(result)
    payload.update(
        {
            "stage_version": SEVEN_NODE_FORMAL_STRICT_DYNAMICS_VERSION,
            "numerical_policy_version": NUMERICAL_POLICY_VERSION,
            "threshold": THRESHOLD,
            "general_subdivision_budgets": list(
                GENERAL_SUBDIVISION_BUDGETS
            ),
            "source_sha256": source_sha256,
            "task_array_sha256": task_array_sha256,
            "small_catalog_sha256": small_catalog_sha256,
        }
    )
    _atomic_write_json(audit_path, payload)
    return result


def _load_resumed_partition(
    task: FormalStrictPartitionTask,
    *,
    source_sha256: str,
    task_array_sha256: str,
    small_catalog_sha256: str,
    workspace: Path,
) -> FormalStrictPartitionResult | None:
    """Load one verified completed formal partition, if available."""

    output_path, audit_path = _partition_paths(workspace, task)
    if not output_path.is_file() or not audit_path.is_file():
        return None
    try:
        payload = _load_json(audit_path)
        required = {
            "stage_version": SEVEN_NODE_FORMAL_STRICT_DYNAMICS_VERSION,
            "numerical_policy_version": NUMERICAL_POLICY_VERSION,
            "threshold": THRESHOLD,
            "partition_id": task.partition_id,
            "family": task.family,
            "rank_start": task.rank_start,
            "rank_end": task.rank_end,
            "task_count": task.task_count,
            "source_sha256": source_sha256,
            "task_array_sha256": task_array_sha256,
            "small_catalog_sha256": small_catalog_sha256,
        }
        if any(payload.get(key) != value for key, value in required.items()):
            return None
        if payload.get("output_sha256") != _file_sha256(output_path):
            return None
        output = np.load(output_path, mmap_mode="r", allow_pickle=False)
        _validate_partition_output(output, task)
        return FormalStrictPartitionResult(
            partition_id=task.partition_id,
            family=task.family,
            rank_start=task.rank_start,
            rank_end=task.rank_end,
            task_count=task.task_count,
            output_path=str(output_path),
            output_sha256=str(payload["output_sha256"]),
            maximum_uncertainty_width=float(payload["maximum_uncertainty_width"]),
            status="resumed",
            elapsed_seconds=0.0,
        )
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, json.JSONDecodeError):
        return None


def _partition_worker_entry(arguments: tuple[object, ...]) -> FormalStrictPartitionResult:
    """ProcessPool-compatible partition entry point."""

    (
        task,
        source_path,
        source_sha256,
        task_array_path,
        task_array_sha256,
        small_catalog_path,
        small_catalog_sha256,
        workspace,
    ) = arguments
    return _compute_partition(
        task,
        source_path=Path(str(source_path)),
        source_sha256=str(source_sha256),
        task_array_path=Path(str(task_array_path)),
        task_array_sha256=str(task_array_sha256),
        small_catalog_path=Path(str(small_catalog_path)),
        small_catalog_sha256=str(small_catalog_sha256),
        workspace=Path(str(workspace)),
    )


def _run_partition_family(
    *,
    family: str,
    tasks: Sequence[FormalStrictPartitionTask],
    source_path: Path,
    source_sha256: str,
    task_array_path: Path,
    task_array_sha256: str,
    small_catalog_path: Path,
    small_catalog_sha256: str,
    workspace: Path,
    worker_count: int,
    progress_callback: Callable[[FormalStrictProgress], None] | None,
) -> tuple[list[FormalStrictPartitionResult], int, int]:
    """Run or resume one complete formal solver family."""

    start_time = perf_counter()
    results: list[FormalStrictPartitionResult] = []
    pending: list[FormalStrictPartitionTask] = []
    computed_count = 0
    resumed_count = 0
    processed_count = 0
    total_task_count = sum(task.task_count for task in tasks)

    for task in tasks:
        resumed = _load_resumed_partition(
            task,
            source_sha256=source_sha256,
            task_array_sha256=task_array_sha256,
            small_catalog_sha256=small_catalog_sha256,
            workspace=workspace,
        )
        if resumed is None:
            pending.append(task)
        else:
            results.append(resumed)
            resumed_count += 1
            processed_count += resumed.task_count
            if progress_callback is not None:
                progress_callback(
                    FormalStrictProgress(
                        family=family,
                        completed_partition_count=len(results),
                        total_partition_count=len(tasks),
                        computed_partition_count=computed_count,
                        resumed_partition_count=resumed_count,
                        processed_task_count=processed_count,
                        total_task_count=total_task_count,
                        elapsed_seconds=perf_counter() - start_time,
                    )
                )

    common = {
        "source_path": source_path,
        "source_sha256": source_sha256,
        "task_array_path": task_array_path,
        "task_array_sha256": task_array_sha256,
        "small_catalog_path": small_catalog_path,
        "small_catalog_sha256": small_catalog_sha256,
        "workspace": workspace,
    }
    if worker_count == 1:
        for task in pending:
            result = _compute_partition(task, **common)
            results.append(result)
            computed_count += 1
            processed_count += result.task_count
            if progress_callback is not None:
                progress_callback(
                    FormalStrictProgress(
                        family=family,
                        completed_partition_count=len(results),
                        total_partition_count=len(tasks),
                        computed_partition_count=computed_count,
                        resumed_partition_count=resumed_count,
                        processed_task_count=processed_count,
                        total_task_count=total_task_count,
                        elapsed_seconds=perf_counter() - start_time,
                    )
                )
    elif pending:
        context = multiprocessing.get_context("spawn")
        arguments = [
            (
                task,
                source_path,
                source_sha256,
                task_array_path,
                task_array_sha256,
                small_catalog_path,
                small_catalog_sha256,
                workspace,
            )
            for task in pending
        ]
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as executor:
            futures = {
                executor.submit(_partition_worker_entry, argument): argument[0]
                for argument in arguments
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                computed_count += 1
                processed_count += result.task_count
                if progress_callback is not None:
                    progress_callback(
                        FormalStrictProgress(
                            family=family,
                            completed_partition_count=len(results),
                            total_partition_count=len(tasks),
                            computed_partition_count=computed_count,
                            resumed_partition_count=resumed_count,
                            processed_task_count=processed_count,
                            total_task_count=total_task_count,
                            elapsed_seconds=perf_counter() - start_time,
                        )
                    )
    results.sort(key=lambda value: value.rank_start)
    if sum(result.task_count for result in results) != total_task_count:
        raise RuntimeError(f"{family} formal partition coverage is incomplete.")
    return results, computed_count, resumed_count


def _materialize_task_results(
    *,
    family: str,
    results: Sequence[FormalStrictPartitionResult],
    task_count: int,
    workspace: Path,
) -> Path:
    """Materialize one family-wide result array from verified shards."""

    global_directory = workspace / "global"
    global_directory.mkdir(parents=True, exist_ok=True)
    destination = global_directory / f"{family}_task_results.npy"
    temporary = global_directory / f".{family}_task_results.building.npy"
    if temporary.exists():
        temporary.unlink()
    output = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=FORMAL_RESULT_DTYPE,
        shape=(task_count,),
    )
    covered = 0
    for result in results:
        shard = np.load(result.output_path, mmap_mode="r", allow_pickle=False)
        output[result.rank_start : result.rank_end] = shard
        covered += result.task_count
        del shard
    output.flush()
    del output
    if covered != task_count:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"{family} task-result materialization coverage failed.")
    _replace_with_retry(temporary, destination)
    return destination


def _small_matrix(catalog: np.ndarray, index: int) -> np.ndarray:
    """Return one small-component matrix from the fixed-width catalog."""

    record = catalog[index]
    size = int(record["matrix_size"])
    return np.asarray(
        record["matrix_flat"][: size * size].reshape((size, size)),
        dtype=np.float64,
    )


def _materialize_canonical_metrics(
    *,
    source_manifest: dict[str, object],
    plan: FormalExecutionPlanSummary,
    fast_results_path: Path,
    general_results_path: Path,
    workspace: Path,
) -> tuple[Path, dict[str, object]]:
    """Map task results to all canonical signatures and perform global audits."""

    source = np.load(source_manifest["source_path"], mmap_mode="r", allow_pickle=False)
    representative_flags = np.load(
        source_manifest["representative_flags_path"],
        mmap_mode="r",
        allow_pickle=False,
    )
    transpose_mates = np.load(
        source_manifest["transpose_mates_path"],
        mmap_mode="r",
        allow_pickle=False,
    )
    cheap_metrics = np.load(
        source_manifest["cheap_metrics_path"],
        mmap_mode="r",
        allow_pickle=False,
    )
    fast_tasks = np.load(plan.fast_tasks_path, mmap_mode="r", allow_pickle=False)
    general_tasks = np.load(plan.general_tasks_path, mmap_mode="r", allow_pickle=False)
    fast_results = np.load(fast_results_path, mmap_mode="r", allow_pickle=False)
    general_results = np.load(general_results_path, mmap_mode="r", allow_pickle=False)
    fallback_indices = np.load(plan.fallback_indices_path, mmap_mode="r", allow_pickle=False)
    component_offsets = np.load(plan.component_offsets_path, mmap_mode="r", allow_pickle=False)
    references = np.load(plan.component_references_path, mmap_mode="r", allow_pickle=False)
    small_catalog = np.load(plan.small_component_catalog_path, mmap_mode="r", allow_pickle=False)

    global_directory = workspace / "global"
    global_directory.mkdir(parents=True, exist_ok=True)
    destination = global_directory / "canonical_strict_metrics_eps_0_02.npy"
    temporary = global_directory / ".canonical_strict_metrics_eps_0_02.building.npy"
    component_results_path = global_directory / "small_component_results.npy"
    component_temporary = global_directory / ".small_component_results.building.npy"
    temporary.unlink(missing_ok=True)
    component_temporary.unlink(missing_ok=True)
    canonical = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=CANONICAL_STRICT_METRIC_DTYPE,
        shape=(EXPECTED_SIGNATURE_COUNT,),
    )
    canonical["solver_kind"] = 0
    canonical["representative_index"] = _UINT32_SENTINEL
    component_results = np.lib.format.open_memmap(
        component_temporary,
        mode="w+",
        dtype=FORMAL_RESULT_DTYPE,
        shape=(plan.unique_small_component_count,),
    )
    component_results["solver_kind"] = 0

    for tasks, results in ((fast_tasks, fast_results), (general_tasks, general_results)):
        for start in range(0, tasks.shape[0], 100_000):
            stop = min(tasks.shape[0], start + 100_000)
            task_block = np.asarray(tasks[start:stop], dtype=FORMAL_TASK_DTYPE)
            result_block = np.asarray(results[start:stop], dtype=FORMAL_RESULT_DTYPE)
            full_mask = np.isin(
                task_block["task_kind"],
                np.asarray([TASK_FULL_FAST, TASK_FULL_GENERAL], dtype=np.uint8),
            )
            if bool(np.any(full_mask)):
                indices = np.asarray(task_block["source_index"][full_mask], dtype=np.uint32)
                selected_results = result_block[full_mask]
                for field_name in FORMAL_RESULT_DTYPE.names or ():
                    canonical[field_name][indices] = selected_results[field_name]
                canonical["representative_index"][indices] = indices
            small_mask = ~full_mask
            if bool(np.any(small_mask)):
                small_indices = np.asarray(
                    task_block["source_index"][small_mask],
                    dtype=np.uint32,
                )
                component_results[small_indices] = result_block[small_mask]

    if bool(np.any(component_results["solver_kind"] == 0)):
        raise RuntimeError("Small-component result coverage is incomplete.")

    direct_sum_count = 0
    for fallback_position, source_index_raw in enumerate(fallback_indices):
        start = int(component_offsets[fallback_position])
        stop = int(component_offsets[fallback_position + 1])
        if stop - start == 1:
            continue
        source_index = int(source_index_raw)
        selected = references[start:stop]
        if bool(np.any(selected["reference_kind"] != REFERENCE_SMALL_COMPONENT)):
            raise RuntimeError("A decomposable fallback references a full signature.")
        small_indices = [int(value) for value in selected["source_index"]]
        records = [component_results[index].copy() for index in small_indices]
        matrices = [_small_matrix(small_catalog, index) for index in small_indices]
        aggregate = aggregate_direct_sum_results(records, matrices)
        for field_name in FORMAL_RESULT_DTYPE.names or ():
            canonical[field_name][source_index] = aggregate[field_name]
        canonical["representative_index"][source_index] = source_index
        direct_sum_count += 1

    representative_mask = np.asarray(representative_flags, dtype=bool)
    if bool(np.any(canonical["solver_kind"][representative_mask] == 0)):
        raise RuntimeError("Representative strict-metric coverage is incomplete.")

    nonrepresentatives = np.flatnonzero(~representative_mask)
    for start in range(0, nonrepresentatives.size, 100_000):
        indices = nonrepresentatives[start : start + 100_000]
        mate_codes = np.asarray(transpose_mates[indices], dtype=np.uint64)
        if bool(np.any(mate_codes == np.uint64(_UINT64_SENTINEL))):
            raise RuntimeError("A transpose nonrepresentative lacks a valid mate.")
        mate_indices = np.searchsorted(source, mate_codes)
        if bool(np.any(mate_indices >= source.size)):
            raise RuntimeError("A transpose mate falls outside the canonical source.")
        if not bool(np.all(source[mate_indices] == mate_codes)):
            raise RuntimeError("A transpose mate is absent from the canonical source.")
        if bool(np.any(~representative_mask[mate_indices])):
            raise RuntimeError("A transpose nonrepresentative maps to another nonrepresentative.")
        canonical[indices] = canonical[mate_indices]
        canonical["solver_kind"][indices] = SOLVER_TRANSPOSE_REUSE
        canonical["representative_index"][indices] = mate_indices.astype(np.uint32)

    canonical.flush()
    _close_memmap(component_results)
    del component_results
    _replace_with_retry(component_temporary, component_results_path)

    solver_kinds = np.array(
        canonical["solver_kind"],
        dtype=np.uint8,
        copy=True,
    )
    if bool(np.any(solver_kinds == 0)):
        raise RuntimeError("Canonical strict-metric source coverage is incomplete.")
    widths = (
        np.asarray(canonical["settling_time_upper_bound"], dtype=np.float64)
        - np.asarray(canonical["last_uncertified_interval_start"], dtype=np.float64)
    )
    width_passed = bool(
        np.all(widths >= -1e-12)
        and np.all(widths <= FORMAL_SETTLING_TIME_TOLERANCE + 1e-12)
    )
    lower_bounds = np.asarray(
        cheap_metrics["settling_lower_bound_eps_0_02"],
        dtype=np.float64,
    )
    upper_bounds = np.asarray(
        cheap_metrics["settling_upper_bound_eps_0_02"],
        dtype=np.float64,
    )
    formal_upper = np.array(
        canonical["settling_time_upper_bound"],
        dtype=np.float64,
        copy=True,
    )
    lower_violation = float(np.max(lower_bounds - formal_upper, initial=0.0))
    upper_violation = float(np.max(formal_upper - upper_bounds, initial=0.0))
    cheap_bound_passed = bool(
        lower_violation <= 1e-10
        and upper_violation <= FORMAL_SETTLING_TIME_TOLERANCE + 1e-10
    )
    kind_counts = {
        kind: int(np.count_nonzero(solver_kinds == kind))
        for kind in (
            SOLVER_EXACT_PD,
            SOLVER_GENERAL,
            SOLVER_DIRECT_SUM,
            SOLVER_TRANSPOSE_REUSE,
        )
    }
    source_coverage_passed = sum(kind_counts.values()) == EXPECTED_SIGNATURE_COUNT
    direct_sum_identity_passed = direct_sum_count == EXPECTED_DECOMPOSABLE_FALLBACK_COUNT
    transpose_identity_passed = (
        kind_counts[SOLVER_TRANSPOSE_REUSE] == EXPECTED_TRANSPOSE_REUSE_COUNT
    )
    if not all(
        (
            source_coverage_passed,
            direct_sum_identity_passed,
            transpose_identity_passed,
            width_passed,
            cheap_bound_passed,
        )
    ):
        raise RuntimeError("Global formal strict-metric audit failed.")
    _close_memmap(canonical)
    del canonical
    _replace_with_retry(temporary, destination)
    audit = {
        "kind_counts": kind_counts,
        "direct_sum_result_count": direct_sum_count,
        "maximum_uncertainty_width": float(np.max(widths, initial=0.0)),
        "maximum_cheap_lower_bound_violation": lower_violation,
        "maximum_cheap_upper_bound_violation": upper_violation,
        "source_coverage_passed": source_coverage_passed,
        "direct_sum_identity_passed": direct_sum_identity_passed,
        "transpose_identity_passed": transpose_identity_passed,
        "certified_interval_width_passed": width_passed,
        "cheap_bound_consistency_passed": cheap_bound_passed,
    }
    return destination, audit


def run_complete_seven_node_formal_strict_dynamics(
    *,
    project_root: str | Path,
    general_worker_count: int = DEFAULT_GENERAL_WORKER_COUNT,
    plan_progress_callback: Callable[[int, int], None] | None = None,
    solver_progress_callback: Callable[[FormalStrictProgress], None] | None = None,
) -> FormalStrictDynamicsSummary:
    """Run the complete resumable formal seven-node strict dynamics stage."""

    root = Path(project_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError("project_root does not exist.")
    if type(general_worker_count) is not int or general_worker_count <= 0:
        raise ValueError("general_worker_count must be positive.")
    if shutil.disk_usage(root).free / (1024.0**3) < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError("Free disk space is below the formal-stage safety floor.")
    start_time = perf_counter()
    source_manifest = _validate_source_audits(root)
    workspace = (
        root
        / "data"
        / "intermediate"
        / "seven_node_formal_strict_dynamics_v1"
    )
    plan = build_or_resume_formal_execution_plan(
        project_root=root,
        workspace=workspace,
        source_manifest=source_manifest,
        progress_callback=plan_progress_callback,
    )
    source_path = Path(str(source_manifest["source_path"]))
    small_catalog_path = Path(plan.small_component_catalog_path)
    fast_tasks_path = Path(plan.fast_tasks_path)
    general_tasks_path = Path(plan.general_tasks_path)
    small_catalog_sha256 = _file_sha256(small_catalog_path)
    fast_tasks_sha256 = _file_sha256(fast_tasks_path)
    general_tasks_sha256 = _file_sha256(general_tasks_path)
    fast_tasks = build_formal_partition_tasks(
        family="fast",
        source_count=plan.fast_task_count,
        partition_size=DEFAULT_FAST_PARTITION_SIZE,
    )
    general_tasks = build_formal_partition_tasks(
        family="general",
        source_count=plan.general_task_count,
        partition_size=DEFAULT_GENERAL_PARTITION_SIZE,
    )
    fast_results, computed_fast, resumed_fast = _run_partition_family(
        family="fast",
        tasks=fast_tasks,
        source_path=source_path,
        source_sha256=str(source_manifest["source_sha256"]),
        task_array_path=fast_tasks_path,
        task_array_sha256=fast_tasks_sha256,
        small_catalog_path=small_catalog_path,
        small_catalog_sha256=small_catalog_sha256,
        workspace=workspace,
        worker_count=1,
        progress_callback=solver_progress_callback,
    )
    general_results, computed_general, resumed_general = _run_partition_family(
        family="general",
        tasks=general_tasks,
        source_path=source_path,
        source_sha256=str(source_manifest["source_sha256"]),
        task_array_path=general_tasks_path,
        task_array_sha256=general_tasks_sha256,
        small_catalog_path=small_catalog_path,
        small_catalog_sha256=small_catalog_sha256,
        workspace=workspace,
        worker_count=general_worker_count,
        progress_callback=solver_progress_callback,
    )
    fast_results_path = _materialize_task_results(
        family="fast",
        results=fast_results,
        task_count=plan.fast_task_count,
        workspace=workspace,
    )
    general_results_path = _materialize_task_results(
        family="general",
        results=general_results,
        task_count=plan.general_task_count,
        workspace=workspace,
    )
    canonical_metrics_path, global_checks = _materialize_canonical_metrics(
        source_manifest=source_manifest,
        plan=plan,
        fast_results_path=fast_results_path,
        general_results_path=general_results_path,
        workspace=workspace,
    )
    partition_rows = [asdict(value) for value in [*fast_results, *general_results]]
    partition_summary_path = (
        root
        / "results"
        / "tables"
        / "seven_node_formal_strict_dynamics_partitions.csv"
    )
    _atomic_write_csv(partition_summary_path, partition_rows)
    canonical_digest = _file_sha256(canonical_metrics_path)
    kind_counts = global_checks["kind_counts"]
    summary = FormalStrictDynamicsSummary(
        stage_version=SEVEN_NODE_FORMAL_STRICT_DYNAMICS_VERSION,
        numerical_policy_version=NUMERICAL_POLICY_VERSION,
        threshold=THRESHOLD,
        canonical_signature_count=EXPECTED_SIGNATURE_COUNT,
        transpose_representative_count=plan.transpose_representative_count,
        transpose_reuse_count=plan.transpose_reuse_count,
        positive_definite_representative_count=(
            plan.positive_definite_representative_count
        ),
        fallback_representative_count=plan.fallback_representative_count,
        connected_fallback_count=plan.connected_fallback_count,
        decomposable_fallback_count=plan.decomposable_fallback_count,
        unique_small_component_count=plan.unique_small_component_count,
        fast_task_count=plan.fast_task_count,
        general_task_count=plan.general_task_count,
        computed_fast_partition_count=computed_fast,
        resumed_fast_partition_count=resumed_fast,
        computed_general_partition_count=computed_general,
        resumed_general_partition_count=resumed_general,
        exact_pd_result_count=int(kind_counts[SOLVER_EXACT_PD]),
        general_result_count=int(kind_counts[SOLVER_GENERAL]),
        direct_sum_result_count=int(kind_counts[SOLVER_DIRECT_SUM]),
        transpose_reuse_result_count=int(kind_counts[SOLVER_TRANSPOSE_REUSE]),
        maximum_uncertainty_width=float(global_checks["maximum_uncertainty_width"]),
        maximum_cheap_lower_bound_violation=float(
            global_checks["maximum_cheap_lower_bound_violation"]
        ),
        maximum_cheap_upper_bound_violation=float(
            global_checks["maximum_cheap_upper_bound_violation"]
        ),
        source_coverage_passed=bool(global_checks["source_coverage_passed"]),
        direct_sum_identity_passed=bool(global_checks["direct_sum_identity_passed"]),
        transpose_identity_passed=bool(global_checks["transpose_identity_passed"]),
        certified_interval_width_passed=bool(
            global_checks["certified_interval_width_passed"]
        ),
        cheap_bound_consistency_passed=bool(
            global_checks["cheap_bound_consistency_passed"]
        ),
        formal_metrics_complete=True,
        formal_library_modified=False,
        pareto_complete=False,
        elapsed_seconds=perf_counter() - start_time,
        workspace=str(workspace),
        canonical_metrics_path=str(canonical_metrics_path),
        canonical_metrics_sha256=canonical_digest,
        fast_task_results_path=str(fast_results_path),
        general_task_results_path=str(general_results_path),
        partition_summary_path=str(partition_summary_path),
        global_audit_path=str(
            root
            / "results"
            / "logs"
            / "seven_node_formal_strict_dynamics.json"
        ),
    )
    audit_payload = asdict(summary)
    audit_payload.update(
        {
            "source_path": str(source_manifest["source_path"]),
            "source_sha256": source_manifest["source_sha256"],
            "representative_flags_path": str(
                source_manifest["representative_flags_path"]
            ),
            "representative_flags_sha256": source_manifest[
                "representative_flags_sha256"
            ],
            "transpose_mates_path": str(source_manifest["transpose_mates_path"]),
            "transpose_mates_sha256": source_manifest["transpose_mates_sha256"],
            "pd_flags_path": str(source_manifest["pd_flags_path"]),
            "pd_flags_sha256": source_manifest["pd_flags_sha256"],
            "cheap_metrics_path": str(source_manifest["cheap_metrics_path"]),
            "cheap_metrics_sha256": source_manifest["cheap_metrics_sha256"],
            "direct_sum_audit_path": str(source_manifest["direct_sum_audit_path"]),
            "direct_sum_audit_sha256": source_manifest["direct_sum_audit_sha256"],
            "execution_plan_audit_path": plan.plan_audit_path,
            "execution_plan_audit_sha256": _file_sha256(Path(plan.plan_audit_path)),
            "fast_task_results_sha256": _file_sha256(fast_results_path),
            "general_task_results_sha256": _file_sha256(general_results_path),
            "partition_summary_sha256": _file_sha256(partition_summary_path),
        }
    )
    _atomic_write_json(Path(summary.global_audit_path), audit_payload)
    return summary
