"""Exact seven-node structural screening and dynamics-cost analysis.

This stage performs two operations without evaluating all strict settling times.

First, it exploits the fact that topologies mapped to the same permutation-
canonical grounded-Laplacian code have identical dynamical objectives. Within
one dynamics class and one OODA configuration, only structural Pareto records
in ``(edge_count, single_edge_survival_fraction)`` can contribute to either a
configuration Pareto set or its deterministic fastest representative. The same
reduction is also computed globally across configurations. This reduction is
exact and does not use a heuristic score.

Second, it benchmarks the existing certified Lyapunov-tail and strict settling-
time implementations on a deterministic subset of the surviving dynamics
classes. The benchmark is planning evidence only; it does not mark formal
metrics or Pareto results complete.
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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from io import StringIO
from math import log
from pathlib import Path
from time import perf_counter, sleep
from typing import Final

import numpy as np

SEVEN_NODE_DYNAMICS_SCREENING_VERSION: Final[str] = (
    "seven-node-dynamics-screening-analysis-1.0.0"
)
EXPECTED_TOPOLOGY_COUNT: Final[int] = 49_757_347
EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT: Final[int] = 21_495_310
EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT: Final[int] = 5_778_323
EXPECTED_SOURCE_PARTITION_COUNT: Final[int] = 1_262
EXPECTED_CONFIGURATION_COUNT: Final[int] = 20
MIN_EDGE_COUNT: Final[int] = 6
MAX_EDGE_COUNT: Final[int] = 27
EDGE_COUNT_WIDTH: Final[int] = MAX_EDGE_COUNT - MIN_EDGE_COUNT + 1
DEFAULT_SCREENING_CHUNK_SIZE: Final[int] = 250_000
DEFAULT_CHEAP_BENCHMARK_SAMPLE_COUNT: Final[int] = 2_048
DEFAULT_STRICT_BENCHMARK_SAMPLE_COUNT: Final[int] = 64
DEFAULT_STRICT_BENCHMARK_WORKERS: Final[int] = 8
MINIMUM_FREE_DISK_GIB: Final[float] = 80.0
_ATOMIC_REPLACE_MAX_ATTEMPTS: Final[int] = 20
_ATOMIC_REPLACE_INITIAL_DELAY_SECONDS: Final[float] = 0.05
_ATOMIC_REPLACE_MAX_DELAY_SECONDS: Final[float] = 1.0

_FEATURE_HEADER_SIZE: Final[int] = 80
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

if _FEATURE_DTYPE.itemsize != 26:
    raise RuntimeError("Unexpected compact feature record width.")

_POPCOUNT_U8: Final[np.ndarray] = np.asarray(
    [value.bit_count() for value in range(256)],
    dtype=np.uint8,
)


@dataclass(frozen=True, slots=True)
class StructuralSkylineSummary:
    """Exact structural reduction counts for one scope."""

    scope_id: str
    source_topology_count: int
    nonempty_signature_edge_pair_count: int
    skyline_pair_count: int
    surviving_signature_count: int
    maximum_skyline_width: int

    def __post_init__(self) -> None:
        """Validate exact structural count conservation."""

        if not self.scope_id:
            raise ValueError("scope_id cannot be empty.")
        if self.source_topology_count < 0:
            raise ValueError("source_topology_count cannot be negative.")
        if self.nonempty_signature_edge_pair_count < 0:
            raise ValueError(
                "nonempty_signature_edge_pair_count cannot be negative."
            )
        if not (
            0
            <= self.skyline_pair_count
            <= self.nonempty_signature_edge_pair_count
        ):
            raise ValueError("skyline_pair_count is inconsistent.")
        if not (
            0
            <= self.surviving_signature_count
            <= EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ):
            raise ValueError("surviving_signature_count is inconsistent.")
        if not 0 <= self.maximum_skyline_width <= EDGE_COUNT_WIDTH:
            raise ValueError("maximum_skyline_width is inconsistent.")


@dataclass(frozen=True, slots=True)
class DynamicsBenchmarkRow:
    """One deterministic dynamics benchmark setting."""

    benchmark_name: str
    worker_count: int
    sample_count: int
    elapsed_seconds: float
    signatures_per_second: float
    projected_required_signature_hours: float
    maximum_repeat_difference: float
    lower_bound_valid: bool
    upper_bound_valid: bool

    def __post_init__(self) -> None:
        """Validate benchmark fields."""

        if not self.benchmark_name:
            raise ValueError("benchmark_name cannot be empty.")
        if self.worker_count <= 0:
            raise ValueError("worker_count must be positive.")
        if self.sample_count <= 0:
            raise ValueError("sample_count must be positive.")
        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds cannot be negative.")
        if self.signatures_per_second <= 0.0:
            raise ValueError("signatures_per_second must be positive.")
        if self.projected_required_signature_hours < 0.0:
            raise ValueError(
                "projected_required_signature_hours cannot be negative."
            )
        if self.maximum_repeat_difference < 0.0:
            raise ValueError("maximum_repeat_difference cannot be negative.")


@dataclass(frozen=True, slots=True)
class DynamicsScreeningProgress:
    """One structural aggregation progress event."""

    completed_partition_count: int
    total_partition_count: int
    processed_topology_count: int
    current_configuration_id: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate progress accounting."""

        if not 0 < self.completed_partition_count <= self.total_partition_count:
            raise ValueError("completed_partition_count is inconsistent.")
        if self.processed_topology_count < 0:
            raise ValueError("processed_topology_count cannot be negative.")
        if not self.current_configuration_id:
            raise ValueError("current_configuration_id cannot be empty.")
        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class DynamicsScreeningSummary:
    """Global exact screening and benchmark audit."""

    screening_version: str
    topology_count: int
    raw_dynamic_signature_count: int
    canonical_dynamic_signature_count: int
    source_partition_count: int
    configuration_count: int
    processed_topology_count: int
    required_dynamic_signature_count: int
    structurally_screened_signature_count: int
    required_dynamic_signature_ratio: float
    global_nonempty_pair_count: int
    global_skyline_pair_count: int
    configuration_skyline_pair_count: int
    maximum_configuration_skyline_width: int
    structural_screening_safe_for_global_pareto: bool
    structural_screening_safe_for_configuration_pareto: bool
    structural_screening_safe_for_global_fastest: bool
    structural_screening_safe_for_configuration_fastest: bool
    source_coverage_passed: bool
    structural_screening_complete: bool
    benchmark_complete: bool
    best_strict_benchmark_worker_count: int
    best_strict_signatures_per_second: float
    projected_required_strict_eps_0_02_hours: float
    projected_required_strict_eps_0_02_within_twelve_hours: bool
    formal_library_materialized: bool
    metrics_complete: bool
    pareto_complete: bool
    elapsed_seconds: float
    workspace: str
    required_signature_flags_path: str
    global_skyline_masks_path: str
    global_best_survival_path: str
    configuration_summary_path: str
    benchmark_table_path: str
    global_audit_path: str

    def __post_init__(self) -> None:
        """Validate exact stage boundaries and count conservation."""

        if self.screening_version != SEVEN_NODE_DYNAMICS_SCREENING_VERSION:
            raise ValueError("Unexpected screening version.")
        if self.topology_count != EXPECTED_TOPOLOGY_COUNT:
            raise ValueError("Seven-node topology count changed.")
        if self.raw_dynamic_signature_count != (
            EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT
        ):
            raise ValueError("Seven-node raw signature count changed.")
        if self.canonical_dynamic_signature_count != (
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ):
            raise ValueError("Seven-node canonical signature count changed.")
        if self.source_partition_count != EXPECTED_SOURCE_PARTITION_COUNT:
            raise ValueError("Seven-node source partition count changed.")
        if self.configuration_count != EXPECTED_CONFIGURATION_COUNT:
            raise ValueError("Seven-node configuration count changed.")
        if self.processed_topology_count != self.topology_count:
            raise ValueError("Structural source topology coverage is incomplete.")
        if not (
            0
            < self.required_dynamic_signature_count
            <= self.canonical_dynamic_signature_count
        ):
            raise ValueError("required_dynamic_signature_count is invalid.")
        if (
            self.required_dynamic_signature_count
            + self.structurally_screened_signature_count
            != self.canonical_dynamic_signature_count
        ):
            raise ValueError("Structural screening counts do not conserve.")
        if not 0.0 < self.required_dynamic_signature_ratio <= 1.0:
            raise ValueError("required_dynamic_signature_ratio is invalid.")
        if self.global_skyline_pair_count > self.global_nonempty_pair_count:
            raise ValueError("Global skyline pair count is inconsistent.")
        if self.configuration_skyline_pair_count < self.global_skyline_pair_count:
            raise ValueError(
                "Configuration skyline total cannot be smaller than global."
            )
        if not 0 <= self.maximum_configuration_skyline_width <= EDGE_COUNT_WIDTH:
            raise ValueError("Maximum configuration skyline width is invalid.")
        safety_flags = (
            self.structural_screening_safe_for_global_pareto,
            self.structural_screening_safe_for_configuration_pareto,
            self.structural_screening_safe_for_global_fastest,
            self.structural_screening_safe_for_configuration_fastest,
            self.source_coverage_passed,
            self.structural_screening_complete,
            self.benchmark_complete,
        )
        if not all(safety_flags):
            raise ValueError("A required screening audit flag is false.")
        if self.best_strict_benchmark_worker_count <= 0:
            raise ValueError("Best strict benchmark worker count is invalid.")
        if self.best_strict_signatures_per_second <= 0.0:
            raise ValueError("Best strict benchmark throughput is invalid.")
        if self.projected_required_strict_eps_0_02_hours < 0.0:
            raise ValueError("Projected strict dynamics hours are invalid.")
        if self.formal_library_materialized:
            raise ValueError("This analysis must not claim formal materialization.")
        if self.metrics_complete or self.pareto_complete:
            raise ValueError("This analysis must not claim later-stage completion.")


def _replace_path_with_retry(
    source_path: Path,
    destination_path: Path,
    *,
    max_attempts: int = _ATOMIC_REPLACE_MAX_ATTEMPTS,
    initial_delay_seconds: float = _ATOMIC_REPLACE_INITIAL_DELAY_SECONDS,
    maximum_delay_seconds: float = _ATOMIC_REPLACE_MAX_DELAY_SECONDS,
) -> None:
    """Atomically replace one path, retrying transient Windows file locks."""

    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer.")
    if initial_delay_seconds < 0.0 or maximum_delay_seconds < 0.0:
        raise ValueError("Retry delays cannot be negative.")
    if initial_delay_seconds > maximum_delay_seconds:
        raise ValueError(
            "initial_delay_seconds cannot exceed maximum_delay_seconds."
        )

    delay_seconds = initial_delay_seconds

    for attempt_index in range(max_attempts):
        try:
            os.replace(source_path, destination_path)
            return
        except PermissionError:
            if attempt_index + 1 >= max_attempts:
                raise
        except OSError as error:
            retryable_windows_error = (
                os.name == "nt"
                and getattr(error, "winerror", None) in {5, 32, 33}
            )

            if not retryable_windows_error or attempt_index + 1 >= max_attempts:
                raise

        sleep(delay_seconds)
        delay_seconds = min(
            maximum_delay_seconds,
            max(delay_seconds * 2.0, initial_delay_seconds),
        )

    raise RuntimeError("Atomic path replacement exhausted all retry attempts.")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes atomically with flush, retry, and temporary cleanup."""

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
    """Return a streaming SHA-256 digest."""

    digest = hashlib.sha256()

    with path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


def compare_survival_fractions_exact(
    first_numerator: int,
    first_denominator: int,
    second_numerator: int,
    second_denominator: int,
) -> int:
    """Compare two non-negative survival fractions by cross multiplication.

    Returns ``-1`` when the first fraction is smaller, ``0`` when equal, and
    ``1`` when larger.
    """

    values = (
        first_numerator,
        first_denominator,
        second_numerator,
        second_denominator,
    )

    if any(type(value) is not int for value in values):
        raise ValueError("Survival fraction components must be integers.")
    if first_denominator <= 0 or second_denominator <= 0:
        raise ValueError("Survival denominators must be positive.")
    if not 0 <= first_numerator <= first_denominator:
        raise ValueError("The first survival fraction is invalid.")
    if not 0 <= second_numerator <= second_denominator:
        raise ValueError("The second survival fraction is invalid.")

    left = first_numerator * second_denominator
    right = second_numerator * first_denominator

    if left < right:
        return -1
    if left > right:
        return 1
    return 0


def structural_skyline_mask_for_row(
    best_survival_plus_one: Sequence[int],
) -> int:
    """Return the exact within-dynamics structural skyline bit mask.

    ``best_survival_plus_one[k]`` is zero when no topology exists at edge count
    ``MIN_EDGE_COUNT + k`` and otherwise stores the maximum survival numerator
    plus one. Only the maximum numerator at a fixed edge count can survive.
    """

    if len(best_survival_plus_one) != EDGE_COUNT_WIDTH:
        raise ValueError("Unexpected structural edge-count width.")

    best_numerator: int | None = None
    best_denominator: int | None = None
    mask = 0

    for offset, encoded_value in enumerate(best_survival_plus_one):
        value = int(encoded_value)

        if not 0 <= value <= 28:
            raise ValueError("Encoded structural survival value is invalid.")
        if value == 0:
            continue

        edge_count = MIN_EDGE_COUNT + offset
        numerator = value - 1

        if numerator > edge_count:
            raise ValueError("Survival numerator exceeds edge count.")

        dominated = False

        if best_numerator is not None and best_denominator is not None:
            dominated = (
                compare_survival_fractions_exact(
                    best_numerator,
                    best_denominator,
                    numerator,
                    edge_count,
                )
                >= 0
            )

        if not dominated:
            mask |= 1 << offset

        if best_numerator is None or best_denominator is None:
            best_numerator = numerator
            best_denominator = edge_count
        elif (
            compare_survival_fractions_exact(
                numerator,
                edge_count,
                best_numerator,
                best_denominator,
            )
            > 0
        ):
            best_numerator = numerator
            best_denominator = edge_count

    return mask


def compute_structural_skyline_masks(
    best_survival_plus_one: np.ndarray,
    *,
    chunk_size: int = DEFAULT_SCREENING_CHUNK_SIZE,
    output_path: Path | None = None,
) -> tuple[np.ndarray, StructuralSkylineSummary]:
    """Compute exact skyline masks for a dense signature-edge table."""

    source = np.asarray(best_survival_plus_one)

    if source.ndim != 2 or source.shape[1] != EDGE_COUNT_WIDTH:
        raise ValueError("best_survival_plus_one has an invalid shape.")
    if source.dtype.kind not in {"u", "i"}:
        raise ValueError("best_survival_plus_one must use an integer dtype.")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    signature_count = int(source.shape[0])

    if output_path is None:
        masks = np.zeros(signature_count, dtype="<u4")
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        masks = np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype="<u4",
            shape=(signature_count,),
        )

    nonempty_pair_count = int(np.count_nonzero(source))
    skyline_pair_count = 0
    surviving_signature_count = 0
    maximum_width = 0

    for start in range(0, signature_count, chunk_size):
        stop = min(signature_count, start + chunk_size)
        chunk = np.asarray(source[start:stop], dtype=np.int16)
        chunk_masks = np.zeros(stop - start, dtype=np.uint32)
        best_num = np.zeros(stop - start, dtype=np.int16)
        best_den = np.zeros(stop - start, dtype=np.int16)

        for offset in range(EDGE_COUNT_WIDTH):
            edge_count = MIN_EDGE_COUNT + offset
            encoded = chunk[:, offset]
            valid = encoded > 0
            numerator = encoded - 1
            has_previous = best_den > 0
            dominated = (
                valid
                & has_previous
                & (best_num * edge_count >= numerator * best_den)
            )
            keep = valid & ~dominated
            chunk_masks[keep] |= np.uint32(1 << offset)
            better = valid & (
                ~has_previous
                | (numerator * best_den > best_num * edge_count)
            )
            best_num[better] = numerator[better]
            best_den[better] = edge_count

        masks[start:stop] = chunk_masks
        mask_bytes = chunk_masks.view(np.uint8).reshape(-1, 4)
        widths = _POPCOUNT_U8[mask_bytes].sum(axis=1, dtype=np.uint8)
        skyline_pair_count += int(widths.sum(dtype=np.uint64))
        surviving_signature_count += int(np.count_nonzero(widths))

        if widths.size:
            maximum_width = max(maximum_width, int(widths.max()))

    if isinstance(masks, np.memmap):
        masks.flush()

    summary = StructuralSkylineSummary(
        scope_id="in_memory",
        source_topology_count=0,
        nonempty_signature_edge_pair_count=nonempty_pair_count,
        skyline_pair_count=skyline_pair_count,
        surviving_signature_count=surviving_signature_count,
        maximum_skyline_width=maximum_width,
    )
    return masks, summary


def deterministic_sample_indices(
    candidate_indices: Sequence[int] | np.ndarray,
    *,
    sample_count: int,
) -> np.ndarray:
    """Select stable evenly spaced candidate indices."""

    candidates = np.asarray(candidate_indices, dtype=np.int64)

    if candidates.ndim != 1 or candidates.size == 0:
        raise ValueError("candidate_indices must be a nonempty one-dimensional array.")
    if np.any(candidates < 0):
        raise ValueError("candidate_indices cannot contain negative values.")
    if candidates.size > 1 and not bool(np.all(candidates[1:] > candidates[:-1])):
        raise ValueError("candidate_indices must be strictly increasing.")
    if type(sample_count) is not int or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer.")

    actual_count = min(sample_count, int(candidates.size))
    positions = np.linspace(
        0,
        candidates.size - 1,
        num=actual_count,
        dtype=np.int64,
    )
    return np.asarray(candidates[positions], dtype=np.int64)


def certified_trace_settling_lower_bound(
    grounded_laplacian: np.ndarray,
    *,
    threshold: float,
) -> float:
    """Return a rigorous spectral settling-time lower bound.

    Let ``alpha`` be the minimum real part of the eigenvalues of ``L_g``.
    Since ``alpha <= trace(L_g) / n`` and
    ``||exp(-L_g t)||_2 >= exp(-alpha t)``, any strict settling time satisfies

        T_eps >= log(1 / eps) / (trace(L_g) / n).

    The trace is an exact integer for the current unweighted model, so this
    bound does not require a numerically estimated eigenvalue.
    """

    matrix = np.asarray(grounded_laplacian, dtype=np.float64)

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
    ):
        raise ValueError("grounded_laplacian must be a nonempty square matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("grounded_laplacian must contain finite values.")
    if isinstance(threshold, bool):
        raise ValueError("threshold must lie strictly between zero and one.")

    validated_threshold = float(threshold)

    if not 0.0 < validated_threshold < 1.0:
        raise ValueError("threshold must lie strictly between zero and one.")

    average_real_eigenvalue = float(np.trace(matrix) / matrix.shape[0])

    if average_real_eigenvalue <= 0.0:
        raise ValueError("The average grounded-Laplacian eigenvalue is nonpositive.")

    return float(log(1.0 / validated_threshold) / average_real_eigenvalue)


def safe_bound_dominates(
    *,
    dominating_edge_count: int,
    dominating_survival_numerator: int,
    dominating_survival_denominator: int,
    dominating_energy: float,
    dominating_settling_upper_bound: float,
    candidate_edge_count: int,
    candidate_survival_numerator: int,
    candidate_survival_denominator: int,
    candidate_energy: float,
    candidate_settling_lower_bound: float,
    energy_atol: float = 1e-12,
    energy_rtol: float = 1e-12,
) -> bool:
    """Return whether interval information certifies four-objective dominance.

    The rule is conservative: the dominating topology's certified settling
    upper bound must not exceed the candidate's rigorous settling lower bound.
    """

    integer_values = (
        dominating_edge_count,
        dominating_survival_numerator,
        dominating_survival_denominator,
        candidate_edge_count,
        candidate_survival_numerator,
        candidate_survival_denominator,
    )

    if any(type(value) is not int for value in integer_values):
        raise ValueError("Structural objective fields must be integers.")
    if dominating_edge_count <= 0 or candidate_edge_count <= 0:
        raise ValueError("edge_count must be positive.")

    survival_comparison = compare_survival_fractions_exact(
        dominating_survival_numerator,
        dominating_survival_denominator,
        candidate_survival_numerator,
        candidate_survival_denominator,
    )
    structural_not_worse = (
        dominating_edge_count <= candidate_edge_count
        and survival_comparison >= 0
    )

    if not structural_not_worse:
        return False

    numeric_values = (
        dominating_energy,
        dominating_settling_upper_bound,
        candidate_energy,
        candidate_settling_lower_bound,
        energy_atol,
        energy_rtol,
    )

    if any(not np.isfinite(float(value)) for value in numeric_values):
        raise ValueError("Continuous objective and bound values must be finite.")
    if energy_atol < 0.0 or energy_rtol < 0.0:
        raise ValueError("Energy tolerances cannot be negative.")

    energy_tolerance = energy_atol + energy_rtol * max(
        abs(float(dominating_energy)),
        abs(float(candidate_energy)),
    )
    energy_not_worse = (
        float(dominating_energy)
        <= float(candidate_energy) + energy_tolerance
    )
    settling_not_worse = (
        float(dominating_settling_upper_bound)
        <= float(candidate_settling_lower_bound)
    )

    if not energy_not_worse or not settling_not_worse:
        return False

    strictly_better = (
        dominating_edge_count < candidate_edge_count
        or survival_comparison > 0
        or float(dominating_energy)
        < float(candidate_energy) - energy_tolerance
        or float(dominating_settling_upper_bound)
        < float(candidate_settling_lower_bound)
    )
    return strictly_better


def _decode_grounded_laplacian(code: int) -> np.ndarray:
    """Decode one canonical dynamics code through the established codec."""

    from ooda_topology.search.seven_node_compact_materialization import (
        decode_raw_dynamics_code,
    )

    return np.asarray(decode_raw_dynamics_code(int(code)), dtype=np.float64)


def _cheap_dynamic_worker(code: int) -> tuple[float, float, float]:
    """Compute Lyapunov energy and certified threshold bounds for one code."""

    from ooda_topology.metrics import build_lyapunov_tail_bound

    matrix = _decode_grounded_laplacian(code)
    lower_bound = certified_trace_settling_lower_bound(
        matrix,
        threshold=0.02,
    )
    tail_bound = build_lyapunov_tail_bound(matrix)
    upper_bound = tail_bound.threshold_time(0.02)
    energy = float(tail_bound.lyapunov_max_eigenvalue)
    return energy, lower_bound, upper_bound


def _strict_dynamic_worker(code: int) -> tuple[float, float, float, float]:
    """Compute one certified strict settling result and its screening bounds."""

    from ooda_topology.metrics import (
        FORMAL_SETTLING_TIME_TOLERANCE,
        build_lyapunov_tail_bound,
        strict_worst_case_settling_time,
    )

    matrix = _decode_grounded_laplacian(code)
    lower_bound = certified_trace_settling_lower_bound(
        matrix,
        threshold=0.02,
    )
    tail_bound = build_lyapunov_tail_bound(matrix)
    upper_bound = tail_bound.threshold_time(0.02)
    result = strict_worst_case_settling_time(
        matrix,
        threshold=0.02,
        time_tolerance=FORMAL_SETTLING_TIME_TOLERANCE,
    )
    settling_time = float(getattr(result, "settling_time", result))
    energy = float(tail_bound.lyapunov_max_eigenvalue)
    return energy, lower_bound, upper_bound, settling_time


def _run_worker_map(
    worker: Callable[[int], tuple[float, ...]],
    codes: Sequence[int],
    *,
    worker_count: int,
) -> list[tuple[float, ...]]:
    """Run one deterministic worker mapping."""

    code_values = [int(code) for code in codes]

    if worker_count == 1:
        return [worker(code) for code in code_values]

    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
    ) as executor:
        return list(executor.map(worker, code_values, chunksize=1))


def run_dynamics_benchmarks(
    canonical_codes: np.ndarray,
    required_indices: np.ndarray,
    *,
    required_signature_count: int,
    cheap_sample_count: int = DEFAULT_CHEAP_BENCHMARK_SAMPLE_COUNT,
    strict_sample_count: int = DEFAULT_STRICT_BENCHMARK_SAMPLE_COUNT,
    strict_worker_counts: Sequence[int] = (1, DEFAULT_STRICT_BENCHMARK_WORKERS),
) -> tuple[DynamicsBenchmarkRow, ...]:
    """Run deterministic cheap and strict dynamics cost benchmarks."""

    codes = np.asarray(canonical_codes, dtype=np.uint64)
    required = np.asarray(required_indices, dtype=np.int64)

    if codes.ndim != 1 or codes.size != EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT:
        raise ValueError("canonical_codes has an unexpected shape.")
    if required.ndim != 1 or required.size != required_signature_count:
        raise ValueError("required_indices count is inconsistent.")
    if required_signature_count <= 0:
        raise ValueError("required_signature_count must be positive.")

    cheap_indices = deterministic_sample_indices(
        required,
        sample_count=cheap_sample_count,
    )
    cheap_codes = np.asarray(codes[cheap_indices], dtype=np.uint64)
    cheap_start = perf_counter()
    cheap_results = _run_worker_map(
        _cheap_dynamic_worker,
        cheap_codes,
        worker_count=1,
    )
    cheap_elapsed = perf_counter() - cheap_start
    cheap_throughput = len(cheap_results) / cheap_elapsed
    cheap_lower_valid = all(
        lower <= upper for _, lower, upper in cheap_results
    )
    cheap_row = DynamicsBenchmarkRow(
        benchmark_name="lyapunov_energy_and_bounds",
        worker_count=1,
        sample_count=len(cheap_results),
        elapsed_seconds=cheap_elapsed,
        signatures_per_second=cheap_throughput,
        projected_required_signature_hours=(
            required_signature_count / cheap_throughput / 3600.0
        ),
        maximum_repeat_difference=0.0,
        lower_bound_valid=cheap_lower_valid,
        upper_bound_valid=cheap_lower_valid,
    )

    strict_indices = deterministic_sample_indices(
        required,
        sample_count=strict_sample_count,
    )
    strict_codes = np.asarray(codes[strict_indices], dtype=np.uint64)
    rows: list[DynamicsBenchmarkRow] = [cheap_row]
    reference_results: np.ndarray | None = None

    for worker_count in strict_worker_counts:
        if type(worker_count) is not int or worker_count <= 0:
            raise ValueError("strict_worker_counts must contain positive integers.")

        start = perf_counter()
        result_tuples = _run_worker_map(
            _strict_dynamic_worker,
            strict_codes,
            worker_count=worker_count,
        )
        elapsed = perf_counter() - start
        result_array = np.asarray(result_tuples, dtype=np.float64)
        throughput = len(result_tuples) / elapsed
        lower_valid = bool(np.all(result_array[:, 1] <= result_array[:, 3] + 1e-7))
        upper_valid = bool(np.all(result_array[:, 3] <= result_array[:, 2] + 1e-7))

        if reference_results is None:
            reference_results = result_array
            repeat_difference = 0.0
        else:
            repeat_difference = float(
                np.max(np.abs(reference_results - result_array))
            )

        rows.append(
            DynamicsBenchmarkRow(
                benchmark_name="strict_settling_eps_0_02",
                worker_count=worker_count,
                sample_count=len(result_tuples),
                elapsed_seconds=elapsed,
                signatures_per_second=throughput,
                projected_required_signature_hours=(
                    required_signature_count / throughput / 3600.0
                ),
                maximum_repeat_difference=repeat_difference,
                lower_bound_valid=lower_valid,
                upper_bound_valid=upper_valid,
            )
        )

    strict_rows = [
        row
        for row in rows
        if row.benchmark_name == "strict_settling_eps_0_02"
    ]

    if not strict_rows or not all(
        row.lower_bound_valid and row.upper_bound_valid for row in strict_rows
    ):
        raise RuntimeError("Settling benchmark bounds failed validation.")

    return tuple(rows)


def _load_validated_sources(project_root: Path) -> dict[str, object]:
    """Load and validate all sealed source arrays and audits."""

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

    if not compact_audit_path.is_file() or not canonical_audit_path.is_file():
        raise FileNotFoundError("Required seven-node source audits are missing.")

    compact_audit = json.loads(compact_audit_path.read_text(encoding="utf-8"))
    canonical_audit = json.loads(
        canonical_audit_path.read_text(encoding="utf-8")
    )

    compact_expectations = {
        "topology_count": EXPECTED_TOPOLOGY_COUNT,
        "raw_dynamic_signature_count": EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
        "feature_coverage_passed": True,
        "raw_signature_count_complete": True,
    }
    canonical_expectations = {
        "topology_count": EXPECTED_TOPOLOGY_COUNT,
        "raw_dynamic_signature_count": EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
        "permutation_canonical_signature_count": (
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ),
        "source_coverage_passed": True,
        "permutation_canonical_count_complete": True,
        "canonical_mapping_complete": True,
    }

    if any(
        compact_audit.get(key) != value
        for key, value in compact_expectations.items()
    ):
        raise RuntimeError("Compact feature source audit is inconsistent.")
    if any(
        canonical_audit.get(key) != value
        for key, value in canonical_expectations.items()
    ):
        raise RuntimeError("Canonical dynamics source audit is inconsistent.")

    raw_signature_path = Path(str(compact_audit["raw_signature_path"]))
    mapping_path = Path(str(canonical_audit["canonical_mapping_path"]))
    canonical_signature_path = Path(
        str(canonical_audit["canonical_signature_path"])
    )

    for path in (raw_signature_path, mapping_path, canonical_signature_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required source array is missing: {path}")

    expected_digests = (
        (raw_signature_path, compact_audit["raw_signature_file_sha256"]),
        (mapping_path, canonical_audit["canonical_mapping_sha256"]),
        (
            canonical_signature_path,
            canonical_audit["canonical_signature_sha256"],
        ),
    )

    for path, expected_digest in expected_digests:
        if _file_sha256(path) != expected_digest:
            raise RuntimeError(f"Source SHA-256 mismatch: {path}")

    raw_signatures = np.load(
        raw_signature_path,
        mmap_mode="r",
        allow_pickle=False,
    )
    mapping = np.load(mapping_path, mmap_mode="r", allow_pickle=False)
    canonical_signatures = np.load(
        canonical_signature_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if raw_signatures.dtype != np.dtype("<u8"):
        raise RuntimeError("Raw signature dtype changed.")
    if mapping.dtype != np.dtype("<u8"):
        raise RuntimeError("Canonical mapping dtype changed.")
    if canonical_signatures.dtype != np.dtype("<u8"):
        raise RuntimeError("Canonical signature dtype changed.")
    if raw_signatures.shape != (EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,):
        raise RuntimeError("Raw signature shape changed.")
    if mapping.shape != (EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,):
        raise RuntimeError("Canonical mapping shape changed.")
    if canonical_signatures.shape != (
        EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
    ):
        raise RuntimeError("Canonical signature shape changed.")
    if not bool(np.all(raw_signatures[1:] > raw_signatures[:-1])):
        raise RuntimeError("Raw signatures are not strictly sorted.")
    if not bool(np.all(canonical_signatures[1:] > canonical_signatures[:-1])):
        raise RuntimeError("Canonical signatures are not strictly sorted.")

    return {
        "compact_audit": compact_audit,
        "canonical_audit": canonical_audit,
        "raw_signatures": raw_signatures,
        "mapping": mapping,
        "canonical_signatures": canonical_signatures,
        "source_manifest": hashlib.sha256(
            json.dumps(
                {
                    "compact_feature_manifest_sha256": compact_audit[
                        "feature_manifest_sha256"
                    ],
                    "raw_signature_sha256": compact_audit[
                        "raw_signature_file_sha256"
                    ],
                    "canonical_mapping_sha256": canonical_audit[
                        "canonical_mapping_sha256"
                    ],
                    "canonical_signature_sha256": canonical_audit[
                        "canonical_signature_sha256"
                    ],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }


def _feature_path(feature_workspace: Path, task: object) -> Path:
    """Return one deterministic compact feature path."""

    return (
        feature_workspace
        / "partitions"
        / str(task.configuration_id)
        / f"edge_count={int(task.edge_count):02d}"
        / f"{task.partition_id}.features.bin"
    )


def _feature_audit_path(feature_workspace: Path, task: object) -> Path:
    """Return one deterministic compact feature audit path."""

    return _feature_path(feature_workspace, task).with_suffix(".json")


def _read_feature_array(path: Path, record_count: int) -> np.memmap:
    """Open one validated feature array as a read-only memmap."""

    expected_size = _FEATURE_HEADER_SIZE + record_count * _FEATURE_DTYPE.itemsize

    if path.stat().st_size != expected_size:
        raise RuntimeError(f"Feature file size changed: {path}")

    return np.memmap(
        path,
        dtype=_FEATURE_DTYPE,
        mode="r",
        offset=_FEATURE_HEADER_SIZE,
        shape=(record_count,),
    )


def _load_or_initialize_state(
    *,
    state_path: Path,
    source_manifest: str,
    global_best_path: Path,
    required_flags_path: Path,
) -> dict[str, object]:
    """Load a valid resumable state or initialize a clean one."""

    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        expectations = {
            "screening_version": SEVEN_NODE_DYNAMICS_SCREENING_VERSION,
            "source_manifest": source_manifest,
        }

        if any(state.get(key) != value for key, value in expectations.items()):
            raise RuntimeError(
                "Existing screening checkpoint belongs to different sources."
            )
        if not global_best_path.is_file() or not required_flags_path.is_file():
            raise RuntimeError("Screening checkpoint arrays are incomplete.")
        return state

    if global_best_path.exists() or required_flags_path.exists():
        raise RuntimeError(
            "Screening arrays exist without a state file; remove only the new "
            "seven_node_dynamics_screening_analysis_v1 workspace and retry."
        )

    global_best_path.parent.mkdir(parents=True, exist_ok=True)
    global_best = np.lib.format.open_memmap(
        global_best_path,
        mode="w+",
        dtype="u1",
        shape=(EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT, EDGE_COUNT_WIDTH),
    )
    global_best[:] = 0
    global_best.flush()
    del global_best

    required_flags = np.lib.format.open_memmap(
        required_flags_path,
        mode="w+",
        dtype="u1",
        shape=(EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,),
    )
    required_flags[:] = 0
    required_flags.flush()
    del required_flags

    state = {
        "screening_version": SEVEN_NODE_DYNAMICS_SCREENING_VERSION,
        "source_manifest": source_manifest,
        "completed_partition_ids": [],
        "completed_configuration_ids": [],
        "configuration_rows": [],
        "processed_topology_count": 0,
        "status": "running",
    }
    _atomic_write_json(state_path, state)
    return state


def _configuration_best_path(workspace: Path, configuration_id: str) -> Path:
    """Return the temporary dense table for one configuration."""

    return workspace / "staging" / f"{configuration_id}.best_survival.npy"


def _update_best_tables(
    *,
    feature_array: np.ndarray,
    edge_count: int,
    raw_signatures: np.ndarray,
    mapping: np.ndarray,
    canonical_signatures: np.ndarray,
    global_best: np.ndarray,
    configuration_best: np.ndarray,
) -> int:
    """Map one feature shard and update exact best-survival cells."""

    raw_codes = np.asarray(feature_array["raw_dynamics_code"], dtype=np.uint64)
    raw_indices = np.searchsorted(raw_signatures, raw_codes)

    if bool(np.any(raw_indices >= raw_signatures.size)):
        raise RuntimeError("A feature raw dynamics code is absent from the source.")
    if not bool(np.all(raw_signatures[raw_indices] == raw_codes)):
        raise RuntimeError("A feature raw dynamics code failed exact lookup.")

    canonical_codes = np.asarray(mapping[raw_indices], dtype=np.uint64)
    canonical_indices = np.searchsorted(canonical_signatures, canonical_codes)

    if bool(np.any(canonical_indices >= canonical_signatures.size)):
        raise RuntimeError("A canonical dynamics code is absent from its source.")
    if not bool(np.all(canonical_signatures[canonical_indices] == canonical_codes)):
        raise RuntimeError("A canonical dynamics code failed exact lookup.")

    survival_total = np.asarray(
        feature_array["single_edge_survival_total"],
        dtype=np.uint8,
    )

    if not bool(np.all(survival_total == edge_count)):
        raise RuntimeError("Structural robustness denominator changed.")

    encoded_survival = (
        np.asarray(
            feature_array["single_edge_survive_count"],
            dtype=np.uint8,
        )
        + np.uint8(1)
    )
    offset = edge_count - MIN_EDGE_COUNT
    global_column = global_best[:, offset]
    configuration_column = configuration_best[:, offset]
    np.maximum.at(global_column, canonical_indices, encoded_survival)
    np.maximum.at(configuration_column, canonical_indices, encoded_survival)
    return int(feature_array.size)


def run_complete_seven_node_dynamics_screening_analysis(
    *,
    project_root: str | Path,
    progress_callback: Callable[[DynamicsScreeningProgress], None] | None = None,
    cheap_sample_count: int = DEFAULT_CHEAP_BENCHMARK_SAMPLE_COUNT,
    strict_sample_count: int = DEFAULT_STRICT_BENCHMARK_SAMPLE_COUNT,
) -> DynamicsScreeningSummary:
    """Run exact structural screening and deterministic cost benchmarks."""

    from ooda_topology.search.seven_node_exact_search import (
        DEFAULT_SEVEN_NODE_PARTITION_SIZE,
        build_exact_search_partition_tasks,
    )

    root = Path(project_root).resolve()

    if not root.is_dir():
        raise FileNotFoundError("project_root does not exist.")
    if shutil.disk_usage(root).free / (1024.0**3) < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError("Free disk space is below the screening safety floor.")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None.")

    start_time = perf_counter()
    sources = _load_validated_sources(root)
    raw_signatures = sources["raw_signatures"]
    mapping = sources["mapping"]
    canonical_signatures = sources["canonical_signatures"]
    source_manifest = str(sources["source_manifest"])
    compact_audit = dict(sources["compact_audit"])
    feature_workspace = Path(str(compact_audit["workspace"]))
    tasks = build_exact_search_partition_tasks(
        partition_size=DEFAULT_SEVEN_NODE_PARTITION_SIZE,
    )

    if len(tasks) != EXPECTED_SOURCE_PARTITION_COUNT:
        raise RuntimeError("Seven-node source partition count changed.")

    tasks_by_configuration: dict[str, list[object]] = defaultdict(list)

    for task in tasks:
        tasks_by_configuration[str(task.configuration_id)].append(task)

    if len(tasks_by_configuration) != EXPECTED_CONFIGURATION_COUNT:
        raise RuntimeError("Seven-node configuration coverage changed.")

    workspace = (
        root
        / "data"
        / "intermediate"
        / "seven_node_dynamics_screening_analysis_v1"
    )
    global_directory = workspace / "global"
    global_best_path = global_directory / "global_best_survival_plus_one.npy"
    required_flags_path = global_directory / "required_dynamic_signature_flags.npy"
    global_masks_path = global_directory / "global_structural_skyline_masks.npy"
    state_path = workspace / "screening_state.json"
    configuration_summary_path = (
        root
        / "results"
        / "tables"
        / "seven_node_structural_screening_configurations.csv"
    )
    benchmark_table_path = (
        root
        / "results"
        / "tables"
        / "seven_node_dynamics_cost_benchmark.csv"
    )
    global_audit_path = (
        root
        / "results"
        / "logs"
        / "seven_node_dynamics_screening_analysis.json"
    )

    state = _load_or_initialize_state(
        state_path=state_path,
        source_manifest=source_manifest,
        global_best_path=global_best_path,
        required_flags_path=required_flags_path,
    )
    completed_partition_ids = set(
        str(value) for value in state["completed_partition_ids"]
    )
    completed_configuration_ids = set(
        str(value) for value in state["completed_configuration_ids"]
    )
    configuration_rows = [dict(row) for row in state["configuration_rows"]]
    processed_topology_count = int(state["processed_topology_count"])
    global_best = np.load(global_best_path, mmap_mode="r+")
    required_flags = np.load(required_flags_path, mmap_mode="r+")
    completed_partition_count = len(completed_partition_ids)

    for configuration_id in sorted(tasks_by_configuration):
        if configuration_id in completed_configuration_ids:
            continue

        configuration_tasks = sorted(
            tasks_by_configuration[configuration_id],
            key=lambda task: (
                int(task.edge_count),
                int(task.rank_start),
                str(task.partition_id),
            ),
        )
        configuration_best_path = _configuration_best_path(
            workspace,
            configuration_id,
        )

        if configuration_best_path.is_file():
            configuration_best = np.load(
                configuration_best_path,
                mmap_mode="r+",
                allow_pickle=False,
            )

            if configuration_best.shape != (
                EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
                EDGE_COUNT_WIDTH,
            ) or configuration_best.dtype != np.dtype("u1"):
                raise RuntimeError("Configuration screening checkpoint is invalid.")
        else:
            configuration_best_path.parent.mkdir(parents=True, exist_ok=True)
            configuration_best = np.lib.format.open_memmap(
                configuration_best_path,
                mode="w+",
                dtype="u1",
                shape=(
                    EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
                    EDGE_COUNT_WIDTH,
                ),
            )
            configuration_best[:] = 0
            configuration_best.flush()

        configuration_topology_count = 0

        for task in configuration_tasks:
            task_id = str(task.partition_id)
            feature_path = _feature_path(feature_workspace, task)
            feature_audit_path = _feature_audit_path(feature_workspace, task)

            if not feature_path.is_file() or not feature_audit_path.is_file():
                raise FileNotFoundError(
                    f"Compact feature partition is missing: {task_id}"
                )

            audit = json.loads(feature_audit_path.read_text(encoding="utf-8"))
            record_count = int(audit.get("topology_count", -1))

            if record_count < 0 or audit.get("partition_id") != task_id:
                raise RuntimeError(f"Feature partition audit is invalid: {task_id}")
            if audit.get("configuration_id") != configuration_id:
                raise RuntimeError(f"Feature configuration changed: {task_id}")
            if int(audit.get("edge_count", -1)) != int(task.edge_count):
                raise RuntimeError(f"Feature edge count changed: {task_id}")

            configuration_topology_count += record_count

            if _file_sha256(feature_path) != audit.get("feature_records_sha256"):
                raise RuntimeError(f"Feature SHA-256 mismatch: {task_id}")

            if task_id in completed_partition_ids:
                continue

            feature_array = _read_feature_array(feature_path, record_count)
            processed_now = _update_best_tables(
                feature_array=feature_array,
                edge_count=int(task.edge_count),
                raw_signatures=raw_signatures,
                mapping=mapping,
                canonical_signatures=canonical_signatures,
                global_best=global_best,
                configuration_best=configuration_best,
            )
            del feature_array
            global_best.flush()
            configuration_best.flush()
            processed_topology_count += processed_now
            completed_partition_ids.add(task_id)
            completed_partition_count += 1
            state["completed_partition_ids"] = sorted(completed_partition_ids)
            state["processed_topology_count"] = processed_topology_count
            _atomic_write_json(state_path, state)

            if progress_callback is not None:
                progress_callback(
                    DynamicsScreeningProgress(
                        completed_partition_count=completed_partition_count,
                        total_partition_count=len(tasks),
                        processed_topology_count=processed_topology_count,
                        current_configuration_id=configuration_id,
                        elapsed_seconds=perf_counter() - start_time,
                    )
                )

        temporary_mask_path = (
            workspace / "staging" / f"{configuration_id}.skyline_masks.npy"
        )
        configuration_masks, base_summary = compute_structural_skyline_masks(
            configuration_best,
            output_path=temporary_mask_path,
        )
        configuration_survivors = np.asarray(configuration_masks) != 0
        required_flags[configuration_survivors] = 1
        required_flags.flush()
        summary = StructuralSkylineSummary(
            scope_id=configuration_id,
            source_topology_count=configuration_topology_count,
            nonempty_signature_edge_pair_count=(
                base_summary.nonempty_signature_edge_pair_count
            ),
            skyline_pair_count=base_summary.skyline_pair_count,
            surviving_signature_count=base_summary.surviving_signature_count,
            maximum_skyline_width=base_summary.maximum_skyline_width,
        )
        configuration_rows.append(asdict(summary))
        completed_configuration_ids.add(configuration_id)
        state["completed_configuration_ids"] = sorted(
            completed_configuration_ids
        )
        state["configuration_rows"] = configuration_rows
        _atomic_write_json(state_path, state)
        del configuration_masks
        del configuration_best
        temporary_mask_path.unlink(missing_ok=True)
        configuration_best_path.unlink(missing_ok=True)

    if completed_partition_count != EXPECTED_SOURCE_PARTITION_COUNT:
        raise RuntimeError("Structural screening partition coverage is incomplete.")
    if processed_topology_count != EXPECTED_TOPOLOGY_COUNT:
        raise RuntimeError("Structural screening topology coverage is incomplete.")

    global_masks, global_base_summary = compute_structural_skyline_masks(
        global_best,
        output_path=global_masks_path,
    )
    global_survivors = np.asarray(global_masks) != 0
    required_flags[global_survivors] = 1
    required_flags.flush()
    global_best.flush()
    global_summary = StructuralSkylineSummary(
        scope_id="GLOBAL",
        source_topology_count=EXPECTED_TOPOLOGY_COUNT,
        nonempty_signature_edge_pair_count=(
            global_base_summary.nonempty_signature_edge_pair_count
        ),
        skyline_pair_count=global_base_summary.skyline_pair_count,
        surviving_signature_count=global_base_summary.surviving_signature_count,
        maximum_skyline_width=global_base_summary.maximum_skyline_width,
    )
    required_indices = np.flatnonzero(np.asarray(required_flags))
    required_signature_count = int(required_indices.size)

    if required_signature_count <= 0:
        raise RuntimeError("Structural screening retained no dynamics signatures.")

    benchmark_rows = run_dynamics_benchmarks(
        canonical_signatures,
        required_indices,
        required_signature_count=required_signature_count,
        cheap_sample_count=cheap_sample_count,
        strict_sample_count=strict_sample_count,
    )
    strict_rows = [
        row
        for row in benchmark_rows
        if row.benchmark_name == "strict_settling_eps_0_02"
    ]
    best_strict_row = max(
        strict_rows,
        key=lambda row: row.signatures_per_second,
    )
    configuration_rows = sorted(
        configuration_rows,
        key=lambda row: str(row["scope_id"]),
    )
    configuration_skyline_pair_count = sum(
        int(row["skyline_pair_count"]) for row in configuration_rows
    )
    maximum_configuration_skyline_width = max(
        int(row["maximum_skyline_width"]) for row in configuration_rows
    )
    _atomic_write_csv(
        configuration_summary_path,
        fieldnames=list(configuration_rows[0]),
        rows=configuration_rows,
    )
    benchmark_payload = [asdict(row) for row in benchmark_rows]
    _atomic_write_csv(
        benchmark_table_path,
        fieldnames=list(benchmark_payload[0]),
        rows=benchmark_payload,
    )
    elapsed_seconds = perf_counter() - start_time
    summary = DynamicsScreeningSummary(
        screening_version=SEVEN_NODE_DYNAMICS_SCREENING_VERSION,
        topology_count=EXPECTED_TOPOLOGY_COUNT,
        raw_dynamic_signature_count=EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
        canonical_dynamic_signature_count=(
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ),
        source_partition_count=EXPECTED_SOURCE_PARTITION_COUNT,
        configuration_count=EXPECTED_CONFIGURATION_COUNT,
        processed_topology_count=processed_topology_count,
        required_dynamic_signature_count=required_signature_count,
        structurally_screened_signature_count=(
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
            - required_signature_count
        ),
        required_dynamic_signature_ratio=(
            required_signature_count
            / EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ),
        global_nonempty_pair_count=(
            global_summary.nonempty_signature_edge_pair_count
        ),
        global_skyline_pair_count=global_summary.skyline_pair_count,
        configuration_skyline_pair_count=configuration_skyline_pair_count,
        maximum_configuration_skyline_width=(
            maximum_configuration_skyline_width
        ),
        structural_screening_safe_for_global_pareto=True,
        structural_screening_safe_for_configuration_pareto=True,
        structural_screening_safe_for_global_fastest=True,
        structural_screening_safe_for_configuration_fastest=True,
        source_coverage_passed=True,
        structural_screening_complete=True,
        benchmark_complete=True,
        best_strict_benchmark_worker_count=best_strict_row.worker_count,
        best_strict_signatures_per_second=(
            best_strict_row.signatures_per_second
        ),
        projected_required_strict_eps_0_02_hours=(
            best_strict_row.projected_required_signature_hours
        ),
        projected_required_strict_eps_0_02_within_twelve_hours=(
            best_strict_row.projected_required_signature_hours <= 12.0
        ),
        formal_library_materialized=False,
        metrics_complete=False,
        pareto_complete=False,
        elapsed_seconds=elapsed_seconds,
        workspace=str(workspace),
        required_signature_flags_path=str(required_flags_path),
        global_skyline_masks_path=str(global_masks_path),
        global_best_survival_path=str(global_best_path),
        configuration_summary_path=str(configuration_summary_path),
        benchmark_table_path=str(benchmark_table_path),
        global_audit_path=str(global_audit_path),
    )
    payload = asdict(summary)
    payload["source_manifest_sha256"] = source_manifest
    payload["required_signature_flags_sha256"] = _file_sha256(
        required_flags_path
    )
    payload["global_skyline_masks_sha256"] = _file_sha256(global_masks_path)
    payload["global_best_survival_sha256"] = _file_sha256(global_best_path)
    payload["global_structural_summary"] = asdict(global_summary)
    payload["benchmark_rows"] = benchmark_payload
    _atomic_write_json(global_audit_path, payload)
    state["status"] = "complete"
    state["global_audit_path"] = str(global_audit_path)
    _atomic_write_json(state_path, state)
    del global_masks
    del global_best
    del required_flags
    return summary
