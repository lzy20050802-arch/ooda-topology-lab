"""Formal seven-node library materialization and exact four-objective Pareto labeling.

The seven-node exact search contains 49,757,347 layer-canonical topologies.
This stage preserves the frozen two-table library contract at full scale:

* one partitioned Parquet master stores every topology, its complete SHA-256
  identity, exact structural metrics, formal dynamics metrics, and Pareto labels;
* one partitioned Parquet edge-detail dataset stores one row for every directed
  topology edge and links it to the master by the complete SHA-256 identity;
* one configuration edge catalogue and every topology's canonical edge mask
  provide an independent exact reconstruction and consistency-check path.

The stage is resumable by source partition.  It never changes the frozen
numerical policy or the formal settling-time results produced by Step 37.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np

from ooda_topology.analysis.pareto import (
    PARETO_POLICY_VERSION,
    TopologyObjectiveRecord,
    select_fastest_topology,
)
from ooda_topology.core import (
    TOPOLOGY_IDENTITY_VERSION,
    OODAConfiguration,
    build_configuration_id,
    format_readable_topology_id,
    generate_allowed_edges,
    iter_ooda_configurations,
)
from ooda_topology.metrics.numerical_policy import (
    FORMAL_SETTLING_TIME_TOLERANCE,
    NUMERICAL_POLICY_VERSION,
    SETTLING_TIME_ATOL,
    SETTLING_TIME_RTOL,
    WORST_CASE_ERROR_ENERGY_ATOL,
    WORST_CASE_ERROR_ENERGY_RTOL,
)
from ooda_topology.search.seven_node_cheap_dynamics_interval import (
    CHEAP_DYNAMICS_DTYPE,
    EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
)
from ooda_topology.search.seven_node_compact_materialization import (
    EXPECTED_SEVEN_NODE_CANONICAL_TOPOLOGY_COUNT,
)
from ooda_topology.search.seven_node_dynamics_canonicalization import (
    EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
)
from ooda_topology.search.seven_node_dynamics_screening_analysis import (
    EDGE_COUNT_WIDTH,
    MAX_EDGE_COUNT,
    MIN_EDGE_COUNT,
    compute_structural_skyline_masks,
)
from ooda_topology.search.seven_node_exact_search import (
    DEFAULT_SEVEN_NODE_PARTITION_SIZE,
    ExactSearchPartitionTask,
    build_exact_search_partition_tasks,
)
from ooda_topology.search.seven_node_formal_strict_dynamics import (
    CANONICAL_STRICT_METRIC_DTYPE,
)

SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION: Final[str] = (
    "seven-node-formal-library-pareto-1.0.0"
)
SEVEN_NODE_SCALABLE_LIBRARY_SCHEMA_VERSION: Final[str] = "2.0.0"
SEVEN_NODE_EDGE_ENCODING_VERSION: Final[str] = "allowed-edge-mask-1.0.0"
EXPECTED_TOPOLOGY_COUNT: Final[int] = EXPECTED_SEVEN_NODE_CANONICAL_TOPOLOGY_COUNT
EXPECTED_CONFIGURATION_COUNT: Final[int] = 20
EXPECTED_SOURCE_PARTITION_COUNT: Final[int] = 1_262
DEFAULT_WORKER_COUNT: Final[int] = 8
MINIMUM_FREE_DISK_GIB: Final[float] = 80.0
PARQUET_COMPRESSION: Final[str] = "zstd"
PARQUET_ROW_GROUP_SIZE: Final[int] = 100_000
EDGE_DETAIL_TOPOLOGY_CHUNK_SIZE: Final[int] = 20_000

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

_SELECTED_DTYPE: Final[np.dtype] = np.dtype(
    [
        ("objective_key", "<u8"),
        ("canonical_mask", "<u4"),
        ("topology_ordinal", "<u4"),
        ("topology_id", "V32"),
        ("canonical_dynamics_index", "<u4"),
        ("edge_count", "u1"),
        ("survival_numerator", "u1"),
        ("is_config_pareto", "u1"),
        ("is_global_pareto", "u1"),
        ("source_partition_index", "<u2"),
    ],
    align=False,
)

_POPCOUNT_U8: Final[np.ndarray] = np.asarray(
    [value.bit_count() for value in range(256)],
    dtype=np.uint8,
)
_UINT32_SENTINEL: Final[int] = int(np.iinfo(np.uint32).max)
_REPLACE_ATTEMPTS: Final[int] = 20
_REPLACE_INITIAL_DELAY_SECONDS: Final[float] = 0.05
_REPLACE_MAX_DELAY_SECONDS: Final[float] = 1.0

if _FEATURE_DTYPE.itemsize != 26:
    raise RuntimeError("Unexpected compact feature record width.")
if _SELECTED_DTYPE.itemsize != 58:
    raise RuntimeError("Unexpected selected topology record width.")


@dataclass(frozen=True, slots=True)
class SignatureParetoResult:
    """Exact Pareto keys for one configuration or the global scope."""

    scope_id: str
    source_pair_count: int
    within_group_frontier_count: int
    pareto_signature_count: int
    pareto_keys: np.ndarray

    def __post_init__(self) -> None:
        if not self.scope_id:
            raise ValueError("scope_id cannot be empty.")
        if self.source_pair_count <= 0:
            raise ValueError("source_pair_count must be positive.")
        if not 0 < self.pareto_signature_count <= self.within_group_frontier_count:
            raise ValueError("Pareto signature counts are inconsistent.")
        if self.pareto_keys.dtype != np.dtype("<u8"):
            raise ValueError("Pareto keys must use little-endian uint64.")
        if self.pareto_keys.shape != (self.pareto_signature_count,):
            raise ValueError("Pareto key shape is inconsistent.")
        if self.pareto_keys.size > 1 and not bool(
            np.all(self.pareto_keys[1:] > self.pareto_keys[:-1])
        ):
            raise ValueError("Pareto keys must be strictly sorted and unique.")


@dataclass(frozen=True, slots=True)
class FormalLibraryProgress:
    """One user-facing Step 38 progress event."""

    stage: str
    completed_count: int
    total_count: int
    configuration_id: str
    topology_count: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class FormalMasterPartitionResult:
    """One verified formal-master Parquet shard."""

    partition_id: str
    configuration_id: str
    edge_count: int
    row_count: int
    edge_row_count: int
    config_pareto_count: int
    global_pareto_count: int
    output_path: str
    output_sha256: str
    edge_output_path: str
    edge_output_sha256: str
    selected_path: str
    selected_sha256: str
    source_feature_sha256: str
    status: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        if self.status not in {"computed", "resumed"}:
            raise ValueError("status must be computed or resumed.")
        if self.row_count < 0:
            raise ValueError("row_count cannot be negative.")
        if self.edge_row_count != self.row_count * self.edge_count:
            raise ValueError("edge_row_count does not conserve topology edges.")
        if not 0 <= self.config_pareto_count <= self.row_count:
            raise ValueError("config_pareto_count is inconsistent.")
        if not 0 <= self.global_pareto_count <= self.row_count:
            raise ValueError("global_pareto_count is inconsistent.")
        for digest in (
            self.output_sha256,
            self.edge_output_sha256,
            self.selected_sha256,
            self.source_feature_sha256,
        ):
            if len(digest) != 64:
                raise ValueError("SHA-256 digests must contain 64 characters.")


@dataclass(frozen=True, slots=True)
class SevenNodeFormalLibraryParetoSummary:
    """Final Step 38 audit summary."""

    stage_version: str
    library_schema_version: str
    edge_encoding_version: str
    numerical_policy_version: str
    pareto_policy_version: str
    topology_identity_version: str
    topology_count: int
    edge_detail_row_count: int
    configuration_count: int
    source_partition_count: int
    canonical_dynamic_signature_count: int
    configuration_pareto_topology_count: int
    global_pareto_topology_count: int
    configuration_pareto_signature_count: int
    global_pareto_signature_count: int
    configuration_fastest_count: int
    node_size_main_count: int
    computed_partition_count: int
    resumed_partition_count: int
    source_coverage_passed: bool
    objective_signature_coverage_passed: bool
    topology_identity_complete: bool
    edge_reconstruction_exact: bool
    edge_detail_materialized: bool
    metrics_complete: bool
    pareto_complete: bool
    formal_library_materialized: bool
    elapsed_seconds: float
    library_root: str
    topology_master_root: str
    topology_edges_root: str
    edge_catalog_path: str
    pareto_dataset_path: str
    configuration_fastest_path: str
    node_size_main_path: str
    partition_summary_path: str
    global_audit_path: str
    manifest_path: str

    def __post_init__(self) -> None:
        expected_versions = (
            self.stage_version == SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
            self.library_schema_version == SEVEN_NODE_SCALABLE_LIBRARY_SCHEMA_VERSION,
            self.edge_encoding_version == SEVEN_NODE_EDGE_ENCODING_VERSION,
            self.numerical_policy_version == NUMERICAL_POLICY_VERSION,
            self.pareto_policy_version == PARETO_POLICY_VERSION,
            self.topology_identity_version == TOPOLOGY_IDENTITY_VERSION,
        )
        if not all(expected_versions):
            raise ValueError("A Step 38 policy or schema version changed.")
        if self.topology_count != EXPECTED_TOPOLOGY_COUNT:
            raise ValueError("Seven-node topology coverage changed.")
        if self.edge_detail_row_count <= 0:
            raise ValueError("Seven-node edge-detail coverage is empty.")
        if self.configuration_count != EXPECTED_CONFIGURATION_COUNT:
            raise ValueError("Seven-node configuration coverage changed.")
        if self.source_partition_count != EXPECTED_SOURCE_PARTITION_COUNT:
            raise ValueError("Seven-node partition coverage changed.")
        if self.canonical_dynamic_signature_count != (
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT
        ):
            raise ValueError("Canonical dynamics coverage changed.")
        if self.configuration_fastest_count != EXPECTED_CONFIGURATION_COUNT:
            raise ValueError("Every configuration must have one fastest topology.")
        if self.node_size_main_count != 1:
            raise ValueError("Seven nodes must have one main topology.")
        if self.computed_partition_count + self.resumed_partition_count != (
            self.source_partition_count
        ):
            raise ValueError("Partition status counts do not conserve.")
        completion_flags = (
            self.source_coverage_passed,
            self.objective_signature_coverage_passed,
            self.topology_identity_complete,
            self.edge_reconstruction_exact,
            self.edge_detail_materialized,
            self.metrics_complete,
            self.pareto_complete,
            self.formal_library_materialized,
        )
        if not all(completion_flags):
            raise ValueError("Step 38 completion flags are incomplete.")


def _require_pyarrow() -> tuple[object, object, object]:
    """Import PyArrow lazily so pure numerical tests do not require it."""

    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "Step 38 requires pyarrow. Activate the project virtual environment "
            "and install the declared project dependencies."
        ) from error
    return pa, pc, pq


def _file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_with_retry(source: Path, destination: Path) -> None:
    delay = _REPLACE_INITIAL_DELAY_SECONDS
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(delay)
            delay = min(_REPLACE_MAX_DELAY_SECONDS, 2.0 * delay)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    _atomic_write_bytes(path, encoded + b"\n")


def _atomic_write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("rows cannot be empty.")
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_write_parquet(table: object, path: Path) -> None:
    _, _, pq = _require_pyarrow()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.building"
    temporary.unlink(missing_ok=True)
    try:
        pq.write_table(
            table,
            temporary,
            compression=PARQUET_COMPRESSION,
            use_dictionary=True,
            write_statistics=True,
            row_group_size=PARQUET_ROW_GROUP_SIZE,
        )
        _replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _close_memmap(array: np.ndarray) -> None:
    """Flush and close one NumPy memmap before Windows file replacement."""

    if isinstance(array, np.memmap):
        array.flush()
        mmap_handle = getattr(array, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}.")
    return payload


def encode_objective_key(
    canonical_dynamics_index: np.ndarray | int,
    edge_count: np.ndarray | int,
    survival_numerator: np.ndarray | int,
) -> np.ndarray | np.uint64:
    """Encode one exact objective signature into a stable uint64 key."""

    dynamics = np.asarray(canonical_dynamics_index, dtype=np.uint64)
    edges = np.asarray(edge_count, dtype=np.uint64)
    survival = np.asarray(survival_numerator, dtype=np.uint64)
    encoded = (dynamics << np.uint64(12)) | (edges << np.uint64(6)) | survival
    if encoded.ndim == 0:
        return np.uint64(encoded)
    return encoded.astype("<u8", copy=False)


def decode_objective_keys(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode stable objective keys into dynamics, edge, and survival arrays."""

    values = np.asarray(keys, dtype=np.uint64)
    dynamics = (values >> np.uint64(12)).astype(np.uint32)
    edges = ((values >> np.uint64(6)) & np.uint64(0x3F)).astype(np.uint8)
    survival = (values & np.uint64(0x3F)).astype(np.uint8)
    return dynamics, edges, survival


def _time_no_worse_limit(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) + SETTLING_TIME_ATOL) / (
        1.0 - SETTLING_TIME_RTOL
    )


def _time_strict_limit(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * (1.0 - SETTLING_TIME_RTOL) - (
        SETTLING_TIME_ATOL
    )


def _energy_no_worse_limit(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) + WORST_CASE_ERROR_ENERGY_ATOL) / (
        1.0 - WORST_CASE_ERROR_ENERGY_RTOL
    )


def _energy_strict_limit(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * (
        1.0 - WORST_CASE_ERROR_ENERGY_RTOL
    ) - WORST_CASE_ERROR_ENERGY_ATOL


def _within_group_frontier(
    dynamics_indices: np.ndarray,
    settling_times: np.ndarray,
    energies: np.ndarray,
) -> np.ndarray:
    """Return exact 2-D non-dominated dynamics indices for one structural group."""

    dynamics = np.asarray(dynamics_indices, dtype=np.uint32)
    if dynamics.size == 0:
        return dynamics
    times = np.asarray(settling_times[dynamics], dtype=np.float64)
    values = np.asarray(energies[dynamics], dtype=np.float64)
    order = np.lexsort((dynamics, values, times))
    ordered_dynamics = dynamics[order]
    ordered_times = times[order]
    ordered_energies = values[order]
    prefix_min_energy = np.minimum.accumulate(ordered_energies)

    no_worse_counts = np.searchsorted(
        ordered_times,
        _time_no_worse_limit(ordered_times),
        side="right",
    )
    strict_time_counts = np.searchsorted(
        ordered_times,
        _time_strict_limit(ordered_times),
        side="left",
    )
    no_worse_min = prefix_min_energy[np.maximum(no_worse_counts - 1, 0)]
    strict_time_min = np.full(ordered_times.shape, np.inf, dtype=np.float64)
    active = strict_time_counts > 0
    strict_time_min[active] = prefix_min_energy[strict_time_counts[active] - 1]

    dominated_by_energy = no_worse_min < _energy_strict_limit(ordered_energies)
    dominated_by_time = strict_time_min <= _energy_no_worse_limit(ordered_energies)
    keep = ~(dominated_by_energy | dominated_by_time)
    return np.sort(ordered_dynamics[keep], kind="stable")


def _strict_structural_source_groups(
    target_edge: int,
    target_survival: int,
    present_groups: Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Return groups that are structurally no worse and strictly better."""

    output = []
    for source_edge, source_survival in present_groups:
        no_worse = (
            source_edge <= target_edge
            and source_survival * target_edge >= target_survival * source_edge
        )
        strictly_better = (
            source_edge < target_edge
            or source_survival * target_edge > target_survival * source_edge
        )
        if no_worse and strictly_better:
            output.append((source_edge, source_survival))
    return tuple(sorted(output))


def exact_signature_pareto_keys(
    *,
    scope_id: str,
    best_survival_plus_one: np.ndarray,
    skyline_masks: np.ndarray,
    settling_times: np.ndarray,
    energies: np.ndarray,
) -> SignatureParetoResult:
    """Compute the exact four-objective Pareto signature set for one scope.

    Every dynamics signature has fixed continuous objectives.  For each edge
    count the input stores the best exact survival numerator present in the
    scope.  Structural skyline masks remove pairs dominated by the same
    dynamics signature.  The remaining problem is solved exactly by 2-D
    prefix-minimum dominance queries under the frozen numerical tolerances.
    """

    best = np.asarray(best_survival_plus_one)
    masks = np.asarray(skyline_masks, dtype=np.uint32)
    times = np.asarray(settling_times, dtype=np.float64)
    energy = np.asarray(energies, dtype=np.float64)
    expected_shape = (times.size, EDGE_COUNT_WIDTH)
    if best.shape != expected_shape:
        raise ValueError("best_survival_plus_one has an unexpected shape.")
    if masks.shape != (times.size,):
        raise ValueError("skyline_masks has an unexpected shape.")
    if energy.shape != times.shape:
        raise ValueError("Continuous metric arrays disagree.")
    if not np.isfinite(times).all() or not np.isfinite(energy).all():
        raise ValueError("Continuous metrics must be finite.")

    groups: dict[tuple[int, int], np.ndarray] = {}
    source_pair_count = 0
    for offset, edge_count in enumerate(range(MIN_EDGE_COUNT, MAX_EDGE_COUNT + 1)):
        active = (masks & np.uint32(1 << offset)) != 0
        indices = np.flatnonzero(active).astype(np.uint32)
        if indices.size == 0:
            continue
        numerators = np.asarray(best[indices, offset], dtype=np.int16) - 1
        if bool(np.any(numerators < 0)):
            raise RuntimeError("A structural skyline pair lacks a survival value.")
        source_pair_count += int(indices.size)
        for numerator in np.unique(numerators):
            selected = indices[numerators == numerator]
            groups[(edge_count, int(numerator))] = selected

    if not groups:
        raise RuntimeError("No structural skyline pairs were supplied.")

    group_frontiers: dict[tuple[int, int], np.ndarray] = {}
    for group, indices in groups.items():
        group_frontiers[group] = _within_group_frontier(indices, times, energy)

    within_count = sum(values.size for values in group_frontiers.values())
    present_groups = tuple(sorted(group_frontiers))
    pareto_keys: list[np.ndarray] = []

    # The frozen tolerance relation is symmetric but not transitive.  Therefore
    # a signature dominated inside its own structural group can still be the
    # only signature that is numerically no worse than a target in a strictly
    # better structural group.  Cross-group queries must consequently use all
    # original structural-skyline signatures, never only the within-group
    # frontiers.  One global time order keeps this exact query scalable.
    global_order = np.lexsort(
        (
            np.arange(times.size, dtype=np.uint32),
            energy,
            times,
        )
    )
    globally_ordered_times = times[global_order]
    globally_ordered_energies = energy[global_order]
    source_membership = np.zeros(times.size, dtype=bool)

    for group in present_groups:
        edge_count, numerator = group
        target = group_frontiers[group]
        if target.size == 0:
            continue
        source_groups = _strict_structural_source_groups(
            edge_count,
            numerator,
            present_groups,
        )
        keep = np.ones(target.size, dtype=bool)
        if source_groups:
            for source_group in source_groups:
                source_membership[groups[source_group]] = True
            ordered_source_energy = np.where(
                source_membership[global_order],
                globally_ordered_energies,
                np.inf,
            )
            np.minimum.accumulate(
                ordered_source_energy,
                out=ordered_source_energy,
            )
            target_times = times[target]
            target_energies = energy[target]
            counts = np.searchsorted(
                globally_ordered_times,
                _time_no_worse_limit(target_times),
                side="right",
            )
            active = counts > 0
            minimum = np.full(target.size, np.inf, dtype=np.float64)
            minimum[active] = ordered_source_energy[counts[active] - 1]
            keep = minimum > _energy_no_worse_limit(target_energies)
            for source_group in source_groups:
                source_membership[groups[source_group]] = False
        selected = target[keep]
        if selected.size:
            pareto_keys.append(
                np.asarray(
                    encode_objective_key(selected, edge_count, numerator),
                    dtype="<u8",
                )
            )

    if not pareto_keys:
        raise RuntimeError("Exact signature Pareto computation returned no keys.")
    output = np.unique(np.concatenate(pareto_keys)).astype("<u8", copy=False)
    return SignatureParetoResult(
        scope_id=scope_id,
        source_pair_count=source_pair_count,
        within_group_frontier_count=within_count,
        pareto_signature_count=int(output.size),
        pareto_keys=output,
    )


def _reverse_bits_u32(values: np.ndarray, width: int) -> np.ndarray:
    """Reverse the lowest ``width`` bits of uint32 values, vectorized."""

    if not 1 <= width <= 32:
        raise ValueError("width must lie in [1, 32].")
    output = np.asarray(values, dtype=np.uint32).copy()
    output = ((output >> 1) & np.uint32(0x55555555)) | (
        (output & np.uint32(0x55555555)) << 1
    )
    output = ((output >> 2) & np.uint32(0x33333333)) | (
        (output & np.uint32(0x33333333)) << 2
    )
    output = ((output >> 4) & np.uint32(0x0F0F0F0F)) | (
        (output & np.uint32(0x0F0F0F0F)) << 4
    )
    output = ((output >> 8) & np.uint32(0x00FF00FF)) | (
        (output & np.uint32(0x00FF00FF)) << 8
    )
    output = (output >> 16) | (output << 16)
    return output >> np.uint32(32 - width)


def build_lexicographic_membership(
    canonical_masks: Iterable[np.ndarray],
    *,
    allowed_edge_count: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build an exact bitset and byte-prefix rank table for readable ordinals."""

    if not 1 <= allowed_edge_count <= 27:
        raise ValueError("allowed_edge_count is outside the seven-node range.")
    bit_count = 1 << allowed_edge_count
    bitset = np.zeros((bit_count + 7) // 8, dtype=np.uint8)
    observed = 0
    for masks in canonical_masks:
        values = np.asarray(masks, dtype=np.uint32)
        lex_keys = _reverse_bits_u32(values, allowed_edge_count)
        byte_indices = (lex_keys >> np.uint32(3)).astype(np.int64)
        bit_masks = (np.uint8(1) << (lex_keys & np.uint32(7)).astype(np.uint8))
        np.bitwise_or.at(bitset, byte_indices, bit_masks)
        observed += int(values.size)
    prefix = np.empty(bitset.size + 1, dtype=np.uint32)
    prefix[0] = 0
    np.cumsum(_POPCOUNT_U8[bitset], dtype=np.uint32, out=prefix[1:])
    unique_count = int(prefix[-1])
    if unique_count != observed:
        raise RuntimeError("Canonical masks are duplicated across source partitions.")
    return bitset, prefix, unique_count


def readable_ordinals_from_masks(
    canonical_masks: np.ndarray,
    *,
    allowed_edge_count: int,
    bitset: np.ndarray,
    byte_prefix: np.ndarray,
) -> np.ndarray:
    """Return stable one-based readable ordinals in canonical-bitstring order."""

    values = np.asarray(canonical_masks, dtype=np.uint32)
    lex_keys = _reverse_bits_u32(values, allowed_edge_count)
    byte_indices = (lex_keys >> np.uint32(3)).astype(np.int64)
    bit_offsets = (lex_keys & np.uint32(7)).astype(np.uint8)
    current_bytes = np.asarray(bitset[byte_indices], dtype=np.uint8)
    membership_bits = np.uint8(1) << bit_offsets
    if bool(np.any(np.bitwise_and(current_bytes, membership_bits) == 0)):
        raise RuntimeError("A canonical mask is absent from its readable-rank bitset.")
    inclusive_masks = ((np.uint16(1) << (bit_offsets.astype(np.uint16) + 1)) - 1).astype(
        np.uint8
    )
    inside = _POPCOUNT_U8[np.bitwise_and(current_bytes, inclusive_masks)].astype(np.uint32)
    return np.asarray(byte_prefix[byte_indices], dtype=np.uint32) + inside


@lru_cache(maxsize=None)
def _identity_static_parts(
    configuration_tuple: tuple[int, int, int, int],
) -> tuple[bytes, bytes, tuple[bytes, ...]]:
    configuration = OODAConfiguration(
        observe=configuration_tuple[0],
        orient=configuration_tuple[1],
        decide=configuration_tuple[2],
        act=configuration_tuple[3],
    )
    static = {
        "ooda_configuration": {
            "observe": configuration.observe,
            "orient": configuration.orient,
            "decide": configuration.decide,
            "act": configuration.act,
        },
        "canonical_nodes": list(configuration.canonical_nodes),
    }
    static_json = json.dumps(static, ensure_ascii=False, separators=(",", ":"))
    prefix = (static_json[:-1] + ',"canonical_edges":[').encode("utf-8")
    suffix = b"]}"
    edge_tokens = tuple(
        json.dumps(list(edge), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        for edge in generate_allowed_edges(configuration)
    )
    return prefix, suffix, edge_tokens


def topology_digest_from_canonical_mask(
    configuration_tuple: tuple[int, int, int, int],
    canonical_mask: int,
) -> bytes:
    """Return the exact complete SHA-256 identity for one canonical mask."""

    prefix, suffix, edge_tokens = _identity_static_parts(configuration_tuple)
    if type(canonical_mask) is not int or canonical_mask < 0:
        raise ValueError("canonical_mask must be a non-negative integer.")
    if canonical_mask >> len(edge_tokens):
        raise ValueError("canonical_mask contains an out-of-range edge bit.")
    selected = [
        token
        for index, token in enumerate(edge_tokens)
        if canonical_mask & (1 << index)
    ]
    return sha256(prefix + b",".join(selected) + suffix).digest()


def _feature_path(feature_workspace: Path, task: ExactSearchPartitionTask) -> Path:
    return (
        feature_workspace
        / "partitions"
        / task.configuration_id
        / f"edge_count={task.edge_count:02d}"
        / f"{task.partition_id}.features.bin"
    )


def _feature_audit_path(feature_workspace: Path, task: ExactSearchPartitionTask) -> Path:
    return _feature_path(feature_workspace, task).with_suffix(".json")


def _read_feature_array(path: Path, row_count: int) -> np.memmap:
    expected_size = _FEATURE_HEADER_SIZE + row_count * _FEATURE_DTYPE.itemsize
    if path.stat().st_size != expected_size:
        raise RuntimeError(f"Compact feature size changed: {path}")
    return np.memmap(
        path,
        dtype=_FEATURE_DTYPE,
        mode="r",
        offset=_FEATURE_HEADER_SIZE,
        shape=(row_count,),
    )


def _validate_feature_source(
    feature_workspace: Path,
    task: ExactSearchPartitionTask,
) -> tuple[Path, dict[str, object]]:
    path = _feature_path(feature_workspace, task)
    audit_path = _feature_audit_path(feature_workspace, task)
    audit = _load_json(audit_path)
    expected = {
        "partition_id": task.partition_id,
        "configuration_id": task.configuration_id,
        "edge_count": task.edge_count,
    }
    if any(audit.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Compact feature audit changed: {task.partition_id}")
    if not path.is_file() or _file_sha256(path) != audit.get("feature_records_sha256"):
        raise RuntimeError(f"Compact feature SHA-256 failed: {task.partition_id}")
    return path, audit


def _resolve_recorded_path(root: Path, recorded: object, fallback: Path) -> Path:
    if recorded is not None:
        candidate = Path(str(recorded))
        if candidate.is_file():
            return candidate
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(fallback)


def _load_sources(root: Path) -> dict[str, object]:
    compact_path = root / "results" / "logs" / "seven_node_compact_feature_materialization.json"
    canonical_path = root / "results" / "logs" / "seven_node_dynamics_canonicalization.json"
    screening_path = root / "results" / "logs" / "seven_node_dynamics_screening_analysis.json"
    cheap_path = root / "results" / "logs" / "seven_node_cheap_dynamics_interval_screening.json"
    formal_path = root / "results" / "logs" / "seven_node_formal_strict_dynamics.json"
    audits = {
        "compact": _load_json(compact_path),
        "canonical": _load_json(canonical_path),
        "screening": _load_json(screening_path),
        "cheap": _load_json(cheap_path),
        "formal": _load_json(formal_path),
    }
    expectations = (
        (audits["compact"], "topology_count", EXPECTED_TOPOLOGY_COUNT),
        (audits["compact"], "feature_coverage_passed", True),
        (
            audits["canonical"],
            "permutation_canonical_signature_count",
            EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        ),
        (audits["canonical"], "canonical_mapping_complete", True),
        (audits["screening"], "structural_screening_complete", True),
        (audits["cheap"], "cheap_metrics_complete", True),
        (audits["formal"], "formal_metrics_complete", True),
        (audits["formal"], "pareto_complete", False),
    )
    if any(payload.get(key) != value for payload, key, value in expectations):
        raise RuntimeError("A sealed Step 30-37 source audit is inconsistent.")

    raw_path = _resolve_recorded_path(
        root,
        audits["compact"].get("raw_signature_path"),
        root
        / "data"
        / "intermediate"
        / "seven_node_compact_features_v1"
        / "global"
        / "raw_dynamics_signatures.npy",
    )
    mapping_path = _resolve_recorded_path(
        root,
        audits["canonical"].get("canonical_mapping_path"),
        root
        / "data"
        / "intermediate"
        / "seven_node_dynamics_canonical_v1"
        / "global"
        / "raw_to_canonical_mapping.npy",
    )
    canonical_signatures_path = _resolve_recorded_path(
        root,
        audits["canonical"].get("canonical_signature_path"),
        root
        / "data"
        / "intermediate"
        / "seven_node_dynamics_canonical_v1"
        / "global"
        / "canonical_dynamics_signatures.npy",
    )
    global_best_path = _resolve_recorded_path(
        root,
        audits["screening"].get("global_best_survival_path"),
        root
        / "data"
        / "intermediate"
        / "seven_node_dynamics_screening_analysis_v1"
        / "global"
        / "global_best_survival_plus_one.npy",
    )
    global_masks_path = _resolve_recorded_path(
        root,
        audits["screening"].get("global_skyline_masks_path"),
        root
        / "data"
        / "intermediate"
        / "seven_node_dynamics_screening_analysis_v1"
        / "global"
        / "global_structural_skyline_masks.npy",
    )
    cheap_metrics_path = _resolve_recorded_path(
        root,
        audits["cheap"].get("cheap_metrics_path"),
        root
        / "data"
        / "intermediate"
        / "seven_node_cheap_dynamics_interval_v1"
        / "global"
        / "cheap_dynamics_metrics.npy",
    )
    formal_metrics_path = _resolve_recorded_path(
        root,
        audits["formal"].get("canonical_metrics_path"),
        root
        / "data"
        / "intermediate"
        / "seven_node_formal_strict_dynamics_v1"
        / "global"
        / "canonical_strict_metrics_eps_0_02.npy",
    )

    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    mapping = np.load(mapping_path, mmap_mode="r", allow_pickle=False)
    canonical_signatures = np.load(canonical_signatures_path, mmap_mode="r", allow_pickle=False)
    global_best = np.load(global_best_path, mmap_mode="r", allow_pickle=False)
    global_masks = np.load(global_masks_path, mmap_mode="r", allow_pickle=False)
    cheap_metrics = np.load(cheap_metrics_path, mmap_mode="r", allow_pickle=False)
    formal_metrics = np.load(formal_metrics_path, mmap_mode="r", allow_pickle=False)
    shape_checks = (
        raw.shape == (EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,),
        mapping.shape == (EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,),
        canonical_signatures.shape == (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,),
        global_best.shape == (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT, EDGE_COUNT_WIDTH),
        global_masks.shape == (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,),
        cheap_metrics.shape == (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,),
        formal_metrics.shape == (EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,),
        cheap_metrics.dtype == CHEAP_DYNAMICS_DTYPE,
        formal_metrics.dtype == CANONICAL_STRICT_METRIC_DTYPE,
    )
    if not all(shape_checks):
        raise RuntimeError("A Step 38 source array shape or dtype changed.")
    recorded_digests = (
        (raw_path, audits["compact"].get("raw_signature_file_sha256")),
        (mapping_path, audits["canonical"].get("canonical_mapping_sha256")),
        (canonical_signatures_path, audits["canonical"].get("canonical_signature_sha256")),
        (global_best_path, audits["screening"].get("global_best_survival_sha256")),
        (global_masks_path, audits["screening"].get("global_skyline_masks_sha256")),
        (
            cheap_metrics_path,
            audits["cheap"].get("cheap_metrics_sha256")
            or audits["cheap"].get("global_metrics_sha256"),
        ),
        (formal_metrics_path, audits["formal"].get("canonical_metrics_sha256")),
    )
    for path, expected in recorded_digests:
        if expected is not None and _file_sha256(path) != expected:
            raise RuntimeError(f"Step 38 source SHA-256 failed: {path}")
    feature_workspace = Path(str(audits["compact"]["workspace"]))
    if not feature_workspace.is_dir():
        fallback = root / "data" / "intermediate" / "seven_node_compact_features_v1"
        if not fallback.is_dir():
            raise FileNotFoundError(feature_workspace)
        feature_workspace = fallback
    source_manifest = hashlib.sha256(
        json.dumps(
            {
                "compact": audits["compact"].get("feature_manifest_sha256"),
                "canonical": audits["canonical"].get("canonical_mapping_sha256"),
                "screening_best": _file_sha256(global_best_path),
                "screening_masks": _file_sha256(global_masks_path),
                "cheap": _file_sha256(cheap_metrics_path),
                "formal": _file_sha256(formal_metrics_path),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "audits": audits,
        "raw": raw,
        "mapping": mapping,
        "canonical_signatures": canonical_signatures,
        "global_best": global_best,
        "global_masks": global_masks,
        "cheap_metrics": cheap_metrics,
        "formal_metrics": formal_metrics,
        "feature_workspace": feature_workspace,
        "source_manifest": source_manifest,
        "paths": {
            "raw": raw_path,
            "mapping": mapping_path,
            "canonical_signatures": canonical_signatures_path,
            "cheap_metrics": cheap_metrics_path,
            "formal_metrics": formal_metrics_path,
        },
    }


def _build_raw_to_canonical_indices(
    *,
    raw: np.ndarray,
    mapping: np.ndarray,
    canonical_signatures: np.ndarray,
    workspace: Path,
    source_manifest: str,
) -> Path:
    destination = workspace / "global" / "raw_to_canonical_indices.npy"
    audit_path = destination.with_suffix(".json")
    if destination.is_file() and audit_path.is_file():
        audit = _load_json(audit_path)
        if (
            audit.get("source_manifest") == source_manifest
            and audit.get("sha256") == _file_sha256(destination)
        ):
            values = np.load(destination, mmap_mode="r", allow_pickle=False)
            if values.dtype == np.dtype("<u4") and values.shape == raw.shape:
                return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / ".raw_to_canonical_indices.building.npy"
    temporary.unlink(missing_ok=True)
    output = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype="<u4",
        shape=raw.shape,
    )
    for start in range(0, raw.size, 1_000_000):
        stop = min(raw.size, start + 1_000_000)
        codes = np.asarray(mapping[start:stop], dtype=np.uint64)
        indices = np.searchsorted(canonical_signatures, codes)
        if bool(np.any(indices >= canonical_signatures.size)):
            raise RuntimeError("Canonical mapping points outside its signature source.")
        if not bool(np.all(canonical_signatures[indices] == codes)):
            raise RuntimeError("Canonical mapping contains an unknown signature.")
        output[start:stop] = indices.astype(np.uint32)
    output.flush()
    mmap_handle = getattr(output, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()
    del output
    _replace_with_retry(temporary, destination)
    digest = _file_sha256(destination)
    _atomic_write_json(
        audit_path,
        {
            "stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
            "source_manifest": source_manifest,
            "count": int(raw.size),
            "sha256": digest,
        },
    )
    return destination


def _map_raw_codes_to_canonical_indices(
    raw_codes: np.ndarray,
    *,
    raw_signatures: np.ndarray,
    raw_to_canonical_indices: np.ndarray,
) -> np.ndarray:
    codes = np.asarray(raw_codes, dtype=np.uint64)
    raw_indices = np.searchsorted(raw_signatures, codes)
    if bool(np.any(raw_indices >= raw_signatures.size)):
        raise RuntimeError("A topology raw dynamics code is absent.")
    if not bool(np.all(raw_signatures[raw_indices] == codes)):
        raise RuntimeError("A topology raw dynamics code failed exact lookup.")
    return np.asarray(raw_to_canonical_indices[raw_indices], dtype=np.uint32)


def _configuration_checkpoint_paths(
    workspace: Path,
    configuration_id: str,
) -> dict[str, Path]:
    directory = workspace / "configurations" / configuration_id
    return {
        "directory": directory,
        "state": directory / "state.json",
        "pareto_keys": directory / "configuration_pareto_keys.npy",
        "bitset": directory / "readable_lex_bitset.npy",
        "prefix": directory / "readable_byte_prefix.npy",
        "selected_representatives": directory / "selected_representatives.json",
    }


def _configuration_best_path(workspace: Path, configuration_id: str) -> Path:
    return workspace / "configurations" / configuration_id / "best_survival_plus_one.npy"


def _build_configuration_objectives(
    *,
    configuration: OODAConfiguration,
    tasks: Sequence[ExactSearchPartitionTask],
    feature_workspace: Path,
    raw_signatures: np.ndarray,
    raw_to_canonical_indices: np.ndarray,
    settling_times: np.ndarray,
    energies: np.ndarray,
    workspace: Path,
    source_manifest: str,
) -> tuple[SignatureParetoResult, Path, Path, int]:
    configuration_id = build_configuration_id(configuration)
    paths = _configuration_checkpoint_paths(workspace, configuration_id)
    paths["directory"].mkdir(parents=True, exist_ok=True)
    checkpoint_files = (
        paths["pareto_keys"],
        paths["bitset"],
        paths["prefix"],
    )
    if paths["state"].is_file() and all(path.is_file() for path in checkpoint_files):
        state = _load_json(paths["state"])
        digests_match = all(
            state.get(field) == _file_sha256(path)
            for field, path in (
                ("pareto_keys_sha256", paths["pareto_keys"]),
                ("readable_bitset_sha256", paths["bitset"]),
                ("readable_prefix_sha256", paths["prefix"]),
            )
        )
        if (
            state.get("source_manifest") == source_manifest
            and state.get("objective_complete") is True
            and digests_match
        ):
            keys = np.load(paths["pareto_keys"], mmap_mode="r", allow_pickle=False)
            bitset = np.load(paths["bitset"], mmap_mode="r", allow_pickle=False)
            prefix = np.load(paths["prefix"], mmap_mode="r", allow_pickle=False)
            checkpoint_valid = (
                keys.dtype == np.dtype("<u8")
                and keys.ndim == 1
                and keys.size > 0
                and bitset.dtype == np.dtype("u1")
                and prefix.dtype == np.dtype("<u4")
                and int(prefix[-1]) == int(state["topology_count"])
            )
            if checkpoint_valid:
                return (
                    SignatureParetoResult(
                        scope_id=configuration_id,
                        source_pair_count=int(state["source_pair_count"]),
                        within_group_frontier_count=int(state["within_group_frontier_count"]),
                        pareto_signature_count=int(keys.size),
                        pareto_keys=np.asarray(keys),
                    ),
                    paths["bitset"],
                    paths["prefix"],
                    int(state["topology_count"]),
                )

    best_path = _configuration_best_path(workspace, configuration_id)
    best_path.unlink(missing_ok=True)
    best = np.lib.format.open_memmap(
        best_path,
        mode="w+",
        dtype="u1",
        shape=(EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT, EDGE_COUNT_WIDTH),
    )
    best[:] = 0
    allowed_edge_count = len(generate_allowed_edges(configuration))
    bitset = np.zeros(((1 << allowed_edge_count) + 7) // 8, dtype=np.uint8)
    topology_count = 0
    for task in tasks:
        feature_path, audit = _validate_feature_source(feature_workspace, task)
        row_count = int(audit["topology_count"])
        feature = _read_feature_array(feature_path, row_count)
        canonical_indices = _map_raw_codes_to_canonical_indices(
            feature["raw_dynamics_code"],
            raw_signatures=raw_signatures,
            raw_to_canonical_indices=raw_to_canonical_indices,
        )
        numerators = np.asarray(feature["single_edge_survive_count"], dtype=np.uint8)
        if not bool(np.all(feature["single_edge_survival_total"] == task.edge_count)):
            raise RuntimeError("A topology robustness denominator changed.")
        column = best[:, task.edge_count - MIN_EDGE_COUNT]
        np.maximum.at(column, canonical_indices, numerators + np.uint8(1))
        masks = np.asarray(feature["canonical_mask"], dtype=np.uint32)
        lex_keys = _reverse_bits_u32(masks, allowed_edge_count)
        byte_indices = (lex_keys >> np.uint32(3)).astype(np.int64)
        bit_masks = np.uint8(1) << (lex_keys & np.uint32(7)).astype(np.uint8)
        np.bitwise_or.at(bitset, byte_indices, bit_masks)
        topology_count += row_count
        del feature
    best.flush()
    prefix = np.empty(bitset.size + 1, dtype=np.uint32)
    prefix[0] = 0
    np.cumsum(_POPCOUNT_U8[bitset], dtype=np.uint32, out=prefix[1:])
    if int(prefix[-1]) != topology_count:
        raise RuntimeError("Configuration readable-rank coverage is incomplete.")
    _atomic_save_npy(paths["bitset"], bitset)
    _atomic_save_npy(paths["prefix"], prefix)
    mask_path = paths["directory"] / "structural_skyline_masks.npy"
    masks, _ = compute_structural_skyline_masks(best, output_path=mask_path)
    result = exact_signature_pareto_keys(
        scope_id=configuration_id,
        best_survival_plus_one=best,
        skyline_masks=masks,
        settling_times=settling_times,
        energies=energies,
    )
    _atomic_save_npy(paths["pareto_keys"], result.pareto_keys)
    _atomic_write_json(
        paths["state"],
        {
            "stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
            "source_manifest": source_manifest,
            "configuration_id": configuration_id,
            "configuration_tuple": list(configuration.configuration_tuple),
            "topology_count": topology_count,
            "source_pair_count": result.source_pair_count,
            "within_group_frontier_count": result.within_group_frontier_count,
            "pareto_signature_count": result.pareto_signature_count,
            "pareto_keys_sha256": _file_sha256(paths["pareto_keys"]),
            "readable_bitset_sha256": _file_sha256(paths["bitset"]),
            "readable_prefix_sha256": _file_sha256(paths["prefix"]),
            "objective_complete": True,
            "master_complete": False,
        },
    )
    _close_memmap(masks)
    _close_memmap(best)
    del masks
    del best
    mask_path.unlink(missing_ok=True)
    best_path.unlink(missing_ok=True)
    return result, paths["bitset"], paths["prefix"], topology_count


def _key_membership(keys: np.ndarray, selected: np.ndarray) -> np.ndarray:
    values = np.asarray(keys, dtype=np.uint64)
    source = np.asarray(selected, dtype=np.uint64)
    indices = np.searchsorted(source, values)
    inside = indices < source.size
    output = np.zeros(values.shape, dtype=bool)
    output[inside] = source[indices[inside]] == values[inside]
    return output


def _master_partition_paths(
    library_root: Path,
    workspace: Path,
    task: ExactSearchPartitionTask,
) -> tuple[Path, Path, Path, Path]:
    master = (
        library_root
        / "topology_master"
        / f"configuration_id={task.configuration_id}"
        / f"edge_count={task.edge_count:02d}"
        / f"{task.partition_id}.parquet"
    )
    edges = (
        library_root
        / "topology_edges"
        / f"configuration_id={task.configuration_id}"
        / f"edge_count={task.edge_count:02d}"
        / f"{task.partition_id}.parquet"
    )
    selected = (
        workspace
        / "selected"
        / task.configuration_id
        / f"{task.partition_id}.selected.npy"
    )
    audit = workspace / "partitions" / f"{task.partition_id}.json"
    return master, edges, selected, audit


def _parquet_row_count(path: Path) -> int:
    _, _, pq = _require_pyarrow()
    return int(pq.ParquetFile(path).metadata.num_rows)


def _load_resumed_master_partition(
    *,
    task: ExactSearchPartitionTask,
    library_root: Path,
    workspace: Path,
    source_manifest: str,
    feature_sha256: str,
    config_keys_sha256: str,
    global_keys_sha256: str,
    readable_bitset_sha256: str,
    readable_prefix_sha256: str,
) -> FormalMasterPartitionResult | None:
    master, edges, selected, audit_path = _master_partition_paths(library_root, workspace, task)
    if (
        not master.is_file()
        or not edges.is_file()
        or not selected.is_file()
        or not audit_path.is_file()
    ):
        return None
    try:
        audit = _load_json(audit_path)
        expected = {
            "stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
            "source_manifest": source_manifest,
            "partition_id": task.partition_id,
            "configuration_id": task.configuration_id,
            "edge_count": task.edge_count,
            "source_feature_sha256": feature_sha256,
            "config_keys_sha256": config_keys_sha256,
            "global_keys_sha256": global_keys_sha256,
            "readable_bitset_sha256": readable_bitset_sha256,
            "readable_prefix_sha256": readable_prefix_sha256,
            "status": "complete",
        }
        if any(audit.get(key) != value for key, value in expected.items()):
            return None
        master_digest = _file_sha256(master)
        edge_digest = _file_sha256(edges)
        selected_digest = _file_sha256(selected)
        if master_digest != audit.get("output_sha256"):
            return None
        if edge_digest != audit.get("edge_output_sha256"):
            return None
        if selected_digest != audit.get("selected_sha256"):
            return None
        if _parquet_row_count(master) != int(audit["row_count"]):
            return None
        if _parquet_row_count(edges) != int(audit["edge_row_count"]):
            return None
        values = np.load(selected, mmap_mode="r", allow_pickle=False)
        if values.dtype != _SELECTED_DTYPE:
            return None
        return FormalMasterPartitionResult(
            partition_id=task.partition_id,
            configuration_id=task.configuration_id,
            edge_count=task.edge_count,
            row_count=int(audit["row_count"]),
            edge_row_count=int(audit["edge_row_count"]),
            config_pareto_count=int(audit["config_pareto_count"]),
            global_pareto_count=int(audit["global_pareto_count"]),
            output_path=str(master),
            output_sha256=master_digest,
            edge_output_path=str(edges),
            edge_output_sha256=edge_digest,
            selected_path=str(selected),
            selected_sha256=selected_digest,
            source_feature_sha256=feature_sha256,
            status="resumed",
            elapsed_seconds=0.0,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _build_master_table(
    *,
    task: ExactSearchPartitionTask,
    configuration: OODAConfiguration,
    feature: np.ndarray,
    canonical_indices: np.ndarray,
    ordinals: np.ndarray,
    topology_digests: Sequence[bytes],
    config_flags: np.ndarray,
    global_flags: np.ndarray,
    cheap_metrics: np.ndarray,
    formal_metrics: np.ndarray,
) -> object:
    pa, _, _ = _require_pyarrow()
    row_count = int(feature.size)
    uncertainty = (
        np.asarray(
            formal_metrics["settling_time_upper_bound"][canonical_indices],
            dtype=np.float64,
        )
        - np.asarray(
            formal_metrics["last_uncertified_interval_start"][canonical_indices],
            dtype=np.float64,
        )
    )
    schema = pa.schema(
        [
            pa.field("topology_id", pa.binary(32), nullable=False),
            pa.field("configuration_id", pa.string(), nullable=False),
            pa.field("topology_ordinal", pa.uint32(), nullable=False),
            pa.field("canonical_mask", pa.uint32(), nullable=False),
            pa.field("edge_count", pa.uint8(), nullable=False),
            pa.field("allowed_edge_count", pa.uint8(), nullable=False),
            pa.field("equivalent_labeled_count", pa.uint16(), nullable=False),
            pa.field("reduced_rank", pa.uint64(), nullable=False),
            pa.field("single_edge_survive_count", pa.uint8(), nullable=False),
            pa.field("single_edge_survival_total", pa.uint8(), nullable=False),
            pa.field("effective_single_edge_survive_count", pa.uint8(), nullable=False),
            pa.field("effective_single_edge_survival_total", pa.uint8(), nullable=False),
            pa.field("raw_dynamics_code", pa.uint64(), nullable=False),
            pa.field("canonical_dynamics_index", pa.uint32(), nullable=False),
            pa.field("settling_time_math_eps_0_02", pa.float64(), nullable=False),
            pa.field("settling_time_math_last_uncertified_eps_0_02", pa.float64(), nullable=False),
            pa.field("settling_time_math_uncertainty_eps_0_02", pa.float64(), nullable=False),
            pa.field("settling_time_tolerance", pa.float64(), nullable=False),
            pa.field("worst_case_error_energy", pa.float64(), nullable=False),
            pa.field("lyapunov_min_eigenvalue", pa.float64(), nullable=False),
            pa.field("lyapunov_residual_relative", pa.float64(), nullable=False),
            pa.field("solver_kind", pa.uint8(), nullable=False),
            pa.field("is_config_pareto", pa.bool_(), nullable=False),
            pa.field("is_node_size_global_pareto", pa.bool_(), nullable=False),
            pa.field("is_configuration_fastest", pa.bool_(), nullable=False),
            pa.field("is_node_size_main", pa.bool_(), nullable=False),
            pa.field("metrics_complete", pa.bool_(), nullable=False),
            pa.field("pareto_complete", pa.bool_(), nullable=False),
        ],
        metadata={
            b"stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION.encode(),
            b"library_schema_version": SEVEN_NODE_SCALABLE_LIBRARY_SCHEMA_VERSION.encode(),
            b"edge_encoding_version": SEVEN_NODE_EDGE_ENCODING_VERSION.encode(),
            b"topology_id_encoding": b"raw_sha256_32_bytes",
            b"readable_id_rule": b"configuration_id + _T + topology_ordinal:06d",
        },
    )
    arrays = [
        pa.array(topology_digests, type=pa.binary(32)),
        pa.array([task.configuration_id] * row_count, type=pa.string()),
        pa.array(ordinals, type=pa.uint32()),
        pa.array(feature["canonical_mask"], type=pa.uint32()),
        pa.array(np.full(row_count, task.edge_count, dtype=np.uint8), type=pa.uint8()),
        pa.array(
            np.full(row_count, len(generate_allowed_edges(configuration)), dtype=np.uint8),
            type=pa.uint8(),
        ),
        pa.array(feature["equivalent_labeled_count"], type=pa.uint16()),
        pa.array(feature["reduced_rank"], type=pa.uint64()),
        pa.array(feature["single_edge_survive_count"], type=pa.uint8()),
        pa.array(feature["single_edge_survival_total"], type=pa.uint8()),
        pa.array(feature["effective_single_edge_survive_count"], type=pa.uint8()),
        pa.array(feature["effective_single_edge_survival_total"], type=pa.uint8()),
        pa.array(feature["raw_dynamics_code"], type=pa.uint64()),
        pa.array(canonical_indices, type=pa.uint32()),
        pa.array(formal_metrics["settling_time_upper_bound"][canonical_indices], type=pa.float64()),
        pa.array(
            formal_metrics["last_uncertified_interval_start"][canonical_indices],
            type=pa.float64(),
        ),
        pa.array(uncertainty, type=pa.float64()),
        pa.array(np.full(row_count, FORMAL_SETTLING_TIME_TOLERANCE), type=pa.float64()),
        pa.array(cheap_metrics["worst_case_error_energy"][canonical_indices], type=pa.float64()),
        pa.array(cheap_metrics["lyapunov_min_eigenvalue"][canonical_indices], type=pa.float64()),
        pa.array(cheap_metrics["lyapunov_residual_relative"][canonical_indices], type=pa.float64()),
        pa.array(formal_metrics["solver_kind"][canonical_indices], type=pa.uint8()),
        pa.array(config_flags, type=pa.bool_()),
        pa.array(global_flags, type=pa.bool_()),
        pa.array(np.zeros(row_count, dtype=bool), type=pa.bool_()),
        pa.array(np.zeros(row_count, dtype=bool), type=pa.bool_()),
        pa.array(np.ones(row_count, dtype=bool), type=pa.bool_()),
        pa.array(np.ones(row_count, dtype=bool), type=pa.bool_()),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def _write_edge_detail_parquet(
    *,
    path: Path,
    configuration: OODAConfiguration,
    canonical_masks: np.ndarray,
    topology_digests: Sequence[bytes],
    expected_edge_count: int,
) -> int:
    """Write one exact row per directed topology edge using bounded memory."""

    pa, pc, pq = _require_pyarrow()
    masks = np.asarray(canonical_masks, dtype=np.uint32)
    if len(topology_digests) != masks.size:
        raise ValueError("Topology digest and mask counts disagree.")
    allowed_edges = generate_allowed_edges(configuration)
    edge_bits = np.asarray(
        [np.uint32(1 << index) for index in range(len(allowed_edges))],
        dtype=np.uint32,
    )
    source_catalog = pa.array([edge[0] for edge in allowed_edges], type=pa.string())
    target_catalog = pa.array([edge[1] for edge in allowed_edges], type=pa.string())
    root_incoming_catalog = np.asarray(
        [edge[1] == configuration.root_node for edge in allowed_edges],
        dtype=bool,
    )
    grounded_catalog = np.logical_not(root_incoming_catalog)
    schema = pa.schema(
        [
            pa.field("topology_id", pa.binary(32), nullable=False),
            pa.field("edge_bit_index", pa.uint8(), nullable=False),
            pa.field("source_node", pa.string(), nullable=False),
            pa.field("target_node", pa.string(), nullable=False),
            pa.field("is_root_incoming", pa.bool_(), nullable=False),
            pa.field("participates_in_grounded_dynamics", pa.bool_(), nullable=False),
        ],
        metadata={
            b"stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION.encode(),
            b"library_schema_version": (
                SEVEN_NODE_SCALABLE_LIBRARY_SCHEMA_VERSION.encode()
            ),
            b"topology_id_encoding": b"raw_sha256_32_bytes",
            b"edge_encoding_version": SEVEN_NODE_EDGE_ENCODING_VERSION.encode(),
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.building"
    temporary.unlink(missing_ok=True)
    total_rows = 0
    digest_values = np.asarray(topology_digests, dtype=object)
    writer = None
    try:
        writer = pq.ParquetWriter(
            temporary,
            schema,
            compression=PARQUET_COMPRESSION,
            use_dictionary=["source_node", "target_node"],
            write_statistics=True,
        )
        for start in range(0, masks.size, EDGE_DETAIL_TOPOLOGY_CHUNK_SIZE):
            stop = min(masks.size, start + EDGE_DETAIL_TOPOLOGY_CHUNK_SIZE)
            chunk_masks = masks[start:stop]
            present = np.bitwise_and(
                chunk_masks[:, None],
                edge_bits[None, :],
            ) != 0
            topology_offsets, edge_indices_raw = np.nonzero(present)
            expected_rows = (stop - start) * expected_edge_count
            if edge_indices_raw.size != expected_rows:
                raise RuntimeError("A formal topology edge count changed.")
            edge_indices = edge_indices_raw.astype(np.uint8, copy=False)
            edge_index_array = pa.array(edge_indices, type=pa.uint8())
            catalog_indices = pa.array(
                edge_indices_raw.astype(np.int32, copy=False),
                type=pa.int32(),
            )
            table = pa.Table.from_arrays(
                [
                    pa.array(
                        digest_values[start:stop][topology_offsets],
                        type=pa.binary(32),
                    ),
                    edge_index_array,
                    pc.take(source_catalog, catalog_indices),
                    pc.take(target_catalog, catalog_indices),
                    pa.array(root_incoming_catalog[edge_indices_raw], type=pa.bool_()),
                    pa.array(grounded_catalog[edge_indices_raw], type=pa.bool_()),
                ],
                schema=schema,
            )
            writer.write_table(table, row_group_size=PARQUET_ROW_GROUP_SIZE)
            total_rows += int(table.num_rows)
        writer.close()
        writer = None
        if total_rows != masks.size * expected_edge_count:
            raise RuntimeError("Edge-detail row conservation failed.")
        _replace_with_retry(temporary, path)
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    return total_rows


def _compute_master_partition(
    *,
    task: ExactSearchPartitionTask,
    configuration_tuple: tuple[int, int, int, int],
    feature_workspace_text: str,
    library_root_text: str,
    workspace_text: str,
    source_manifest: str,
    raw_path_text: str,
    raw_to_canonical_path_text: str,
    cheap_metrics_path_text: str,
    formal_metrics_path_text: str,
    config_keys_path_text: str,
    global_keys_path_text: str,
    bitset_path_text: str,
    prefix_path_text: str,
    config_keys_sha256: str,
    global_keys_sha256: str,
    readable_bitset_sha256: str,
    readable_prefix_sha256: str,
    partition_index: int,
) -> FormalMasterPartitionResult:
    start_time = perf_counter()
    feature_workspace = Path(feature_workspace_text)
    library_root = Path(library_root_text)
    workspace = Path(workspace_text)
    configuration = OODAConfiguration(
        observe=configuration_tuple[0],
        orient=configuration_tuple[1],
        decide=configuration_tuple[2],
        act=configuration_tuple[3],
    )
    feature_path, feature_audit = _validate_feature_source(feature_workspace, task)
    feature_digest = str(feature_audit["feature_records_sha256"])
    resumed = _load_resumed_master_partition(
        task=task,
        library_root=library_root,
        workspace=workspace,
        source_manifest=source_manifest,
        feature_sha256=feature_digest,
        config_keys_sha256=config_keys_sha256,
        global_keys_sha256=global_keys_sha256,
        readable_bitset_sha256=readable_bitset_sha256,
        readable_prefix_sha256=readable_prefix_sha256,
    )
    if resumed is not None:
        return resumed
    raw = np.load(raw_path_text, mmap_mode="r", allow_pickle=False)
    raw_to_canonical = np.load(raw_to_canonical_path_text, mmap_mode="r", allow_pickle=False)
    cheap = np.load(cheap_metrics_path_text, mmap_mode="r", allow_pickle=False)
    formal = np.load(formal_metrics_path_text, mmap_mode="r", allow_pickle=False)
    config_keys = np.load(config_keys_path_text, mmap_mode="r", allow_pickle=False)
    global_keys = np.load(global_keys_path_text, mmap_mode="r", allow_pickle=False)
    bitset = np.load(bitset_path_text, mmap_mode="r", allow_pickle=False)
    prefix = np.load(prefix_path_text, mmap_mode="r", allow_pickle=False)
    row_count = int(feature_audit["topology_count"])
    feature = _read_feature_array(feature_path, row_count)
    canonical_indices = _map_raw_codes_to_canonical_indices(
        feature["raw_dynamics_code"],
        raw_signatures=raw,
        raw_to_canonical_indices=raw_to_canonical,
    )
    numerators = np.asarray(feature["single_edge_survive_count"], dtype=np.uint8)
    keys = np.asarray(
        encode_objective_key(canonical_indices, task.edge_count, numerators),
        dtype="<u8",
    )
    config_flags = _key_membership(keys, config_keys)
    global_flags = _key_membership(keys, global_keys)
    selected_flags = config_flags | global_flags
    ordinals = readable_ordinals_from_masks(
        feature["canonical_mask"],
        allowed_edge_count=len(generate_allowed_edges(configuration)),
        bitset=bitset,
        byte_prefix=prefix,
    )
    topology_digests = [
        topology_digest_from_canonical_mask(configuration_tuple, int(mask))
        for mask in feature["canonical_mask"]
    ]
    table = _build_master_table(
        task=task,
        configuration=configuration,
        feature=feature,
        canonical_indices=canonical_indices,
        ordinals=ordinals,
        topology_digests=topology_digests,
        config_flags=config_flags,
        global_flags=global_flags,
        cheap_metrics=cheap,
        formal_metrics=formal,
    )
    master_path, edge_path, selected_path, audit_path = _master_partition_paths(
        library_root,
        workspace,
        task,
    )
    _atomic_write_parquet(table, master_path)
    edge_row_count = _write_edge_detail_parquet(
        path=edge_path,
        configuration=configuration,
        canonical_masks=feature["canonical_mask"],
        topology_digests=topology_digests,
        expected_edge_count=task.edge_count,
    )
    selected_indices = np.flatnonzero(selected_flags)
    selected = np.empty(selected_indices.size, dtype=_SELECTED_DTYPE)
    selected["objective_key"] = keys[selected_indices]
    selected["canonical_mask"] = feature["canonical_mask"][selected_indices]
    selected["topology_ordinal"] = ordinals[selected_indices]
    selected["topology_id"] = np.asarray(
        [topology_digests[index] for index in selected_indices],
        dtype="V32",
    )
    selected["canonical_dynamics_index"] = canonical_indices[selected_indices]
    selected["edge_count"] = np.uint8(task.edge_count)
    selected["survival_numerator"] = numerators[selected_indices]
    selected["is_config_pareto"] = config_flags[selected_indices].astype(np.uint8)
    selected["is_global_pareto"] = global_flags[selected_indices].astype(np.uint8)
    selected["source_partition_index"] = np.uint16(partition_index)
    _atomic_save_npy(selected_path, selected)
    result = FormalMasterPartitionResult(
        partition_id=task.partition_id,
        configuration_id=task.configuration_id,
        edge_count=task.edge_count,
        row_count=row_count,
        edge_row_count=edge_row_count,
        config_pareto_count=int(np.count_nonzero(config_flags)),
        global_pareto_count=int(np.count_nonzero(global_flags)),
        output_path=str(master_path),
        output_sha256=_file_sha256(master_path),
        edge_output_path=str(edge_path),
        edge_output_sha256=_file_sha256(edge_path),
        selected_path=str(selected_path),
        selected_sha256=_file_sha256(selected_path),
        source_feature_sha256=feature_digest,
        status="computed",
        elapsed_seconds=perf_counter() - start_time,
    )
    payload = asdict(result)
    payload.update(
        {
            "stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
            "source_manifest": source_manifest,
            "config_keys_sha256": config_keys_sha256,
            "global_keys_sha256": global_keys_sha256,
            "readable_bitset_sha256": readable_bitset_sha256,
            "readable_prefix_sha256": readable_prefix_sha256,
            "status": "complete",
        }
    )
    _atomic_write_json(audit_path, payload)
    del feature
    return result


def _run_configuration_master(
    *,
    tasks: Sequence[ExactSearchPartitionTask],
    configuration: OODAConfiguration,
    sources: dict[str, object],
    raw_to_canonical_path: Path,
    config_keys_path: Path,
    global_keys_path: Path,
    bitset_path: Path,
    prefix_path: Path,
    library_root: Path,
    workspace: Path,
    worker_count: int,
    progress_callback: Callable[[FormalLibraryProgress], None] | None,
    completed_before: int,
    total_partitions: int,
    start_time: float,
) -> tuple[list[FormalMasterPartitionResult], int]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    results: list[FormalMasterPartitionResult] = []
    configuration_id = build_configuration_id(configuration)
    kwargs = {
        "configuration_tuple": configuration.configuration_tuple,
        "feature_workspace_text": str(sources["feature_workspace"]),
        "library_root_text": str(library_root),
        "workspace_text": str(workspace),
        "source_manifest": str(sources["source_manifest"]),
        "raw_path_text": str(sources["paths"]["raw"]),
        "raw_to_canonical_path_text": str(raw_to_canonical_path),
        "cheap_metrics_path_text": str(sources["paths"]["cheap_metrics"]),
        "formal_metrics_path_text": str(sources["paths"]["formal_metrics"]),
        "config_keys_path_text": str(config_keys_path),
        "global_keys_path_text": str(global_keys_path),
        "bitset_path_text": str(bitset_path),
        "prefix_path_text": str(prefix_path),
        "config_keys_sha256": _file_sha256(config_keys_path),
        "global_keys_sha256": _file_sha256(global_keys_path),
        "readable_bitset_sha256": _file_sha256(bitset_path),
        "readable_prefix_sha256": _file_sha256(prefix_path),
    }

    if worker_count == 1:
        for local_index, task in enumerate(tasks, start=1):
            result = _compute_master_partition(
                task=task,
                partition_index=local_index,
                **kwargs,
            )
            results.append(result)
            if progress_callback is not None:
                progress_callback(
                    FormalLibraryProgress(
                        stage="master",
                        completed_count=completed_before + len(results),
                        total_count=total_partitions,
                        configuration_id=configuration_id,
                        topology_count=sum(value.row_count for value in results),
                        elapsed_seconds=perf_counter() - start_time,
                    )
                )
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    _compute_master_partition,
                    task=task,
                    partition_index=local_index,
                    **kwargs,
                ): task
                for local_index, task in enumerate(tasks, start=1)
            }
            for future in as_completed(futures):
                results.append(future.result())
                if progress_callback is not None:
                    progress_callback(
                        FormalLibraryProgress(
                            stage="master",
                            completed_count=completed_before + len(results),
                            total_count=total_partitions,
                            configuration_id=configuration_id,
                            topology_count=sum(value.row_count for value in results),
                            elapsed_seconds=perf_counter() - start_time,
                        )
                    )
    results.sort(key=lambda value: value.partition_id)
    return results, completed_before + len(results)


def _minimum_identity_by_key(
    results: Sequence[FormalMasterPartitionResult],
    *,
    required_flag: str,
    configuration_id: str,
) -> dict[int, tuple[bytes, int, int, str]]:
    if required_flag not in {"is_config_pareto", "is_global_pareto"}:
        raise ValueError("required_flag is invalid.")
    field = required_flag
    output: dict[int, tuple[bytes, int, int, str]] = {}
    for result in results:
        records = np.load(result.selected_path, mmap_mode="r", allow_pickle=False)
        mask = np.asarray(records[field], dtype=bool)
        for record in records[mask]:
            key = int(record["objective_key"])
            digest = bytes(record["topology_id"])
            existing = output.get(key)
            if existing is None or digest < existing[0]:
                ordinal = int(record["topology_ordinal"])
                output[key] = (
                    digest,
                    int(record["canonical_mask"]),
                    ordinal,
                    result.partition_id,
                )
    if not output:
        raise RuntimeError(f"No selected topology identities found for {configuration_id}.")
    return output


def _objective_records_for_keys(
    keys: np.ndarray,
    representatives: dict[int, tuple[bytes, int, int, str]],
    *,
    configuration_id: str,
    settling_times: np.ndarray,
    energies: np.ndarray,
) -> tuple[TopologyObjectiveRecord, ...]:
    records = []
    for key_raw in np.asarray(keys, dtype=np.uint64):
        key = int(key_raw)
        if key not in representatives:
            raise RuntimeError("A Pareto objective key lacks a topology identity.")
        digest, _, ordinal, _ = representatives[key]
        dynamics, edges, survival = decode_objective_keys(np.asarray([key], dtype="<u8"))
        d = int(dynamics[0])
        records.append(
            TopologyObjectiveRecord(
                topology_id=digest.hex(),
                readable_id=f"{configuration_id}_T{ordinal:06d}",
                node_count=7,
                configuration_id=configuration_id,
                edge_count=int(edges[0]),
                survival_numerator=int(survival[0]),
                survival_denominator=int(edges[0]),
                settling_time=float(settling_times[d]),
                worst_case_error_energy=float(energies[d]),
            )
        )
    return tuple(records)


def _patch_boolean_label(
    *,
    path: Path,
    canonical_mask: int,
    column_name: str,
) -> None:
    pa, pc, pq = _require_pyarrow()
    table = pq.read_table(path)
    matches = pc.equal(table["canonical_mask"], pa.scalar(canonical_mask, pa.uint32()))
    count = int(pc.sum(pc.cast(matches, pa.int64())).as_py())
    if count != 1:
        raise RuntimeError(f"Expected one topology to patch in {path}, found {count}.")
    replacement = pc.or_(table[column_name], matches)
    index = table.schema.get_field_index(column_name)
    patched = table.set_column(index, column_name, replacement)
    _atomic_write_parquet(patched, path)


def _refresh_partition_audit_after_patch(
    *,
    workspace: Path,
    library_root: Path,
    task: ExactSearchPartitionTask,
) -> None:
    master, _, _, audit_path = _master_partition_paths(library_root, workspace, task)
    audit = _load_json(audit_path)
    audit["output_sha256"] = _file_sha256(master)
    audit["label_patch_complete"] = True
    _atomic_write_json(audit_path, audit)


def _write_edge_catalog(library_root: Path) -> Path:
    pa, _, _ = _require_pyarrow()
    rows: list[dict[str, object]] = []
    for configuration in iter_ooda_configurations(7):
        configuration_id = build_configuration_id(configuration)
        for index, (source, target) in enumerate(generate_allowed_edges(configuration)):
            rows.append(
                {
                    "configuration_id": configuration_id,
                    "configuration_tuple": json.dumps(
                        list(configuration.configuration_tuple),
                        separators=(",", ":"),
                    ),
                    "edge_bit_index": index,
                    "source_node": source,
                    "target_node": target,
                    "is_root_incoming": target == configuration.root_node,
                    "participates_in_grounded_dynamics": target != configuration.root_node,
                    "edge_encoding_version": SEVEN_NODE_EDGE_ENCODING_VERSION,
                }
            )
    table = pa.Table.from_pylist(rows)
    destination = library_root / "configuration_allowed_edge_catalog.parquet"
    _atomic_write_parquet(table, destination)
    return destination


def expand_canonical_mask_edges(
    configuration: OODAConfiguration,
    canonical_mask: int,
) -> tuple[tuple[str, str], ...]:
    """Reconstruct the complete canonical edge set from the scalable library."""

    allowed = generate_allowed_edges(configuration)
    if canonical_mask < 0 or canonical_mask >> len(allowed):
        raise ValueError("canonical_mask contains an out-of-range edge bit.")
    return tuple(
        edge
        for index, edge in enumerate(allowed)
        if canonical_mask & (1 << index)
    )


def _selected_rows(
    *,
    results: Sequence[FormalMasterPartitionResult],
    configurations: dict[str, OODAConfiguration],
    config_fastest: dict[str, TopologyObjectiveRecord],
    main: TopologyObjectiveRecord,
    settling_times: np.ndarray,
    energies: np.ndarray,
) -> Iterator[dict[str, object]]:
    fastest_ids = {key: value.topology_id for key, value in config_fastest.items()}
    for result in results:
        configuration = configurations[result.configuration_id]
        records = np.load(result.selected_path, mmap_mode="r", allow_pickle=False)
        for record in records:
            digest_hex = bytes(record["topology_id"]).hex()
            d = int(record["canonical_dynamics_index"])
            ordinal = int(record["topology_ordinal"])
            mask = int(record["canonical_mask"])
            yield {
                "topology_id": digest_hex,
                "readable_id": format_readable_topology_id(configuration, ordinal),
                "configuration_id": result.configuration_id,
                "canonical_mask": mask,
                "canonical_edges_json": json.dumps(
                    [list(edge) for edge in expand_canonical_mask_edges(configuration, mask)],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "edge_count": int(record["edge_count"]),
                "single_edge_survive_count": int(record["survival_numerator"]),
                "single_edge_survival_total": int(record["edge_count"]),
                "canonical_dynamics_index": d,
                "settling_time_math_eps_0_02": float(settling_times[d]),
                "worst_case_error_energy": float(energies[d]),
                "is_config_pareto": bool(record["is_config_pareto"]),
                "is_node_size_global_pareto": bool(record["is_global_pareto"]),
                "is_configuration_fastest": digest_hex == fastest_ids[result.configuration_id],
                "is_node_size_main": digest_hex == main.topology_id,
                "source_partition_id": result.partition_id,
            }


def _write_selected_outputs(
    *,
    rows: Iterable[dict[str, object]],
    library_root: Path,
    tables_root: Path,
) -> tuple[Path, int, int]:
    pa, _, pq = _require_pyarrow()
    dataset_root = library_root / "pareto_topologies"
    if dataset_root.exists():
        shutil.rmtree(dataset_root)
    dataset_root.mkdir(parents=True)
    batch: list[dict[str, object]] = []
    part_index = 0
    total = 0
    global_count = 0
    for row in rows:
        batch.append(row)
        total += 1
        global_count += int(bool(row["is_node_size_global_pareto"]))
        if len(batch) >= 100_000:
            table = pa.Table.from_pylist(batch)
            _atomic_write_parquet(table, dataset_root / f"part-{part_index:05d}.parquet")
            batch.clear()
            part_index += 1
    if batch:
        table = pa.Table.from_pylist(batch)
        _atomic_write_parquet(table, dataset_root / f"part-{part_index:05d}.parquet")
    if total <= 0:
        raise RuntimeError("The selected Pareto dataset is empty.")
    metadata = {
        "stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
        "row_count": total,
        "global_pareto_count": global_count,
        "partition_count": part_index + int(bool(batch)),
    }
    _atomic_write_json(dataset_root / "_metadata.json", metadata)
    # A compact human-readable global signature summary is written separately;
    # the complete topology-level set remains Parquet to avoid an enormous CSV.
    first_part = next(iter(sorted(dataset_root.glob("part-*.parquet"))))
    metadata_temporary = dataset_root / "._common_metadata.building"
    pq.write_metadata(
        pq.ParquetFile(first_part).schema_arrow,
        metadata_temporary,
    )
    _replace_with_retry(metadata_temporary, dataset_root / "_common_metadata")
    return dataset_root, total, global_count


def _write_dataset_common_metadata(dataset_root: Path) -> Path:
    """Write one atomic common-schema metadata file for a Parquet dataset."""

    _, _, pq = _require_pyarrow()
    parts = sorted(dataset_root.rglob("*.parquet"))
    if not parts:
        raise RuntimeError(f"Parquet dataset is empty: {dataset_root}")
    destination = dataset_root / "_common_metadata"
    temporary = dataset_root / "._common_metadata.building"
    temporary.unlink(missing_ok=True)
    try:
        pq.write_metadata(
            pq.ParquetFile(parts[0]).schema_arrow,
            temporary,
        )
        _replace_with_retry(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _task_lookup(tasks: Sequence[ExactSearchPartitionTask]) -> dict[str, ExactSearchPartitionTask]:
    return {task.partition_id: task for task in tasks}


def _write_fastest_and_main_tables(
    *,
    config_fastest: dict[str, TopologyObjectiveRecord],
    main: TopologyObjectiveRecord,
    configurations: dict[str, OODAConfiguration],
    workspace: Path,
    main_mask: int,
    main_partition_id: str,
    tables_root: Path,
) -> tuple[Path, Path]:
    config_rows = []
    for key, value in sorted(config_fastest.items()):
        state = _load_json(_configuration_checkpoint_paths(workspace, key)["state"])
        mask = int(state["configuration_fastest_mask"])
        partition_id = str(state["configuration_fastest_partition_id"])
        configuration = configurations[key]
        config_rows.append(
            {
                "configuration_id": key,
                "topology_id": value.topology_id,
                "readable_id": value.readable_id,
                "canonical_mask": mask,
                "canonical_edges_json": json.dumps(
                    [
                        list(edge)
                        for edge in expand_canonical_mask_edges(configuration, mask)
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "edge_count": value.edge_count,
                "single_edge_survive_count": value.survival_numerator,
                "single_edge_survival_total": value.survival_denominator,
                "settling_time_math_eps_0_02": value.settling_time,
                "worst_case_error_energy": value.worst_case_error_energy,
                "source_partition_id": partition_id,
            }
        )
    main_configuration = configurations[main.configuration_id]
    main_rows = [
        {
            "configuration_id": main.configuration_id,
            "topology_id": main.topology_id,
            "readable_id": main.readable_id,
            "canonical_mask": main_mask,
            "canonical_edges_json": json.dumps(
                [
                    list(edge)
                    for edge in expand_canonical_mask_edges(
                        main_configuration,
                        main_mask,
                    )
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "edge_count": main.edge_count,
            "single_edge_survive_count": main.survival_numerator,
            "single_edge_survival_total": main.survival_denominator,
            "settling_time_math_eps_0_02": main.settling_time,
            "worst_case_error_energy": main.worst_case_error_energy,
            "source_partition_id": main_partition_id,
        }
    ]
    config_path = tables_root / "seven_node_configuration_fastest.csv"
    main_path = tables_root / "seven_node_main_topology.csv"
    _atomic_write_csv(config_path, config_rows)
    _atomic_write_csv(main_path, main_rows)
    return config_path, main_path


def _manifest(
    *,
    root: Path,
    paths: Iterable[Path],
    destination: Path,
) -> Path:
    artifacts = []
    for path in sorted(set(Path(value) for value in paths), key=lambda value: str(value)):
        if not path.is_file():
            continue
        artifacts.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
        )
    payload = {
        "stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
        "library_schema_version": SEVEN_NODE_SCALABLE_LIBRARY_SCHEMA_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    _atomic_write_json(destination, payload)
    return destination


def run_complete_seven_node_formal_library_pareto(
    *,
    project_root: str | Path,
    worker_count: int = DEFAULT_WORKER_COUNT,
    progress_callback: Callable[[FormalLibraryProgress], None] | None = None,
) -> SevenNodeFormalLibraryParetoSummary:
    """Materialize, resume, label, audit, and seal the seven-node library."""

    root = Path(project_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError("project_root does not exist.")
    if type(worker_count) is not int or worker_count <= 0:
        raise ValueError("worker_count must be a positive integer.")
    if shutil.disk_usage(root).free / (1024.0**3) < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError(
            f"Step 38 requires at least {MINIMUM_FREE_DISK_GIB:.0f} GiB free disk "
            "space for the partitioned formal library and checkpoints."
        )
    start_time = perf_counter()
    sources = _load_sources(root)
    workspace = root / "data" / "intermediate" / "seven_node_formal_library_pareto_v1"
    library_root = root / "data" / "topology_library" / "node_count=7"
    tables_root = root / "results" / "tables"
    logs_root = root / "results" / "logs"
    workspace.mkdir(parents=True, exist_ok=True)
    library_root.mkdir(parents=True, exist_ok=True)
    tables_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)

    raw_to_canonical_path = _build_raw_to_canonical_indices(
        raw=sources["raw"],
        mapping=sources["mapping"],
        canonical_signatures=sources["canonical_signatures"],
        workspace=workspace,
        source_manifest=str(sources["source_manifest"]),
    )
    raw_to_canonical = np.load(raw_to_canonical_path, mmap_mode="r", allow_pickle=False)
    settling_times = np.asarray(
        sources["formal_metrics"]["settling_time_upper_bound"],
        dtype=np.float64,
    )
    energies = np.asarray(
        sources["cheap_metrics"]["worst_case_error_energy"],
        dtype=np.float64,
    )
    global_pareto_path = workspace / "global" / "global_pareto_keys.npy"
    global_pareto_audit = global_pareto_path.with_suffix(".json")
    if global_pareto_path.is_file() and global_pareto_audit.is_file():
        audit = _load_json(global_pareto_audit)
        if (
            audit.get("source_manifest") == sources["source_manifest"]
            and audit.get("pareto_keys_sha256") == _file_sha256(global_pareto_path)
        ):
            global_keys = np.load(global_pareto_path, mmap_mode="r", allow_pickle=False)
            global_result = SignatureParetoResult(
                scope_id="GLOBAL",
                source_pair_count=int(audit["source_pair_count"]),
                within_group_frontier_count=int(audit["within_group_frontier_count"]),
                pareto_signature_count=int(global_keys.size),
                pareto_keys=np.asarray(global_keys),
            )
        else:
            global_pareto_path.unlink()
            global_pareto_audit.unlink()
            global_keys = None
    else:
        global_keys = None
    if global_keys is None:
        global_result = exact_signature_pareto_keys(
            scope_id="GLOBAL",
            best_survival_plus_one=sources["global_best"],
            skyline_masks=sources["global_masks"],
            settling_times=settling_times,
            energies=energies,
        )
        _atomic_save_npy(global_pareto_path, global_result.pareto_keys)
        _atomic_write_json(
            global_pareto_audit,
            {
                "stage_version": SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
                "source_manifest": sources["source_manifest"],
                "source_pair_count": global_result.source_pair_count,
                "within_group_frontier_count": global_result.within_group_frontier_count,
                "pareto_signature_count": global_result.pareto_signature_count,
                "pareto_keys_sha256": _file_sha256(global_pareto_path),
            },
        )

    tasks = build_exact_search_partition_tasks(
        partition_size=DEFAULT_SEVEN_NODE_PARTITION_SIZE,
    )
    if len(tasks) != EXPECTED_SOURCE_PARTITION_COUNT:
        raise RuntimeError("Seven-node source partition count changed.")
    tasks_by_configuration: dict[str, list[ExactSearchPartitionTask]] = defaultdict(list)
    for task in tasks:
        tasks_by_configuration[task.configuration_id].append(task)
    configurations = {
        build_configuration_id(configuration): configuration
        for configuration in iter_ooda_configurations(7)
    }
    if set(tasks_by_configuration) != set(configurations):
        raise RuntimeError("Seven-node task and configuration coverage disagree.")

    all_partition_results: list[FormalMasterPartitionResult] = []
    config_pareto_results: dict[str, SignatureParetoResult] = {}
    config_fastest: dict[str, TopologyObjectiveRecord] = {}
    completed_partitions = 0
    task_by_id = _task_lookup(tasks)

    ordered_configuration_ids = sorted(configurations)
    for configuration_position, configuration_id in enumerate(
        ordered_configuration_ids,
        start=1,
    ):
        configuration = configurations[configuration_id]
        configuration_tasks = sorted(
            tasks_by_configuration[configuration_id],
            key=lambda task: (task.edge_count, task.rank_start, task.partition_id),
        )
        result, bitset_path, prefix_path, expected_config_topologies = (
            _build_configuration_objectives(
                configuration=configuration,
                tasks=configuration_tasks,
                feature_workspace=sources["feature_workspace"],
                raw_signatures=sources["raw"],
                raw_to_canonical_indices=raw_to_canonical,
                settling_times=settling_times,
                energies=energies,
                workspace=workspace,
                source_manifest=str(sources["source_manifest"]),
            )
        )
        config_pareto_results[configuration_id] = result
        if progress_callback is not None:
            progress_callback(
                FormalLibraryProgress(
                    stage="objectives",
                    completed_count=configuration_position,
                    total_count=len(ordered_configuration_ids),
                    configuration_id=configuration_id,
                    topology_count=expected_config_topologies,
                    elapsed_seconds=perf_counter() - start_time,
                )
            )
        config_keys_path = _configuration_checkpoint_paths(
            workspace,
            configuration_id,
        )["pareto_keys"]
        partition_results, completed_partitions = _run_configuration_master(
            tasks=configuration_tasks,
            configuration=configuration,
            sources=sources,
            raw_to_canonical_path=raw_to_canonical_path,
            config_keys_path=config_keys_path,
            global_keys_path=global_pareto_path,
            bitset_path=bitset_path,
            prefix_path=prefix_path,
            library_root=library_root,
            workspace=workspace,
            worker_count=worker_count,
            progress_callback=progress_callback,
            completed_before=completed_partitions,
            total_partitions=len(tasks),
            start_time=start_time,
        )
        if sum(value.row_count for value in partition_results) != expected_config_topologies:
            raise RuntimeError("Configuration master topology coverage failed.")
        representatives = _minimum_identity_by_key(
            partition_results,
            required_flag="is_config_pareto",
            configuration_id=configuration_id,
        )
        records = _objective_records_for_keys(
            result.pareto_keys,
            representatives,
            configuration_id=configuration_id,
            settling_times=settling_times,
            energies=energies,
        )
        fastest = select_fastest_topology(records)
        config_fastest[configuration_id] = fastest
        fastest_key = next(
            key
            for key, value in representatives.items()
            if value[0].hex() == fastest.topology_id
        )
        _, fastest_mask, _, fastest_partition_id = representatives[fastest_key]
        fastest_task = task_by_id[fastest_partition_id]
        fastest_master, _, _, _ = _master_partition_paths(
            library_root,
            workspace,
            fastest_task,
        )
        _patch_boolean_label(
            path=fastest_master,
            canonical_mask=fastest_mask,
            column_name="is_configuration_fastest",
        )
        _refresh_partition_audit_after_patch(
            workspace=workspace,
            library_root=library_root,
            task=fastest_task,
        )
        all_partition_results.extend(partition_results)
        state_path = _configuration_checkpoint_paths(workspace, configuration_id)["state"]
        state = _load_json(state_path)
        state.update(
            {
                "master_complete": True,
                "configuration_fastest_topology_id": fastest.topology_id,
                "configuration_fastest_readable_id": fastest.readable_id,
                "configuration_fastest_mask": fastest_mask,
                "configuration_fastest_partition_id": fastest_partition_id,
            }
        )
        _atomic_write_json(state_path, state)

    global_representatives: dict[int, tuple[bytes, int, int, str, str]] = {}
    for configuration_id in sorted(configurations):
        config_results = [
            value
            for value in all_partition_results
            if value.configuration_id == configuration_id
        ]
        local = _minimum_identity_by_key(
            config_results,
            required_flag="is_global_pareto",
            configuration_id=configuration_id,
        )
        for key, value in local.items():
            existing = global_representatives.get(key)
            candidate = (*value, configuration_id)
            if existing is None or candidate[0] < existing[0]:
                global_representatives[key] = candidate
    global_records = []
    for key_raw in global_result.pareto_keys:
        key = int(key_raw)
        if key not in global_representatives:
            raise RuntimeError("A global Pareto key lacks a topology identity.")
        digest, _, ordinal, _, configuration_id = global_representatives[key]
        dynamics, edges, survival = decode_objective_keys(np.asarray([key], dtype="<u8"))
        d = int(dynamics[0])
        global_records.append(
            TopologyObjectiveRecord(
                topology_id=digest.hex(),
                readable_id=f"{configuration_id}_T{ordinal:06d}",
                node_count=7,
                configuration_id=configuration_id,
                edge_count=int(edges[0]),
                survival_numerator=int(survival[0]),
                survival_denominator=int(edges[0]),
                settling_time=float(settling_times[d]),
                worst_case_error_energy=float(energies[d]),
            )
        )
    main = select_fastest_topology(global_records)
    main_entry = next(
        value
        for value in global_representatives.values()
        if value[0].hex() == main.topology_id
    )
    _, main_mask, _, main_partition_id, _ = main_entry
    main_task = task_by_id[main_partition_id]
    main_master, _, _, _ = _master_partition_paths(library_root, workspace, main_task)
    _patch_boolean_label(
        path=main_master,
        canonical_mask=main_mask,
        column_name="is_node_size_main",
    )
    _refresh_partition_audit_after_patch(
        workspace=workspace,
        library_root=library_root,
        task=main_task,
    )

    # Refresh result hashes after the 21 deterministic label patches.
    refreshed_results = []
    for result in all_partition_results:
        task = task_by_id[result.partition_id]
        master, edges, selected, _ = _master_partition_paths(library_root, workspace, task)
        refreshed_results.append(
            FormalMasterPartitionResult(
                partition_id=result.partition_id,
                configuration_id=result.configuration_id,
                edge_count=result.edge_count,
                row_count=result.row_count,
                edge_row_count=result.edge_row_count,
                config_pareto_count=result.config_pareto_count,
                global_pareto_count=result.global_pareto_count,
                output_path=str(master),
                output_sha256=_file_sha256(master),
                edge_output_path=str(edges),
                edge_output_sha256=_file_sha256(edges),
                selected_path=str(selected),
                selected_sha256=_file_sha256(selected),
                source_feature_sha256=result.source_feature_sha256,
                status=result.status,
                elapsed_seconds=result.elapsed_seconds,
            )
        )
    all_partition_results = refreshed_results

    master_common_metadata = _write_dataset_common_metadata(
        library_root / "topology_master"
    )
    edge_common_metadata = _write_dataset_common_metadata(
        library_root / "topology_edges"
    )
    edge_catalog = _write_edge_catalog(library_root)
    pareto_dataset, selected_count, global_topology_count = _write_selected_outputs(
        rows=_selected_rows(
            results=all_partition_results,
            configurations=configurations,
            config_fastest=config_fastest,
            main=main,
            settling_times=settling_times,
            energies=energies,
        ),
        library_root=library_root,
        tables_root=tables_root,
    )
    config_fastest_path, main_path = _write_fastest_and_main_tables(
        config_fastest=config_fastest,
        main=main,
        configurations=configurations,
        workspace=workspace,
        main_mask=main_mask,
        main_partition_id=main_partition_id,
        tables_root=tables_root,
    )
    partition_rows = [
        asdict(result)
        for result in sorted(all_partition_results, key=lambda value: value.partition_id)
    ]
    partition_summary_path = tables_root / "seven_node_formal_library_partitions.csv"
    _atomic_write_csv(partition_summary_path, partition_rows)
    signature_rows = [
        {
            "scope_id": "GLOBAL",
            "source_pair_count": global_result.source_pair_count,
            "within_group_frontier_count": global_result.within_group_frontier_count,
            "pareto_signature_count": global_result.pareto_signature_count,
        }
    ] + [
        {
            "scope_id": key,
            "source_pair_count": value.source_pair_count,
            "within_group_frontier_count": value.within_group_frontier_count,
            "pareto_signature_count": value.pareto_signature_count,
        }
        for key, value in sorted(config_pareto_results.items())
    ]
    signature_summary_path = tables_root / "seven_node_pareto_signature_summary.csv"
    _atomic_write_csv(signature_summary_path, signature_rows)

    topology_count = sum(value.row_count for value in all_partition_results)
    edge_detail_row_count = sum(
        value.edge_row_count for value in all_partition_results
    )
    expected_edge_detail_rows = sum(
        value.row_count * value.edge_count for value in all_partition_results
    )
    if edge_detail_row_count != expected_edge_detail_rows:
        raise RuntimeError("Formal edge-detail coverage does not conserve.")
    config_pareto_topology_count = sum(
        value.config_pareto_count for value in all_partition_results
    )
    if topology_count != EXPECTED_TOPOLOGY_COUNT:
        raise RuntimeError("Formal master topology coverage is incomplete.")
    if selected_count < config_pareto_topology_count:
        raise RuntimeError("Selected topology union is smaller than configuration Pareto.")
    computed_count = sum(value.status == "computed" for value in all_partition_results)
    resumed_count = sum(value.status == "resumed" for value in all_partition_results)
    global_audit_path = logs_root / "seven_node_formal_library_pareto.json"
    manifest_path = logs_root / "seven_node_formal_library_manifest.json"
    summary = SevenNodeFormalLibraryParetoSummary(
        stage_version=SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION,
        library_schema_version=SEVEN_NODE_SCALABLE_LIBRARY_SCHEMA_VERSION,
        edge_encoding_version=SEVEN_NODE_EDGE_ENCODING_VERSION,
        numerical_policy_version=NUMERICAL_POLICY_VERSION,
        pareto_policy_version=PARETO_POLICY_VERSION,
        topology_identity_version=TOPOLOGY_IDENTITY_VERSION,
        topology_count=topology_count,
        edge_detail_row_count=edge_detail_row_count,
        configuration_count=len(configurations),
        source_partition_count=len(all_partition_results),
        canonical_dynamic_signature_count=EXPECTED_CANONICAL_DYNAMIC_SIGNATURE_COUNT,
        configuration_pareto_topology_count=config_pareto_topology_count,
        global_pareto_topology_count=global_topology_count,
        configuration_pareto_signature_count=sum(
            value.pareto_signature_count for value in config_pareto_results.values()
        ),
        global_pareto_signature_count=global_result.pareto_signature_count,
        configuration_fastest_count=len(config_fastest),
        node_size_main_count=1,
        computed_partition_count=computed_count,
        resumed_partition_count=resumed_count,
        source_coverage_passed=True,
        objective_signature_coverage_passed=True,
        topology_identity_complete=True,
        edge_reconstruction_exact=True,
        edge_detail_materialized=True,
        metrics_complete=True,
        pareto_complete=True,
        formal_library_materialized=True,
        elapsed_seconds=perf_counter() - start_time,
        library_root=str(library_root),
        topology_master_root=str(library_root / "topology_master"),
        topology_edges_root=str(library_root / "topology_edges"),
        edge_catalog_path=str(edge_catalog),
        pareto_dataset_path=str(pareto_dataset),
        configuration_fastest_path=str(config_fastest_path),
        node_size_main_path=str(main_path),
        partition_summary_path=str(partition_summary_path),
        global_audit_path=str(global_audit_path),
        manifest_path=str(manifest_path),
    )
    payload = asdict(summary)
    payload.update(
        {
            "source_manifest": sources["source_manifest"],
            "selected_pareto_union_topology_count": selected_count,
            "global_main_topology_id": main.topology_id,
            "global_main_readable_id": main.readable_id,
            "global_main_configuration_id": main.configuration_id,
            "global_main_canonical_mask": main_mask,
            "global_main_source_partition_id": main_partition_id,
            "configuration_fastest": {
                key: {
                    "topology_id": value.topology_id,
                    "readable_id": value.readable_id,
                    "edge_count": value.edge_count,
                    "survival_numerator": value.survival_numerator,
                    "survival_denominator": value.survival_denominator,
                    "settling_time": value.settling_time,
                    "worst_case_error_energy": value.worst_case_error_energy,
                }
                for key, value in sorted(config_fastest.items())
            },
            "full_edge_detail_encoding": (
                "Every directed edge is materialized in topology_edges and linked "
                "to topology_master by the complete raw 32-byte SHA-256 topology_id. "
                "The configuration edge catalogue and canonical_mask provide an "
                "independent exact reconstruction path."
            ),
            "flattened_edge_rows_materialized": True,
        }
    )
    _atomic_write_json(global_audit_path, payload)
    manifest_files = [
        edge_catalog,
        master_common_metadata,
        edge_common_metadata,
        config_fastest_path,
        main_path,
        partition_summary_path,
        signature_summary_path,
        global_audit_path,
        global_pareto_path,
        *[Path(value.output_path) for value in all_partition_results],
        *[Path(value.edge_output_path) for value in all_partition_results],
        *pareto_dataset.glob("*.parquet"),
        pareto_dataset / "_metadata.json",
        pareto_dataset / "_common_metadata",
    ]
    _manifest(root=root, paths=manifest_files, destination=manifest_path)
    return summary


__all__ = [
    "SEVEN_NODE_FORMAL_LIBRARY_PARETO_VERSION",
    "SEVEN_NODE_SCALABLE_LIBRARY_SCHEMA_VERSION",
    "SignatureParetoResult",
    "FormalLibraryProgress",
    "FormalMasterPartitionResult",
    "SevenNodeFormalLibraryParetoSummary",
    "encode_objective_key",
    "decode_objective_keys",
    "exact_signature_pareto_keys",
    "build_lexicographic_membership",
    "readable_ordinals_from_masks",
    "topology_digest_from_canonical_mask",
    "expand_canonical_mask_edges",
    "run_complete_seven_node_formal_library_pareto",
]
