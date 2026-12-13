"""Exact seven-node dynamics-signature canonicalization.

This stage reads the exact sorted raw grounded-dynamics signatures produced by
``seven_node_compact_materialization``. Each six-follower directed grounded
Laplacian code is mapped to a deterministic canonical labelled code under all
simultaneous follower row/column permutations.

The fast canonicalizer is exact. It first computes an isomorphism-invariant
stable directed color refinement. Vertices in distinct stable color classes
are assigned deterministic label ranges. It then exhaustively enumerates only
permutations within unresolved color classes and selects the smallest encoded
representative in that invariant label space. Equal outputs are therefore
equivalent to follower-permutation isomorphism; no heuristic graph rejection
is used.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import multiprocessing
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import lru_cache
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np

SEVEN_NODE_DYNAMICS_CANONICALIZATION_VERSION: Final[str] = (
    "seven-node-dynamics-canonicalization-1.0.0"
)
EXPECTED_SEVEN_NODE_TOPOLOGY_COUNT: Final[int] = 49_757_347
EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT: Final[int] = 21_495_310
DEFAULT_DYNAMICS_CANONICALIZATION_WORKERS: Final[int] = 8
DEFAULT_RAW_SIGNATURE_PARTITION_SIZE: Final[int] = 100_000
MINIMUM_FREE_DISK_GIB: Final[float] = 80.0

_CANONICAL_FILE_DTYPE: Final[np.dtype] = np.dtype("<u8")


@dataclass(frozen=True, slots=True)
class DynamicsCanonicalizationTask:
    """One stable contiguous raw-signature index partition."""

    partition_id: str
    index_start: int
    index_end: int
    source_count: int
    partition_index: int
    partition_count: int

    def __post_init__(self) -> None:
        """Validate one stable task."""

        if not self.partition_id:
            raise ValueError("partition_id cannot be empty.")
        if not 0 <= self.index_start < self.index_end <= self.source_count:
            raise ValueError("Raw-signature index interval is invalid.")
        if not 1 <= self.partition_index <= self.partition_count:
            raise ValueError("Partition index is inconsistent.")

    @property
    def item_count(self) -> int:
        """Return the number of raw signatures in this task."""

        return self.index_end - self.index_start


@dataclass(frozen=True, slots=True)
class DynamicsCanonicalizationPartitionResult:
    """Verified result for one canonicalization shard."""

    partition_id: str
    index_start: int
    index_end: int
    raw_signature_count: int
    discrete_refinement_count: int
    ambiguous_refinement_count: int
    permutation_candidate_sum: int
    max_permutation_candidates: int
    output_path: str
    output_sha256: str
    audit_path: str
    status: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate partition accounting."""

        if self.raw_signature_count != self.index_end - self.index_start:
            raise ValueError("Partition raw-signature count does not conserve.")
        if (
            self.discrete_refinement_count
            + self.ambiguous_refinement_count
            != self.raw_signature_count
        ):
            raise ValueError("Refinement counts do not conserve.")
        if self.permutation_candidate_sum < self.raw_signature_count:
            raise ValueError("Permutation candidate count is inconsistent.")
        if not 1 <= self.max_permutation_candidates <= 720:
            raise ValueError("Maximum permutation count is outside [1, 720].")
        if len(self.output_sha256) != 64:
            raise ValueError("Output SHA-256 must have 64 characters.")
        if self.status not in {"computed", "resumed"}:
            raise ValueError("status must be computed or resumed.")
        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class DynamicsCanonicalizationProgress:
    """One parent-process progress event."""

    completed_partition_count: int
    total_partition_count: int
    computed_partition_count: int
    resumed_partition_count: int
    processed_raw_signature_count: int
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate progress accounting."""

        if not 0 < self.completed_partition_count <= self.total_partition_count:
            raise ValueError("Completed partition count is inconsistent.")
        if (
            self.computed_partition_count
            + self.resumed_partition_count
            != self.completed_partition_count
        ):
            raise ValueError("Computed and resumed partition counts do not conserve.")
        if self.processed_raw_signature_count < 0:
            raise ValueError("Processed raw-signature count cannot be negative.")
        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds cannot be negative.")


@dataclass(frozen=True, slots=True)
class DynamicsCanonicalizationSummary:
    """Global exact dynamics-equivalence audit."""

    canonicalization_version: str
    topology_count: int
    raw_dynamic_signature_count: int
    permutation_canonical_signature_count: int
    raw_to_canonical_reuse_count: int
    raw_to_canonical_reuse_ratio: float
    topology_dynamic_reuse_count: int
    topology_dynamic_reuse_ratio: float
    partition_count: int
    computed_partition_count: int
    resumed_partition_count: int
    requested_worker_count: int
    execution_mode: str
    discrete_refinement_count: int
    ambiguous_refinement_count: int
    permutation_candidate_sum: int
    mean_permutation_candidates: float
    max_permutation_candidates: int
    source_coverage_passed: bool
    permutation_canonical_count_complete: bool
    canonical_mapping_complete: bool
    formal_library_materialized: bool
    metrics_complete: bool
    pareto_complete: bool
    elapsed_seconds: float
    workspace: str
    canonical_mapping_path: str
    canonical_signature_path: str
    partition_table_path: str
    global_audit_path: str

    def __post_init__(self) -> None:
        """Validate exact global conservation and stage boundaries."""

        if self.canonicalization_version != (
            SEVEN_NODE_DYNAMICS_CANONICALIZATION_VERSION
        ):
            raise ValueError("Unexpected canonicalization version.")
        if self.topology_count != EXPECTED_SEVEN_NODE_TOPOLOGY_COUNT:
            raise ValueError("Seven-node topology count changed.")
        if self.raw_dynamic_signature_count != (
            EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT
        ):
            raise ValueError("Seven-node raw dynamics count changed.")
        if not 0 < self.permutation_canonical_signature_count <= (
            self.raw_dynamic_signature_count
        ):
            raise ValueError("Canonical dynamics count is inconsistent.")
        if (
            self.permutation_canonical_signature_count
            + self.raw_to_canonical_reuse_count
            != self.raw_dynamic_signature_count
        ):
            raise ValueError("Raw-to-canonical counts do not conserve.")
        if (
            self.permutation_canonical_signature_count
            + self.topology_dynamic_reuse_count
            != self.topology_count
        ):
            raise ValueError("Topology dynamics reuse counts do not conserve.")
        if not 0.0 <= self.raw_to_canonical_reuse_ratio < 1.0:
            raise ValueError("Raw-to-canonical reuse ratio is invalid.")
        if not 0.0 <= self.topology_dynamic_reuse_ratio < 1.0:
            raise ValueError("Topology dynamics reuse ratio is invalid.")
        if (
            self.computed_partition_count
            + self.resumed_partition_count
            != self.partition_count
        ):
            raise ValueError("Partition statuses do not conserve.")
        if (
            self.discrete_refinement_count
            + self.ambiguous_refinement_count
            != self.raw_dynamic_signature_count
        ):
            raise ValueError("Global refinement counts do not conserve.")
        if self.permutation_candidate_sum < self.raw_dynamic_signature_count:
            raise ValueError("Global permutation count is inconsistent.")
        if not 1 <= self.max_permutation_candidates <= 720:
            raise ValueError("Global maximum permutation count is invalid.")
        if self.execution_mode not in {
            "parallel",
            "sequential",
            "resumed_only",
        }:
            raise ValueError("Unexpected execution mode.")
        if not self.source_coverage_passed:
            raise ValueError("Raw source signature coverage is incomplete.")
        if not self.permutation_canonical_count_complete:
            raise ValueError("Permutation-canonical count is incomplete.")
        if not self.canonical_mapping_complete:
            raise ValueError("Raw-to-canonical mapping is incomplete.")
        if self.formal_library_materialized:
            raise ValueError("This stage must not claim formal library output.")
        if self.metrics_complete or self.pareto_complete:
            raise ValueError("This stage must not claim metrics or Pareto completion.")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes atomically with an fsync barrier."""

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

        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    """Write deterministic JSON atomically."""

    data = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    _atomic_write_bytes(path, data)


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


def _remap_source_mask(old_mask: int, permutation: tuple[int, ...]) -> int:
    """Map old follower-source bits into new follower labels."""

    new_mask = 0

    for new_index, old_index in enumerate(permutation):
        if old_mask & (1 << old_index):
            new_mask |= 1 << new_index

    return new_mask


@lru_cache(maxsize=1)
def _all_permutation_source_maps() -> dict[tuple[int, ...], tuple[int, ...]]:
    """Return exact source-bit maps for all 720 follower permutations."""

    return {
        permutation: tuple(
            _remap_source_mask(old_mask, permutation)
            for old_mask in range(64)
        )
        for permutation in itertools.permutations(range(6))
    }


@lru_cache(maxsize=4096)
def _permutation_transforms_for_cells(
    cells: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Return exact transforms allowed by one invariant color partition."""

    transforms: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    source_maps = _all_permutation_source_maps()

    for cell_permutations in itertools.product(
        *(itertools.permutations(cell) for cell in cells)
    ):
        permutation = tuple(
            vertex
            for cell_permutation in cell_permutations
            for vertex in cell_permutation
        )
        transforms.append((permutation, source_maps[permutation]))

    if not transforms:
        raise RuntimeError("Invariant color partition produced no permutation.")

    return tuple(transforms)


def _decode_raw_blocks(raw_code: int) -> tuple[int, ...]:
    """Return six exact seven-bit follower-row blocks."""

    if not 0 <= raw_code < (1 << 42):
        raise ValueError("raw_code exceeds the six-follower range.")

    return tuple((raw_code >> (7 * row)) & 0x7F for row in range(6))


def _stable_color_cells(raw_code: int) -> tuple[tuple[int, ...], ...]:
    """Compute an exact isomorphism-invariant stable directed coloring."""

    blocks = _decode_raw_blocks(raw_code)
    incoming_masks = tuple(block & 0x3F for block in blocks)
    root_inputs = tuple((block >> 6) & 1 for block in blocks)
    outgoing_masks = [0] * 6

    for target, incoming_mask in enumerate(incoming_masks):
        remaining = incoming_mask

        while remaining:
            source_bit = remaining & -remaining
            source = source_bit.bit_length() - 1
            outgoing_masks[source] |= 1 << target
            remaining ^= source_bit

    initial_signatures = tuple(
        (
            root_inputs[vertex],
            incoming_masks[vertex].bit_count() + root_inputs[vertex],
            outgoing_masks[vertex].bit_count(),
            (incoming_masks[vertex] & outgoing_masks[vertex]).bit_count(),
        )
        for vertex in range(6)
    )
    unique_initial = {
        signature: color
        for color, signature in enumerate(sorted(set(initial_signatures)))
    }
    colors = tuple(unique_initial[signature] for signature in initial_signatures)

    while True:
        color_count = max(colors) + 1
        class_masks = [0] * color_count

        for vertex, color in enumerate(colors):
            class_masks[color] |= 1 << vertex

        refined_signatures = tuple(
            (
                colors[vertex],
                tuple(
                    (incoming_masks[vertex] & class_mask).bit_count()
                    for class_mask in class_masks
                ),
                tuple(
                    (outgoing_masks[vertex] & class_mask).bit_count()
                    for class_mask in class_masks
                ),
            )
            for vertex in range(6)
        )
        unique_refined = {
            signature: color
            for color, signature in enumerate(sorted(set(refined_signatures)))
        }
        new_colors = tuple(
            unique_refined[signature] for signature in refined_signatures
        )

        if new_colors == colors:
            break

        colors = new_colors

    return tuple(
        tuple(vertex for vertex, vertex_color in enumerate(colors) if vertex_color == color)
        for color in range(max(colors) + 1)
    )


def _transform_raw_code(
    blocks: tuple[int, ...],
    permutation: tuple[int, ...],
    source_map: tuple[int, ...],
) -> int:
    """Apply one simultaneous follower row/column permutation."""

    candidate = 0

    for new_row, old_row in enumerate(permutation):
        old_block = blocks[old_row]
        new_block = (old_block & 0x40) | source_map[old_block & 0x3F]
        candidate |= new_block << (7 * new_row)

    return candidate


def canonicalize_raw_dynamics_code_exact(raw_code: int) -> tuple[int, int]:
    """Return exact canonical code and tested permutation count.

    This canonical code need not equal the absolute integer minimum over all
    720 labelings. It is instead the minimum inside a deterministic invariant
    stable-color label space. That representation is complete: two raw codes
    produce the same result if and only if their grounded dynamics are related
    by a simultaneous follower permutation.
    """

    blocks = _decode_raw_blocks(raw_code)
    cells = _stable_color_cells(raw_code)
    transforms = _permutation_transforms_for_cells(cells)
    best: int | None = None

    for permutation, source_map in transforms:
        candidate = _transform_raw_code(
            blocks,
            permutation,
            source_map,
        )

        if best is None or candidate < best:
            best = candidate

    if best is None:
        raise RuntimeError("Exact dynamics canonicalization produced no code.")

    return best, len(transforms)


def transform_raw_dynamics_code(
    raw_code: int,
    permutation: tuple[int, ...],
) -> int:
    """Public exact simultaneous permutation helper for tests and diagnostics."""

    if tuple(sorted(permutation)) != tuple(range(6)):
        raise ValueError("permutation must contain follower labels 0 through 5.")

    blocks = _decode_raw_blocks(raw_code)
    source_map = _all_permutation_source_maps()[permutation]
    return _transform_raw_code(blocks, permutation, source_map)


def build_dynamics_canonicalization_tasks(
    *,
    source_count: int = EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
    partition_size: int = DEFAULT_RAW_SIGNATURE_PARTITION_SIZE,
) -> tuple[DynamicsCanonicalizationTask, ...]:
    """Build stable contiguous raw-signature index partitions."""

    if source_count <= 0:
        raise ValueError("source_count must be positive.")
    if partition_size <= 0:
        raise ValueError("partition_size must be positive.")

    partition_count = (source_count + partition_size - 1) // partition_size
    tasks = []

    for zero_based_index, index_start in enumerate(
        range(0, source_count, partition_size)
    ):
        index_end = min(source_count, index_start + partition_size)
        partition_index = zero_based_index + 1
        tasks.append(
            DynamicsCanonicalizationTask(
                partition_id=f"N7_DYNCAN_P{partition_index:06d}",
                index_start=index_start,
                index_end=index_end,
                source_count=source_count,
                partition_index=partition_index,
                partition_count=partition_count,
            )
        )

    if tasks[0].index_start != 0 or tasks[-1].index_end != source_count:
        raise RuntimeError("Canonicalization partition coverage is incomplete.")

    for previous, current in zip(tasks, tasks[1:]):
        if previous.index_end != current.index_start:
            raise RuntimeError("Canonicalization partitions have a gap or overlap.")

    return tuple(tasks)


def _partition_paths(
    workspace: Path,
    task: DynamicsCanonicalizationTask,
) -> tuple[Path, Path]:
    """Return deterministic shard and audit paths."""

    directory = workspace / "partitions"
    return (
        directory / f"{task.partition_id}.canonical.npy",
        directory / f"{task.partition_id}.canonical.json",
    )


def _load_resumed_partition_result(
    task: DynamicsCanonicalizationTask,
    *,
    source_file_sha256: str,
    output_path: Path,
    audit_path: Path,
) -> DynamicsCanonicalizationPartitionResult | None:
    """Load one valid completed canonicalization checkpoint."""

    if not output_path.is_file() or not audit_path.is_file():
        return None

    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        output = np.load(output_path, mmap_mode="r", allow_pickle=False)
        output_digest = _file_sha256(output_path)
        expected = {
            "canonicalization_version": (
                SEVEN_NODE_DYNAMICS_CANONICALIZATION_VERSION
            ),
            "partition_id": task.partition_id,
            "index_start": task.index_start,
            "index_end": task.index_end,
            "source_file_sha256": source_file_sha256,
            "output_sha256": output_digest,
            "status": "complete",
        }

        if any(audit.get(key) != value for key, value in expected.items()):
            return None
        if output.dtype != _CANONICAL_FILE_DTYPE:
            return None
        if output.ndim != 1 or output.shape[0] != task.item_count:
            return None

        result = DynamicsCanonicalizationPartitionResult(
            partition_id=task.partition_id,
            index_start=task.index_start,
            index_end=task.index_end,
            raw_signature_count=task.item_count,
            discrete_refinement_count=int(audit["discrete_refinement_count"]),
            ambiguous_refinement_count=int(audit["ambiguous_refinement_count"]),
            permutation_candidate_sum=int(audit["permutation_candidate_sum"]),
            max_permutation_candidates=int(audit["max_permutation_candidates"]),
            output_path=str(output_path),
            output_sha256=output_digest,
            audit_path=str(audit_path),
            status="resumed",
            elapsed_seconds=0.0,
        )
        del output
        return result
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ):
        return None


def _atomic_save_numpy(path: Path, values: np.ndarray) -> None:
    """Write one NumPy array atomically."""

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
            np.save(temporary_file, values, allow_pickle=False)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run_dynamics_canonicalization_partition(
    task: DynamicsCanonicalizationTask,
    *,
    source_path: Path,
    source_file_sha256: str,
    workspace: Path,
) -> DynamicsCanonicalizationPartitionResult:
    """Run or resume one exact raw-signature canonicalization shard."""

    output_path, audit_path = _partition_paths(workspace, task)
    resumed = _load_resumed_partition_result(
        task,
        source_file_sha256=source_file_sha256,
        output_path=output_path,
        audit_path=audit_path,
    )

    if resumed is not None:
        return resumed

    start_time = perf_counter()
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)

    if source.dtype != _CANONICAL_FILE_DTYPE:
        raise RuntimeError("Raw dynamics signature dtype must be little-endian uint64.")
    if source.ndim != 1 or source.shape[0] != task.source_count:
        raise RuntimeError("Raw dynamics signature source shape changed.")

    output = np.empty(task.item_count, dtype=_CANONICAL_FILE_DTYPE)
    discrete_count = 0
    permutation_candidate_sum = 0
    max_permutation_candidates = 1

    for local_index, source_index in enumerate(
        range(task.index_start, task.index_end)
    ):
        canonical_code, candidate_count = canonicalize_raw_dynamics_code_exact(
            int(source[source_index])
        )
        output[local_index] = canonical_code
        permutation_candidate_sum += candidate_count
        max_permutation_candidates = max(
            max_permutation_candidates,
            candidate_count,
        )
        discrete_count += int(candidate_count == 1)

    del source
    _atomic_save_numpy(output_path, output)
    output_digest = _file_sha256(output_path)
    elapsed_seconds = perf_counter() - start_time
    ambiguous_count = task.item_count - discrete_count
    audit: dict[str, object] = {
        "canonicalization_version": (
            SEVEN_NODE_DYNAMICS_CANONICALIZATION_VERSION
        ),
        "partition_id": task.partition_id,
        "index_start": task.index_start,
        "index_end": task.index_end,
        "raw_signature_count": task.item_count,
        "source_file_sha256": source_file_sha256,
        "discrete_refinement_count": discrete_count,
        "ambiguous_refinement_count": ambiguous_count,
        "permutation_candidate_sum": permutation_candidate_sum,
        "max_permutation_candidates": max_permutation_candidates,
        "output_sha256": output_digest,
        "status": "complete",
        "elapsed_seconds": elapsed_seconds,
    }
    _atomic_write_json(audit_path, audit)

    return DynamicsCanonicalizationPartitionResult(
        partition_id=task.partition_id,
        index_start=task.index_start,
        index_end=task.index_end,
        raw_signature_count=task.item_count,
        discrete_refinement_count=discrete_count,
        ambiguous_refinement_count=ambiguous_count,
        permutation_candidate_sum=permutation_candidate_sum,
        max_permutation_candidates=max_permutation_candidates,
        output_path=str(output_path),
        output_sha256=output_digest,
        audit_path=str(audit_path),
        status="computed",
        elapsed_seconds=elapsed_seconds,
    )


def _partition_worker(
    payload: tuple[
        DynamicsCanonicalizationTask,
        str,
        str,
        str,
    ],
) -> DynamicsCanonicalizationPartitionResult:
    """Process-pool entry point."""

    task, source_path, source_file_sha256, workspace = payload
    return run_dynamics_canonicalization_partition(
        task,
        source_path=Path(source_path),
        source_file_sha256=source_file_sha256,
        workspace=Path(workspace),
    )


def run_dynamics_canonicalization_partitions(
    tasks: Sequence[DynamicsCanonicalizationTask],
    *,
    source_path: Path,
    source_file_sha256: str,
    workspace: Path,
    worker_count: int,
    progress_callback: Callable[[DynamicsCanonicalizationProgress], None] | None = None,
) -> tuple[DynamicsCanonicalizationPartitionResult, ...]:
    """Run all exact canonicalization shards deterministically."""

    if not tasks:
        raise ValueError("At least one canonicalization task is required.")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive.")

    start_time = perf_counter()
    results: list[DynamicsCanonicalizationPartitionResult] = []
    payloads = [
        (
            task,
            str(source_path),
            source_file_sha256,
            str(workspace),
        )
        for task in tasks
    ]

    def record(result: DynamicsCanonicalizationPartitionResult) -> None:
        results.append(result)

        if progress_callback is not None:
            progress_callback(
                DynamicsCanonicalizationProgress(
                    completed_partition_count=len(results),
                    total_partition_count=len(tasks),
                    computed_partition_count=sum(
                        item.status == "computed" for item in results
                    ),
                    resumed_partition_count=sum(
                        item.status == "resumed" for item in results
                    ),
                    processed_raw_signature_count=sum(
                        item.raw_signature_count for item in results
                    ),
                    elapsed_seconds=perf_counter() - start_time,
                )
            )

    if worker_count == 1:
        for payload in payloads:
            record(_partition_worker(payload))
    else:
        context = multiprocessing.get_context("spawn")

        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=context,
        ) as executor:
            futures = {
                executor.submit(_partition_worker, payload): payload[0]
                for payload in payloads
            }

            for future in as_completed(futures):
                record(future.result())

    return tuple(
        sorted(results, key=lambda result: result.index_start)
    )


def _assemble_canonical_mapping(
    results: Sequence[DynamicsCanonicalizationPartitionResult],
    *,
    source_count: int,
    workspace: Path,
) -> tuple[Path, str]:
    """Assemble an exact raw-index-aligned canonical-code array."""

    global_directory = workspace / "global"
    global_directory.mkdir(parents=True, exist_ok=True)
    final_path = global_directory / "permutation_canonical_codes_by_raw.npy"
    temporary_path = global_directory / ".permutation_canonical_codes_by_raw.npy.tmp"

    if temporary_path.exists():
        temporary_path.unlink()

    target: np.memmap | None = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=_CANONICAL_FILE_DTYPE,
        shape=(source_count,),
    )
    cursor = 0

    try:
        for result in results:
            if result.index_start != cursor:
                raise RuntimeError("Canonical shard coverage has a gap or overlap.")

            shard = np.load(
                result.output_path,
                mmap_mode="r",
                allow_pickle=False,
            )
            target[result.index_start : result.index_end] = shard
            cursor = result.index_end
            del shard

        if cursor != source_count:
            raise RuntimeError("Canonical mapping coverage is incomplete.")

        target.flush()
        target = None
        os.replace(temporary_path, final_path)
    finally:
        if target is not None:
            target.flush()
            target = None
        if temporary_path.exists():
            temporary_path.unlink()

    return final_path, _file_sha256(final_path)


def _build_unique_canonical_signature_file(
    mapping_path: Path,
    *,
    workspace: Path,
) -> tuple[Path, int, str]:
    """Build the exact globally unique canonical dynamics signature array."""

    mapping = np.load(mapping_path, mmap_mode="r", allow_pickle=False)
    unique_codes = np.unique(mapping)
    global_directory = workspace / "global"
    final_path = global_directory / "permutation_canonical_signatures.npy"
    _atomic_save_numpy(final_path, unique_codes)
    unique_count = int(unique_codes.shape[0])
    del mapping
    del unique_codes
    return final_path, unique_count, _file_sha256(final_path)


def _partition_table_rows(
    results: Sequence[DynamicsCanonicalizationPartitionResult],
) -> list[dict[str, object]]:
    """Return stable human-readable partition audit rows."""

    return [
        {
            "partition_id": result.partition_id,
            "index_start": result.index_start,
            "index_end": result.index_end,
            "raw_signature_count": result.raw_signature_count,
            "discrete_refinement_count": result.discrete_refinement_count,
            "ambiguous_refinement_count": result.ambiguous_refinement_count,
            "permutation_candidate_sum": result.permutation_candidate_sum,
            "mean_permutation_candidates": (
                result.permutation_candidate_sum / result.raw_signature_count
            ),
            "max_permutation_candidates": result.max_permutation_candidates,
            "status": result.status,
            "elapsed_seconds": result.elapsed_seconds,
            "output_sha256": result.output_sha256,
            "output_path": result.output_path,
        }
        for result in results
    ]


def _validate_source_files(
    project_root: Path,
) -> tuple[Path, dict[str, object], str]:
    """Validate the completed Step 30 source audit and raw signature file."""

    source_audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_compact_feature_materialization.json"
    )

    if not source_audit_path.is_file():
        raise RuntimeError("The completed Step 30 compact-feature audit is missing.")

    source_audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
    expected = {
        "topology_count": EXPECTED_SEVEN_NODE_TOPOLOGY_COUNT,
        "raw_dynamic_signature_count": EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
        "feature_coverage_passed": True,
        "raw_signature_count_complete": True,
        "formal_library_materialized": False,
        "metrics_complete": False,
        "pareto_complete": False,
    }

    if any(source_audit.get(key) != value for key, value in expected.items()):
        raise RuntimeError("The Step 30 source audit is incomplete or inconsistent.")

    source_path = Path(str(source_audit["raw_signature_path"]))

    if not source_path.is_file():
        raise RuntimeError("The exact raw dynamics signature file is missing.")

    source = np.load(source_path, mmap_mode="r", allow_pickle=False)

    if source.dtype != _CANONICAL_FILE_DTYPE:
        raise RuntimeError("Raw dynamics signature dtype changed.")
    if source.ndim != 1 or source.shape[0] != (
        EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT
    ):
        raise RuntimeError("Raw dynamics signature shape changed.")
    if source.shape[0] > 1 and not bool(np.all(source[1:] > source[:-1])):
        raise RuntimeError("Raw dynamics signatures are not strictly sorted and unique.")

    del source
    actual_digest = _file_sha256(source_path)

    if actual_digest != source_audit.get("raw_signature_file_sha256"):
        raise RuntimeError("Raw dynamics signature SHA-256 verification failed.")

    return source_path, source_audit, actual_digest


def run_complete_seven_node_dynamics_canonicalization(
    *,
    project_root: Path,
    worker_count: int = DEFAULT_DYNAMICS_CANONICALIZATION_WORKERS,
    partition_size: int = DEFAULT_RAW_SIGNATURE_PARTITION_SIZE,
    progress_callback: Callable[[DynamicsCanonicalizationProgress], None] | None = None,
) -> DynamicsCanonicalizationSummary:
    """Run, resume, verify, and summarize exact dynamics canonicalization."""

    if not project_root.is_dir():
        raise ValueError("project_root must be an existing directory.")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive.")

    free_gib = (
        os.statvfs(project_root).f_bavail
        * os.statvfs(project_root).f_frsize
        / (1024.0**3)
        if os.name != "nt"
        else None
    )

    if free_gib is not None and free_gib < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError("Insufficient free disk space for canonicalization.")

    source_path, source_audit, source_digest = _validate_source_files(project_root)
    workspace = (
        project_root
        / "data"
        / "intermediate"
        / "seven_node_dynamics_canonical_v1"
    )
    tasks = build_dynamics_canonicalization_tasks(
        source_count=EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
        partition_size=partition_size,
    )
    start_time = perf_counter()
    results = run_dynamics_canonicalization_partitions(
        tasks,
        source_path=source_path,
        source_file_sha256=source_digest,
        workspace=workspace,
        worker_count=worker_count,
        progress_callback=progress_callback,
    )

    if sum(result.raw_signature_count for result in results) != (
        EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT
    ):
        raise RuntimeError("Raw signature canonicalization coverage is incomplete.")

    mapping_path, mapping_digest = _assemble_canonical_mapping(
        results,
        source_count=EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
        workspace=workspace,
    )
    canonical_path, canonical_count, canonical_digest = (
        _build_unique_canonical_signature_file(
            mapping_path,
            workspace=workspace,
        )
    )
    partition_rows = _partition_table_rows(results)
    partition_table_path = (
        project_root
        / "results"
        / "tables"
        / "seven_node_dynamics_canonicalization_partitions.csv"
    )
    _atomic_write_csv(
        partition_table_path,
        list(partition_rows[0]),
        partition_rows,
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
    discrete_count = sum(
        result.discrete_refinement_count for result in results
    )
    ambiguous_count = sum(
        result.ambiguous_refinement_count for result in results
    )
    permutation_sum = sum(
        result.permutation_candidate_sum for result in results
    )
    max_candidates = max(
        result.max_permutation_candidates for result in results
    )
    elapsed_seconds = perf_counter() - start_time
    global_audit_path = (
        project_root
        / "results"
        / "logs"
        / "seven_node_dynamics_canonicalization.json"
    )
    topology_count = int(source_audit["topology_count"])
    summary = DynamicsCanonicalizationSummary(
        canonicalization_version=(
            SEVEN_NODE_DYNAMICS_CANONICALIZATION_VERSION
        ),
        topology_count=topology_count,
        raw_dynamic_signature_count=EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT,
        permutation_canonical_signature_count=canonical_count,
        raw_to_canonical_reuse_count=(
            EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT - canonical_count
        ),
        raw_to_canonical_reuse_ratio=(
            (EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT - canonical_count)
            / EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT
        ),
        topology_dynamic_reuse_count=topology_count - canonical_count,
        topology_dynamic_reuse_ratio=(
            (topology_count - canonical_count) / topology_count
        ),
        partition_count=len(results),
        computed_partition_count=int(computed_count),
        resumed_partition_count=int(resumed_count),
        requested_worker_count=worker_count,
        execution_mode=execution_mode,
        discrete_refinement_count=discrete_count,
        ambiguous_refinement_count=ambiguous_count,
        permutation_candidate_sum=permutation_sum,
        mean_permutation_candidates=(
            permutation_sum / EXPECTED_RAW_DYNAMIC_SIGNATURE_COUNT
        ),
        max_permutation_candidates=max_candidates,
        source_coverage_passed=True,
        permutation_canonical_count_complete=True,
        canonical_mapping_complete=True,
        formal_library_materialized=False,
        metrics_complete=False,
        pareto_complete=False,
        elapsed_seconds=elapsed_seconds,
        workspace=str(workspace),
        canonical_mapping_path=str(mapping_path),
        canonical_signature_path=str(canonical_path),
        partition_table_path=str(partition_table_path),
        global_audit_path=str(global_audit_path),
    )
    payload = asdict(summary)
    payload["source_raw_signature_path"] = str(source_path)
    payload["source_raw_signature_sha256"] = source_digest
    payload["canonical_mapping_sha256"] = mapping_digest
    payload["canonical_signature_sha256"] = canonical_digest
    payload["partition_manifest_sha256"] = hashlib.sha256(
        json.dumps(
            [
                {
                    "partition_id": result.partition_id,
                    "output_sha256": result.output_sha256,
                }
                for result in results
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    _atomic_write_json(global_audit_path, payload)
    return summary


def iter_canonicalization_shard_codes(path: Path) -> Iterator[int]:
    """Stream one validated NumPy canonical-code shard."""

    values = np.load(path, mmap_mode="r", allow_pickle=False)

    if values.dtype != _CANONICAL_FILE_DTYPE or values.ndim != 1:
        raise ValueError("Canonicalization shard has an unexpected format.")

    for value in values:
        yield int(value)

    del values
