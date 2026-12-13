"""Deterministic Step 53 Phase-B eight-node candidate-cohort construction.

Phase B consumes the leakage-safe protocol sealed in Step 53 Phase A and the
exact direct-performance-core prefix sealed by Step 52 through 15 edges.  It
constructs a bounded, auditable candidate cohort without reading or computing
any eight-node formal objective label (R1, strict T_0.02^math, J_wc, Pareto, or
best-topology labels).

The selection is deliberately two-stage:

1. every exact source core is scanned using only exact edge count and root
   out-degree; deterministic order-independent sketches are retained inside
   each edge-count/root-broadcast tier;
2. exact root-distance features are evaluated on the sketches, followed by
   small 7x7 grounded-Laplacian diagnostics on a bounded structural pool.

No tuned weighted composite score is used.  The final cohort preserves each
observed structural stratum and uses the frozen Step-50 screening roles only as
within-stratum selectors.  Cohort membership is frozen by the SHA-256 of a
sorted uint64 NPY vector of canonical performance-core codes.  Floating-point
feature diagnostics are not part of the membership identity.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, Iterator, Mapping, Sequence

import numpy as np

from ooda_topology.property_discovery.pipeline_utils import (
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    validate_artifact_manifest,
)
from ooda_topology.search.eight_node_candidate_protocol import (
    FAST_SCREENING_FEATURES,
    FORMAL_CERTIFICATE_DIAGNOSTICS,
    PRESELECTION_FORBIDDEN_LABELS,
    PRIMARY_CONSTRUCTION_CONTROLS,
    STEP52_EDGE15_FRONTIER_SHA256,
    STEP53_EXACT_PREFIX_COUNTS,
    STEP53_EXACT_PREFIX_TOTAL,
    STEP53_PROTOCOL_VERSION,
    EightNodeCandidateProtocol,
    verify_project_inputs as verify_phase_a_inherited_inputs,
)
from ooda_topology.search.performance_core_augmentation import (
    ExactPerformanceCoreAugmentor,
    reconstruct_configurations_exact,
)
from ooda_topology.search.performance_core_factorization import (
    follower_scc_count,
    universal_core_edges,
)


STEP53_PHASE_B_VERSION: Final[str] = "eight-node-candidate-cohort-1.0.0"
FOLLOWER_COUNT: Final[int] = 7
SOURCE_EDGE_MIN: Final[int] = 7
SOURCE_EDGE_MAX: Final[int] = 15
ROOT_EDGE_MASK: Final[int] = (1 << FOLLOWER_COUNT) - 1
SOURCE_BLOCK_SIZE: Final[int] = 1_048_576
MINHASH_PER_EDGE_ROOT_TIER: Final[int] = 2_048
EXTREME_CODE_PER_EDGE_ROOT_TIER: Final[int] = 256
STRUCTURAL_POOL_PER_STRATUM: Final[int] = 48
FINAL_CANDIDATES_PER_STRATUM: Final[int] = 12
MINHASH_SALT_BASE: Final[int] = 0x53B8A8E7D15EA5E1

PHASE_A_PROTOCOL_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_candidate_protocol.json"
)
PHASE_A_AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_candidate_protocol_audit.json"
)
PHASE_A_MANIFEST_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_candidate_protocol_manifest.json"
)
PHASE_A_SOURCE_LAYERS_RELATIVE_PATH: Final[str] = (
    "results/tables/step53_eight_node_candidate_source_layers.csv"
)

EDGE_FRONTIER_AUDIT_SPECS: Final[dict[int, tuple[str, str]]] = {
    10: (
        "results/logs/step52_phase_e_v1_1_frontier_pilot_audit.json",
        "exact_parent_frontier",
    ),
    11: (
        "results/logs/step52_phase_e_v1_2_edge11_expansion_audit.json",
        "exact_edge11_expansion",
    ),
    12: (
        "results/logs/step52_phase_e_v1_3_edge12_expansion_audit.json",
        "exact_edge12_expansion",
    ),
    13: (
        "results/logs/step52_phase_e_v1_4_edge13_expansion_audit.json",
        "exact_edge13_expansion",
    ),
    14: (
        "results/logs/step52_phase_e_v1_5_edge14_expansion_audit.json",
        "exact_edge14_expansion",
    ),
    15: (
        "results/logs/step52_phase_e_v1_6_edge15_expansion_audit.json",
        "exact_edge15_expansion",
    ),
}

EDGE_FRONTIER_MANIFEST_PATHS: Final[dict[int, str]] = {
    10: "results/logs/step52_phase_e_v1_1_frontier_pilot_manifest.json",
    11: "results/logs/step52_phase_e_v1_2_edge11_expansion_manifest.json",
    12: "results/logs/step52_phase_e_v1_3_edge12_expansion_manifest.json",
    13: "results/logs/step52_phase_e_v1_4_edge13_expansion_manifest.json",
    14: "results/logs/step52_phase_e_v1_5_edge14_expansion_manifest.json",
    15: "results/logs/step52_phase_e_v1_6_edge15_expansion_manifest.json",
}

EXPECTED_SOURCE_COUNTS: Final[dict[int, int]] = dict(STEP53_EXACT_PREFIX_COUNTS)

_CANDIDATE_COLUMNS: Final[tuple[str, ...]] = (
    "candidate_id",
    "canonical_core_code",
    "canonical_core_code_hex",
    "core_edge_count",
    "root_outgoing_edge_count",
    "root_outgoing_edge_share",
    "follower_to_follower_edge_count",
    "grounded_offdiagonal_frobenius_per_sqrt_follower",
    "follower_out_degree_mean",
    "root_distance_max",
    "root_distance_mean",
    "grounded_inverse_frobenius_per_sqrt_follower",
    "grounded_condition_number_2",
    "grounded_symmetric_part_eigen_min",
    "grounded_singular_min",
    "grounded_inverse_norm_2",
    "symmetric_part_positive",
    "follower_scc_count",
    "admissible_configuration_count",
    "canonical_configuration_tuple",
    "admissible_configuration_tuples_json",
    "structural_stratum",
    "selection_tags",
    "deterministic_hash_hex",
)


@dataclass(frozen=True, slots=True)
class RootDistanceProfile:
    maximum: int
    mean: float
    total: int


@dataclass(frozen=True, slots=True)
class MatrixScreenFeatures:
    inverse_frobenius_per_sqrt_follower: float
    condition_number_2: float
    symmetric_part_eigen_min: float
    singular_min: float
    inverse_norm_2: float


@dataclass(frozen=True, slots=True)
class SketchRecord:
    code: int
    edge_count: int
    root_outgoing_count: int
    deterministic_hash: int


@dataclass(frozen=True, slots=True)
class StructuralRecord:
    code: int
    edge_count: int
    root_outgoing_count: int
    deterministic_hash: int
    root_distance_max: int
    root_distance_mean: float

    @property
    def stratum(self) -> tuple[int, int, int]:
        return (
            self.edge_count,
            self.root_outgoing_count,
            self.root_distance_max,
        )


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    code: int
    edge_count: int
    root_outgoing_count: int
    deterministic_hash: int
    root_distance_max: int
    root_distance_mean: float
    matrix: MatrixScreenFeatures
    selection_tags: tuple[str, ...]

    @property
    def stratum(self) -> tuple[int, int, int]:
        return (
            self.edge_count,
            self.root_outgoing_count,
            self.root_distance_max,
        )


@dataclass(frozen=True, slots=True)
class SourceLayer:
    edge_count: int
    direct_core_count: int
    source_kind: str
    frontier_path: str | None
    frontier_sha256: str


@dataclass(frozen=True, slots=True)
class CandidateBuildResult:
    scanned_source_core_count: int
    computed_sketch_layer_count: int
    resumed_sketch_layer_count: int
    deterministic_sketch_count: int
    structural_pool_count: int
    candidate_count: int
    structural_stratum_count: int
    candidate_core_codes_sha256: str
    candidate_table_sha256: str


_ROOT_POPCOUNT_LUT = np.array([int(value).bit_count() for value in range(128)], dtype=np.uint8)
_POPCOUNT8_LUT = tuple(int(value).bit_count() for value in range(256))


def _build_follower_outgoing_luts() -> tuple[tuple[int, ...], ...]:
    catalog = universal_core_edges(FOLLOWER_COUNT)
    result: list[tuple[int, ...]] = []
    for source in range(1, FOLLOWER_COUNT + 1):
        edge_indices = [
            index for index, edge in enumerate(catalog) if edge[0] == source
        ]
        if len(edge_indices) != FOLLOWER_COUNT - 1:
            raise RuntimeError("Unexpected follower edge catalogue width.")
        start = edge_indices[0]
        if edge_indices != list(range(start, start + FOLLOWER_COUNT - 1)):
            raise RuntimeError("Follower edge catalogue is no longer contiguous.")
        target_by_local_index = [catalog[index][1] for index in edge_indices]
        lut: list[int] = []
        for packed in range(1 << (FOLLOWER_COUNT - 1)):
            mask = 0
            for local_index, target in enumerate(target_by_local_index):
                if packed & (1 << local_index):
                    mask |= 1 << target
            lut.append(mask)
        result.append(tuple(lut))
    return tuple(result)


_FOLLOWER_OUTGOING_LUTS = _build_follower_outgoing_luts()


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def _atomic_save_uint64(path: Path, values: np.ndarray) -> str:
    array = np.asarray(values, dtype=np.uint64)
    if array.ndim != 1:
        raise ValueError("Only one-dimensional uint64 arrays may be frozen.")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def _atomic_write_candidate_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(_CANDIDATE_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row[column] for column in _CANDIDATE_COLUMNS})
    atomic_write_text(buffer.getvalue(), path)
    return sha256_file(path)


def splitmix64(value: int, *, salt: int = MINHASH_SALT_BASE) -> int:
    """Return one stable unsigned 64-bit SplitMix hash."""

    mask = (1 << 64) - 1
    x = (int(value) + int(salt)) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


def _splitmix64_array(values: np.ndarray, *, salt: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        x += np.uint64(salt)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return x


def root_outgoing_edge_count(code: int) -> int:
    return (int(code) & ROOT_EDGE_MASK).bit_count()


def _decode_outgoing_masks(code: int) -> tuple[int, ...]:
    value = int(code)
    outgoing = [((value & ROOT_EDGE_MASK) << 1)]
    offset = FOLLOWER_COUNT
    width = FOLLOWER_COUNT - 1
    local_mask = (1 << width) - 1
    for source_index in range(FOLLOWER_COUNT):
        packed = (value >> (offset + source_index * width)) & local_mask
        outgoing.append(_FOLLOWER_OUTGOING_LUTS[source_index][packed])
    return tuple(outgoing)


def root_distance_profile(code: int) -> RootDistanceProfile:
    """Return exact root-to-follower hop maximum and mean for one core."""

    outgoing = _decode_outgoing_masks(code)
    visited = 1
    frontier = 1
    total_distance = 0
    reached_followers = 0
    maximum = 0
    for distance in range(1, FOLLOWER_COUNT + 1):
        reachable = 0
        remaining = frontier
        while remaining:
            bit = remaining & -remaining
            source = bit.bit_length() - 1
            reachable |= outgoing[source]
            remaining ^= bit
        frontier = reachable & ~visited
        if not frontier:
            break
        count = _POPCOUNT8_LUT[frontier & 0xFF]
        total_distance += distance * count
        reached_followers += count
        maximum = distance
        visited |= frontier
    if reached_followers != FOLLOWER_COUNT:
        raise RuntimeError("A Step 53 source core is unexpectedly not root reachable.")
    return RootDistanceProfile(
        maximum=maximum,
        mean=total_distance / FOLLOWER_COUNT,
        total=total_distance,
    )


def grounded_laplacian_from_core(code: int) -> np.ndarray:
    """Construct the project-convention grounded Laplacian for one core."""

    matrix = np.zeros((FOLLOWER_COUNT, FOLLOWER_COUNT), dtype=float)
    catalog = universal_core_edges(FOLLOWER_COUNT)
    value = int(code)
    while value:
        edge_bit = value & -value
        edge_index = edge_bit.bit_length() - 1
        source, target = catalog[edge_index]
        target_index = target - 1
        matrix[target_index, target_index] += 1.0
        if source != 0:
            matrix[target_index, source - 1] -= 1.0
        value ^= edge_bit
    return matrix


def matrix_screen_features(code: int) -> MatrixScreenFeatures:
    """Compute the frozen Step-50 matrix screens without any dynamic objective."""

    laplacian = grounded_laplacian_from_core(code)
    singular_values = np.linalg.svd(laplacian, compute_uv=False)
    singular_min = float(singular_values[-1])
    if not math.isfinite(singular_min) or singular_min <= 0.0:
        raise RuntimeError("Root-reachable grounded Laplacian must be nonsingular.")
    singular_max = float(singular_values[0])
    reciprocal = 1.0 / singular_values
    inverse_frobenius_normalized = float(
        math.sqrt(float(np.dot(reciprocal, reciprocal)) / FOLLOWER_COUNT)
    )
    symmetric = 0.5 * (laplacian + laplacian.T)
    symmetric_min = float(np.linalg.eigvalsh(symmetric)[0])
    return MatrixScreenFeatures(
        inverse_frobenius_per_sqrt_follower=inverse_frobenius_normalized,
        condition_number_2=singular_max / singular_min,
        symmetric_part_eigen_min=symmetric_min,
        singular_min=singular_min,
        inverse_norm_2=1.0 / singular_min,
    )


def _manifest_artifact_hash(
    manifest_payload: Mapping[str, object],
    project_root: Path,
    artifact_path: Path,
) -> str:
    raw = manifest_payload.get("artifacts")
    if not isinstance(raw, dict):
        raise RuntimeError("Expected a dict-style Step 52 manifest artifact map.")
    relative = str(artifact_path.resolve().relative_to(project_root.resolve())).replace(
        "\\", "/"
    )
    digest = raw.get(relative)
    if not isinstance(digest, str):
        raise RuntimeError(f"Manifest does not seal source frontier: {relative}")
    return digest.lower()


def _source_frontier_from_audit(
    project_root: Path,
    edge_count: int,
) -> SourceLayer:
    audit_relative, section_name = EDGE_FRONTIER_AUDIT_SPECS[edge_count]
    audit_path = project_root / audit_relative
    manifest_path = project_root / EDGE_FRONTIER_MANIFEST_PATHS[edge_count]
    if not audit_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Step 52 source evidence for edge {edge_count}.")
    audit = _load_json(audit_path)
    manifest = _load_json(manifest_path)
    section = audit.get(section_name)
    if not isinstance(section, dict):
        raise RuntimeError(f"Step 52 audit is missing {section_name}.")

    if edge_count == 10:
        count = int(section.get("code_count", -1))
        path_value = section.get("path")
        digest = str(section.get("sha256", "")).lower()
    else:
        count = int(section.get("child_count", -1))
        path_value = section.get("child_frontier_path")
        digest = str(section.get("child_frontier_sha256", "")).lower()
    if count != EXPECTED_SOURCE_COUNTS[edge_count]:
        raise RuntimeError(f"Exact edge{edge_count} source count changed.")
    frontier_path = Path(str(path_value))
    if not frontier_path.is_absolute():
        frontier_path = project_root / frontier_path
    frontier_path = frontier_path.resolve()
    if not frontier_path.is_file():
        raise FileNotFoundError(frontier_path)
    if sha256_file(frontier_path) != digest:
        raise RuntimeError(f"Exact edge{edge_count} frontier hash changed.")
    if _manifest_artifact_hash(manifest, project_root, frontier_path) != digest:
        raise RuntimeError(f"Manifest hash mismatch for exact edge{edge_count} frontier.")
    if edge_count == 15 and digest != STEP52_EDGE15_FRONTIER_SHA256:
        raise RuntimeError("Phase-B edge15 source no longer matches the Phase-A seal.")
    return SourceLayer(
        edge_count=edge_count,
        direct_core_count=count,
        source_kind="sealed_step52_frontier",
        frontier_path=str(frontier_path),
        frontier_sha256=digest,
    )


def _generate_small_exact_layers() -> dict[int, np.ndarray]:
    augmentor = ExactPerformanceCoreAugmentor(FOLLOWER_COUNT)
    grouped: dict[int, list[int]] = {7: [], 8: [], 9: []}
    for code in augmentor.iter_canonical_cores(maximum_edge_count=9):
        edge_count = int(code).bit_count()
        if edge_count in grouped:
            grouped[edge_count].append(int(code))
    arrays: dict[int, np.ndarray] = {}
    for edge_count, values in grouped.items():
        array = np.array(sorted(values), dtype=np.uint64)
        if int(array.size) != EXPECTED_SOURCE_COUNTS[edge_count]:
            raise RuntimeError(f"Regenerated edge{edge_count} exact count changed.")
        if array.size and np.any(array[1:] <= array[:-1]):
            raise RuntimeError(f"Regenerated edge{edge_count} layer is not unique.")
        arrays[edge_count] = array
    return arrays


def verify_phase_a_boundary(project_root: Path) -> dict[str, object]:
    """Verify Phase A is sealed and no eight-node objective has been accessed."""

    inherited = verify_phase_a_inherited_inputs(project_root)
    protocol_path = project_root / PHASE_A_PROTOCOL_RELATIVE_PATH
    audit_path = project_root / PHASE_A_AUDIT_RELATIVE_PATH
    manifest_path = project_root / PHASE_A_MANIFEST_RELATIVE_PATH
    source_layers_path = project_root / PHASE_A_SOURCE_LAYERS_RELATIVE_PATH
    for path in (protocol_path, audit_path, manifest_path, source_layers_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=project_root,
        required_artifact_count=3,
    )
    protocol = _load_json(protocol_path)
    audit = _load_json(audit_path)
    if protocol.get("protocol_version") != STEP53_PROTOCOL_VERSION:
        raise RuntimeError("Unexpected Step53 Phase-A protocol version.")
    phase_a_status = protocol.get("phase_a_status")
    if not isinstance(phase_a_status, dict):
        raise RuntimeError("Phase-A status payload is missing.")
    required_false = (
        "candidate_cohort_generated",
        "candidate_cohort_frozen",
        "eight_node_objective_labels_accessed",
        "eight_node_objective_metrics_computed",
        "validation_policy_frozen",
        "global_eight_node_pareto_claim_allowed",
    )
    changed = [key for key in required_false if phase_a_status.get(key) is not False]
    if changed:
        raise RuntimeError("Phase-A leakage boundary changed: " + ", ".join(changed))
    if audit.get("step53_candidate_protocol_complete") is not True:
        raise RuntimeError("Step53 Phase A is not sealed complete.")
    if int(audit.get("sealed_exact_source_core_count", -1)) != STEP53_EXACT_PREFIX_TOTAL:
        raise RuntimeError("Phase-A exact source prefix count changed.")
    if audit.get("eight_node_objective_labels_accessed") is not False:
        raise RuntimeError("Phase-A audit reports eight-node label access.")
    if audit.get("eight_node_objective_metrics_computed") is not False:
        raise RuntimeError("Phase-A audit reports eight-node objective computation.")
    return {
        "inherited_input_audit": inherited,
        "phase_a_protocol_sha256": sha256_file(protocol_path),
        "phase_a_audit_sha256": sha256_file(audit_path),
        "phase_a_manifest_sha256": sha256_file(manifest_path),
        "phase_a_source_layers_sha256": sha256_file(source_layers_path),
        "phase_a_manifest_artifact_count": int(manifest["artifact_count"]),
    }


def resolve_exact_source_layers(
    project_root: Path,
) -> tuple[dict[int, np.ndarray], tuple[SourceLayer, ...]]:
    """Resolve all exact edges7--15 sources and verify their sealed identities."""

    small_layers = _generate_small_exact_layers()
    sources: list[SourceLayer] = []
    for edge_count in range(7, 10):
        array = small_layers[edge_count]
        digest = sha256(array.tobytes(order="C")).hexdigest()
        sources.append(
            SourceLayer(
                edge_count=edge_count,
                direct_core_count=int(array.size),
                source_kind="regenerated_exact_phase_d_prefix",
                frontier_path=None,
                frontier_sha256=digest,
            )
        )
    for edge_count in range(10, 16):
        sources.append(_source_frontier_from_audit(project_root, edge_count))
    if sum(source.direct_core_count for source in sources) != STEP53_EXACT_PREFIX_TOTAL:
        raise RuntimeError("Resolved exact source total changed.")
    return small_layers, tuple(sources)


def _iter_source_blocks(
    source: SourceLayer,
    small_layers: Mapping[int, np.ndarray],
    *,
    block_size: int = SOURCE_BLOCK_SIZE,
) -> Iterator[np.ndarray]:
    if source.edge_count <= 9:
        array = small_layers[source.edge_count]
    else:
        if source.frontier_path is None:
            raise RuntimeError("A sealed large source is missing its frontier path.")
        array = np.load(source.frontier_path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.uint64 or array.ndim != 1:
            raise RuntimeError("Step52 frontier dtype/shape changed.")
        if int(array.size) != source.direct_core_count:
            raise RuntimeError("Step52 frontier count changed after evidence verification.")
    for start in range(0, int(array.size), block_size):
        yield np.asarray(array[start : start + block_size], dtype=np.uint64)


def _keep_minhash(
    current_codes: np.ndarray,
    current_hashes: np.ndarray,
    new_codes: np.ndarray,
    new_hashes: np.ndarray,
    limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    if new_codes.size == 0:
        return current_codes, current_hashes
    codes = np.concatenate((current_codes, new_codes))
    hashes = np.concatenate((current_hashes, new_hashes))
    if codes.size > limit:
        indices = np.argpartition(hashes, limit - 1)[:limit]
        codes = codes[indices]
        hashes = hashes[indices]
    order = np.lexsort((codes, hashes))
    return codes[order], hashes[order]


def _smallest_codes(current: np.ndarray, new: np.ndarray, limit: int) -> np.ndarray:
    if current.size >= limit:
        return current
    need = limit - int(current.size)
    return np.concatenate((current, new[:need]))


def _largest_codes(current: np.ndarray, new: np.ndarray, limit: int) -> np.ndarray:
    if new.size == 0:
        return current
    merged = np.concatenate((current, new[-limit:]))
    if merged.size > limit:
        merged = np.sort(merged)[-limit:]
    return merged


def _sketch_checkpoint_paths(checkpoint_dir: Path, edge_count: int) -> tuple[Path, Path]:
    return (
        checkpoint_dir / f"edge_{edge_count:02d}_sketch.npy",
        checkpoint_dir / f"edge_{edge_count:02d}_sketch.json",
    )


def _read_sketch_checkpoint(
    checkpoint_dir: Path,
    source: SourceLayer,
) -> np.ndarray | None:
    npy_path, json_path = _sketch_checkpoint_paths(checkpoint_dir, source.edge_count)
    if not npy_path.is_file() or not json_path.is_file():
        return None
    payload = _load_json(json_path)
    expected = {
        "phase_b_version": STEP53_PHASE_B_VERSION,
        "edge_count": source.edge_count,
        "direct_core_count": source.direct_core_count,
        "source_frontier_sha256": source.frontier_sha256,
        "minhash_per_tier": MINHASH_PER_EDGE_ROOT_TIER,
        "extreme_code_per_tier": EXTREME_CODE_PER_EDGE_ROOT_TIER,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        return None
    if sha256_file(npy_path) != str(payload.get("sketch_npy_sha256", "")):
        return None
    array = np.load(npy_path, allow_pickle=False)
    if array.dtype != np.uint64 or array.ndim != 1:
        return None
    if array.size and np.any(array[1:] <= array[:-1]):
        return None
    if int(payload.get("sketch_count", -1)) != int(array.size):
        return None
    if any(int(code).bit_count() != source.edge_count for code in array):
        return None
    return array


def _write_sketch_checkpoint(
    checkpoint_dir: Path,
    source: SourceLayer,
    codes: np.ndarray,
) -> None:
    npy_path, json_path = _sketch_checkpoint_paths(checkpoint_dir, source.edge_count)
    digest = _atomic_save_uint64(npy_path, np.sort(np.unique(codes)))
    atomic_write_json(
        {
            "phase_b_version": STEP53_PHASE_B_VERSION,
            "edge_count": source.edge_count,
            "direct_core_count": source.direct_core_count,
            "source_frontier_sha256": source.frontier_sha256,
            "minhash_per_tier": MINHASH_PER_EDGE_ROOT_TIER,
            "extreme_code_per_tier": EXTREME_CODE_PER_EDGE_ROOT_TIER,
            "sketch_count": int(codes.size),
            "sketch_npy_sha256": digest,
        },
        json_path,
    )


def build_layer_sketch(
    source: SourceLayer,
    small_layers: Mapping[int, np.ndarray],
    *,
    block_size: int = SOURCE_BLOCK_SIZE,
) -> np.ndarray:
    """Scan one exact layer and return its deterministic root-tier sketch."""

    min_codes = {root: np.empty(0, dtype=np.uint64) for root in range(1, 8)}
    min_hashes = {root: np.empty(0, dtype=np.uint64) for root in range(1, 8)}
    smallest = {root: np.empty(0, dtype=np.uint64) for root in range(1, 8)}
    largest = {root: np.empty(0, dtype=np.uint64) for root in range(1, 8)}
    scanned = 0

    for block in _iter_source_blocks(source, small_layers, block_size=block_size):
        scanned += int(block.size)
        root_bits = np.asarray(
            block & np.uint64(ROOT_EDGE_MASK), dtype=np.uint8
        )
        root_counts = _ROOT_POPCOUNT_LUT[root_bits]
        for root_count in range(1, 8):
            values = block[root_counts == root_count]
            if values.size == 0:
                continue
            smallest[root_count] = _smallest_codes(
                smallest[root_count], values, EXTREME_CODE_PER_EDGE_ROOT_TIER
            )
            largest[root_count] = _largest_codes(
                largest[root_count], values, EXTREME_CODE_PER_EDGE_ROOT_TIER
            )
            salt = (
                MINHASH_SALT_BASE
                ^ (source.edge_count * 0x9E3779B97F4A7C15)
                ^ (root_count * 0xD1B54A32D192ED03)
            ) & ((1 << 64) - 1)
            hashes = _splitmix64_array(values, salt=salt)
            local_limit = min(MINHASH_PER_EDGE_ROOT_TIER, int(values.size))
            if values.size > local_limit:
                local_indices = np.argpartition(hashes, local_limit - 1)[:local_limit]
                values = values[local_indices]
                hashes = hashes[local_indices]
            min_codes[root_count], min_hashes[root_count] = _keep_minhash(
                min_codes[root_count],
                min_hashes[root_count],
                values,
                hashes,
                MINHASH_PER_EDGE_ROOT_TIER,
            )

    if scanned != source.direct_core_count:
        raise RuntimeError(f"Edge{source.edge_count} source scan is incomplete.")
    combined: list[np.ndarray] = []
    for root_count in range(1, 8):
        if min_codes[root_count].size:
            combined.append(min_codes[root_count])
        if smallest[root_count].size:
            combined.append(smallest[root_count])
        if largest[root_count].size:
            combined.append(largest[root_count])
    if not combined:
        raise RuntimeError(f"Edge{source.edge_count} exact layer produced an empty sketch.")
    result = np.unique(np.concatenate(combined))
    if any(int(code).bit_count() != source.edge_count for code in result):
        raise RuntimeError("A deterministic sketch contains the wrong edge count.")
    return result


def build_or_resume_sketches(
    sources: Sequence[SourceLayer],
    small_layers: Mapping[int, np.ndarray],
    checkpoint_dir: Path,
) -> tuple[dict[int, np.ndarray], int, int]:
    sketches: dict[int, np.ndarray] = {}
    computed = 0
    resumed = 0
    for source in sources:
        cached = _read_sketch_checkpoint(checkpoint_dir, source)
        if cached is not None:
            sketches[source.edge_count] = cached
            resumed += 1
            continue
        sketch = build_layer_sketch(source, small_layers)
        _write_sketch_checkpoint(checkpoint_dir, source, sketch)
        sketches[source.edge_count] = sketch
        computed += 1
    return sketches, computed, resumed


def structural_pool_from_sketches(
    sketches: Mapping[int, np.ndarray],
) -> tuple[StructuralRecord, ...]:
    strata: dict[tuple[int, int, int], list[StructuralRecord]] = defaultdict(list)
    for edge_count in range(SOURCE_EDGE_MIN, SOURCE_EDGE_MAX + 1):
        codes = sketches[edge_count]
        for raw_code in codes:
            code = int(raw_code)
            root_count = root_outgoing_edge_count(code)
            if not 1 <= root_count <= FOLLOWER_COUNT:
                raise RuntimeError("A root-reachable core has an invalid root out-degree.")
            distances = root_distance_profile(code)
            record = StructuralRecord(
                code=code,
                edge_count=edge_count,
                root_outgoing_count=root_count,
                deterministic_hash=splitmix64(
                    code,
                    salt=(MINHASH_SALT_BASE ^ edge_count) & ((1 << 64) - 1),
                ),
                root_distance_max=distances.maximum,
                root_distance_mean=distances.mean,
            )
            strata[record.stratum].append(record)

    retained: list[StructuralRecord] = []
    for stratum in sorted(strata):
        ordered = sorted(
            strata[stratum],
            key=lambda record: (
                record.root_distance_mean,
                record.deterministic_hash,
                record.code,
            ),
        )
        retained.extend(ordered[:STRUCTURAL_POOL_PER_STRATUM])
    return tuple(sorted(retained, key=lambda record: (record.edge_count, record.code)))


def _matrix_record_key(record: CandidateRecord, selector: str) -> tuple[float | int, ...]:
    if selector == "inverse_frobenius":
        return (
            record.matrix.inverse_frobenius_per_sqrt_follower,
            record.matrix.condition_number_2,
            record.deterministic_hash,
            record.code,
        )
    if selector == "condition":
        return (
            record.matrix.condition_number_2,
            record.matrix.inverse_frobenius_per_sqrt_follower,
            record.deterministic_hash,
            record.code,
        )
    if selector == "symmetric_certificate":
        return (
            -record.matrix.symmetric_part_eigen_min,
            record.matrix.inverse_frobenius_per_sqrt_follower,
            record.deterministic_hash,
            record.code,
        )
    if selector == "singular_strength":
        return (
            -record.matrix.singular_min,
            record.matrix.inverse_frobenius_per_sqrt_follower,
            record.deterministic_hash,
            record.code,
        )
    if selector == "diversity":
        return (record.deterministic_hash, record.code)
    raise ValueError(f"Unknown selector: {selector}")


def select_final_candidates(
    structural_pool: Sequence[StructuralRecord],
) -> tuple[CandidateRecord, ...]:
    """Apply frozen matrix screens within structural strata without a weighted score."""

    matrix_records: dict[tuple[int, int, int], list[CandidateRecord]] = defaultdict(list)
    for record in structural_pool:
        matrix_records[record.stratum].append(
            CandidateRecord(
                code=record.code,
                edge_count=record.edge_count,
                root_outgoing_count=record.root_outgoing_count,
                deterministic_hash=record.deterministic_hash,
                root_distance_max=record.root_distance_max,
                root_distance_mean=record.root_distance_mean,
                matrix=matrix_screen_features(record.code),
                selection_tags=(),
            )
        )

    final: list[CandidateRecord] = []
    selector_plan = (
        ("inverse_frobenius", 5),
        ("condition", 2),
        ("symmetric_certificate", 2),
        ("singular_strength", 1),
        ("diversity", 2),
    )
    for stratum in sorted(matrix_records):
        records = matrix_records[stratum]
        tags_by_code: dict[int, set[str]] = defaultdict(set)
        selected_by_code: dict[int, CandidateRecord] = {}
        for selector, count in selector_plan:
            ordered = sorted(records, key=lambda record: _matrix_record_key(record, selector))
            for record in ordered[:count]:
                selected_by_code[record.code] = record
                tags_by_code[record.code].add(selector)
        if len(selected_by_code) < min(FINAL_CANDIDATES_PER_STRATUM, len(records)):
            ordered = sorted(
                records,
                key=lambda record: _matrix_record_key(record, "inverse_frobenius"),
            )
            for record in ordered:
                if record.code not in selected_by_code:
                    selected_by_code[record.code] = record
                    tags_by_code[record.code].add("screen_fill")
                if len(selected_by_code) >= min(FINAL_CANDIDATES_PER_STRATUM, len(records)):
                    break
        chosen = sorted(
            selected_by_code.values(),
            key=lambda record: (record.deterministic_hash, record.code),
        )[:FINAL_CANDIDATES_PER_STRATUM]
        for record in chosen:
            final.append(
                CandidateRecord(
                    code=record.code,
                    edge_count=record.edge_count,
                    root_outgoing_count=record.root_outgoing_count,
                    deterministic_hash=record.deterministic_hash,
                    root_distance_max=record.root_distance_max,
                    root_distance_mean=record.root_distance_mean,
                    matrix=record.matrix,
                    selection_tags=tuple(sorted(tags_by_code[record.code])),
                )
            )
    return tuple(sorted(final, key=lambda record: (record.edge_count, record.code)))


def _candidate_row(candidate_id: str, record: CandidateRecord) -> dict[str, object]:
    edge_count = record.edge_count
    root_count = record.root_outgoing_count
    internal_count = edge_count - root_count
    reconstruction = reconstruct_configurations_exact(record.code, FOLLOWER_COUNT)
    configurations = reconstruction.admissible_configuration_tuples
    if not configurations:
        raise RuntimeError("Selected admissible core has no reconstructed configuration.")
    scc_count = follower_scc_count(record.code, FOLLOWER_COUNT)
    if scc_count < 3:
        raise RuntimeError("Selected core violates the Step52 OODA-union criterion.")
    return {
        "candidate_id": candidate_id,
        "canonical_core_code": record.code,
        "canonical_core_code_hex": f"0x{record.code:013x}",
        "core_edge_count": edge_count,
        "root_outgoing_edge_count": root_count,
        "root_outgoing_edge_share": format(root_count / edge_count, ".17g"),
        "follower_to_follower_edge_count": internal_count,
        "grounded_offdiagonal_frobenius_per_sqrt_follower": format(
            math.sqrt(internal_count / FOLLOWER_COUNT), ".17g"
        ),
        "follower_out_degree_mean": format(internal_count / FOLLOWER_COUNT, ".17g"),
        "root_distance_max": record.root_distance_max,
        "root_distance_mean": format(record.root_distance_mean, ".17g"),
        "grounded_inverse_frobenius_per_sqrt_follower": format(
            record.matrix.inverse_frobenius_per_sqrt_follower, ".17g"
        ),
        "grounded_condition_number_2": format(record.matrix.condition_number_2, ".17g"),
        "grounded_symmetric_part_eigen_min": format(
            record.matrix.symmetric_part_eigen_min, ".17g"
        ),
        "grounded_singular_min": format(record.matrix.singular_min, ".17g"),
        "grounded_inverse_norm_2": format(record.matrix.inverse_norm_2, ".17g"),
        "symmetric_part_positive": record.matrix.symmetric_part_eigen_min > 0.0,
        "follower_scc_count": scc_count,
        "admissible_configuration_count": len(configurations),
        "canonical_configuration_tuple": ",".join(str(value) for value in configurations[0]),
        "admissible_configuration_tuples_json": json.dumps(
            [list(configuration) for configuration in configurations],
            separators=(",", ":"),
        ),
        "structural_stratum": (
            f"E{edge_count:02d}_R{root_count}_D{record.root_distance_max}"
        ),
        "selection_tags": "|".join(record.selection_tags),
        "deterministic_hash_hex": f"{record.deterministic_hash:016x}",
    }


def candidate_rows(final_candidates: Sequence[CandidateRecord]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    per_edge_rank: dict[int, int] = defaultdict(int)
    for record in sorted(final_candidates, key=lambda item: (item.edge_count, item.code)):
        per_edge_rank[record.edge_count] += 1
        candidate_id = f"N8_E{record.edge_count:02d}_C{per_edge_rank[record.edge_count]:05d}"
        rows.append(_candidate_row(candidate_id, record))
    return rows


def _source_layer_rows(sources: Sequence[SourceLayer]) -> str:
    buffer = io.StringIO(newline="")
    columns = (
        "edge_count",
        "direct_core_count",
        "source_kind",
        "frontier_path",
        "frontier_sha256",
    )
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for source in sources:
        writer.writerow(asdict(source))
    return buffer.getvalue()


def validate_static_phase_b_policy() -> None:
    """Validate frozen selection constants and leakage-safe feature access."""

    if FOLLOWER_COUNT != 7:
        raise RuntimeError("Step53 Phase B is frozen to seven followers.")
    if dict(STEP53_EXACT_PREFIX_COUNTS) != EXPECTED_SOURCE_COUNTS:
        raise RuntimeError("Step53 exact source counts changed.")
    if sum(EXPECTED_SOURCE_COUNTS.values()) != STEP53_EXACT_PREFIX_TOTAL:
        raise RuntimeError("Step53 source total changed.")
    if STRUCTURAL_POOL_PER_STRATUM < FINAL_CANDIDATES_PER_STRATUM:
        raise RuntimeError("Structural pool must not be smaller than final stratum quota.")
    protocol = EightNodeCandidateProtocol()
    protocol.assert_preselection_access(
        PRIMARY_CONSTRUCTION_CONTROLS
        + FAST_SCREENING_FEATURES
        + FORMAL_CERTIFICATE_DIAGNOSTICS
        + ("follower_out_degree_mean",)
        + (
            "canonical_core_code",
            "core_edge_count",
            "root_outgoing_edge_count",
            "follower_to_follower_edge_count",
            "follower_scc_count",
            "admissible_configuration_count",
            "configuration_tuple",
            "is_root_reachable",
            "is_ooda_legal",
        )
    )
    if PRESELECTION_FORBIDDEN_LABELS.intersection(_CANDIDATE_COLUMNS):
        raise RuntimeError("A forbidden eight-node objective leaked into candidate outputs.")


def build_candidate_cohort(project_root: Path) -> tuple[CandidateBuildResult, dict[str, str]]:
    """Build, materialize, and freeze the leakage-safe eight-node cohort."""

    validate_static_phase_b_policy()
    root = project_root.resolve()
    phase_a = verify_phase_a_boundary(root)
    small_layers, sources = resolve_exact_source_layers(root)

    protected_paths = {
        "phase_a_protocol": root / PHASE_A_PROTOCOL_RELATIVE_PATH,
        "phase_a_audit": root / PHASE_A_AUDIT_RELATIVE_PATH,
        "phase_a_manifest": root / PHASE_A_MANIFEST_RELATIVE_PATH,
        "phase_a_source_layers": root / PHASE_A_SOURCE_LAYERS_RELATIVE_PATH,
    }
    protected_before = {key: sha256_file(path) for key, path in protected_paths.items()}

    data_dir = root / "data/intermediate/step53_phase_b_candidate_cohort"
    checkpoint_dir = data_dir / "sketch_checkpoints"
    logs_dir = root / "results/logs"
    tables_dir = root / "results/tables"
    cohort_codes_path = data_dir / "eight_node_candidate_core_codes.npy"
    cohort_table_path = tables_dir / "step53_eight_node_candidate_cohort.csv"
    source_manifest_path = tables_dir / "step53_eight_node_candidate_source_manifest.csv"
    summary_path = tables_dir / "step53_eight_node_candidate_cohort_summary.csv"
    policy_path = logs_dir / "step53_eight_node_candidate_cohort_policy.json"
    audit_path = logs_dir / "step53_eight_node_candidate_cohort_audit.json"
    manifest_path = logs_dir / "step53_eight_node_candidate_cohort_manifest.json"

    sketches, computed_layers, resumed_layers = build_or_resume_sketches(
        sources,
        small_layers,
        checkpoint_dir,
    )
    structural_pool = structural_pool_from_sketches(sketches)
    final_candidates = select_final_candidates(structural_pool)
    if not final_candidates:
        raise RuntimeError("Step53 Phase B selected an empty candidate cohort.")
    observed_edges = sorted({record.edge_count for record in final_candidates})
    if observed_edges != list(range(SOURCE_EDGE_MIN, SOURCE_EDGE_MAX + 1)):
        raise RuntimeError("Final candidate cohort does not preserve every source edge layer.")

    codes = np.array([record.code for record in final_candidates], dtype=np.uint64)
    codes = np.unique(codes)
    if int(codes.size) != len(final_candidates):
        raise RuntimeError("Final candidate cohort contains duplicate performance cores.")
    cohort_codes_hash = _atomic_save_uint64(cohort_codes_path, codes)
    rows = candidate_rows(final_candidates)
    if len(rows) != int(codes.size):
        raise RuntimeError("Candidate feature table row count changed.")
    cohort_table_hash = _atomic_write_candidate_csv(cohort_table_path, rows)
    atomic_write_text(_source_layer_rows(sources), source_manifest_path)

    summary_buffer = io.StringIO(newline="")
    summary_columns = (
        "edge_count",
        "source_core_count",
        "sketch_count",
        "structural_pool_count",
        "candidate_count",
    )
    summary_writer = csv.DictWriter(
        summary_buffer, fieldnames=list(summary_columns), lineterminator="\n"
    )
    summary_writer.writeheader()
    for edge_count in range(SOURCE_EDGE_MIN, SOURCE_EDGE_MAX + 1):
        summary_writer.writerow(
            {
                "edge_count": edge_count,
                "source_core_count": EXPECTED_SOURCE_COUNTS[edge_count],
                "sketch_count": int(sketches[edge_count].size),
                "structural_pool_count": sum(
                    record.edge_count == edge_count for record in structural_pool
                ),
                "candidate_count": sum(
                    record.edge_count == edge_count for record in final_candidates
                ),
            }
        )
    atomic_write_text(summary_buffer.getvalue(), summary_path)

    policy_payload: dict[str, object] = {
        "phase_b_version": STEP53_PHASE_B_VERSION,
        "phase_a_protocol_version": STEP53_PROTOCOL_VERSION,
        "source_edge_min": SOURCE_EDGE_MIN,
        "source_edge_max": SOURCE_EDGE_MAX,
        "exact_source_core_count": STEP53_EXACT_PREFIX_TOTAL,
        "full_exact_source_scan": True,
        "deterministic_sketch_only_after_exact_root_tier_scan": True,
        "random_sampling_used": False,
        "weighted_composite_score_used": False,
        "source_block_size": SOURCE_BLOCK_SIZE,
        "minhash_per_edge_root_tier": MINHASH_PER_EDGE_ROOT_TIER,
        "extreme_code_per_edge_root_tier": EXTREME_CODE_PER_EDGE_ROOT_TIER,
        "structural_pool_per_stratum": STRUCTURAL_POOL_PER_STRATUM,
        "final_candidates_per_stratum": FINAL_CANDIDATES_PER_STRATUM,
        "structural_stratum_definition": [
            "core_edge_count",
            "root_outgoing_edge_count",
            "root_distance_max",
        ],
        "structural_within_stratum_order": [
            "root_distance_mean_ascending",
            "deterministic_hash_ascending",
            "canonical_core_code_ascending",
        ],
        "matrix_selector_plan": [
            {"selector": "inverse_frobenius", "quota": 5},
            {"selector": "condition", "quota": 2},
            {"selector": "symmetric_certificate", "quota": 2},
            {"selector": "singular_strength", "quota": 1},
            {"selector": "diversity", "quota": 2},
        ],
        "candidate_membership_identity": "sorted_uint64_core_code_npy_sha256",
        "floating_diagnostics_part_of_membership_identity": False,
        "floating_screening_backend": "numpy.linalg.svd_and_eigvalsh",
        "numpy_version": np.__version__,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "validation_policy_frozen": False,
        "global_eight_node_pareto_claim_allowed": False,
    }
    atomic_write_json(policy_payload, policy_path)

    protected_after = {key: sha256_file(path) for key, path in protected_paths.items()}
    changed = [key for key in protected_paths if protected_before[key] != protected_after[key]]
    if changed:
        raise RuntimeError("Protected Phase-A artifacts changed: " + ", ".join(changed))

    deterministic_sketch_count = sum(int(array.size) for array in sketches.values())
    stratum_count = len({record.stratum for record in final_candidates})
    result = CandidateBuildResult(
        scanned_source_core_count=STEP53_EXACT_PREFIX_TOTAL,
        computed_sketch_layer_count=computed_layers,
        resumed_sketch_layer_count=resumed_layers,
        deterministic_sketch_count=deterministic_sketch_count,
        structural_pool_count=len(structural_pool),
        candidate_count=int(codes.size),
        structural_stratum_count=stratum_count,
        candidate_core_codes_sha256=cohort_codes_hash,
        candidate_table_sha256=cohort_table_hash,
    )

    candidate_counts_by_edge = {
        str(edge_count): sum(record.edge_count == edge_count for record in final_candidates)
        for edge_count in range(SOURCE_EDGE_MIN, SOURCE_EDGE_MAX + 1)
    }
    source_layer_payload = [asdict(source) for source in sources]
    audit_payload: dict[str, object] = {
        "completion_status": "complete",
        "step53_phase_b_candidate_cohort_complete": True,
        "phase_b_version": STEP53_PHASE_B_VERSION,
        "phase_a": phase_a,
        "source_layers": source_layer_payload,
        "source_exact_core_count": STEP53_EXACT_PREFIX_TOTAL,
        "source_full_scan_complete": True,
        "selection": asdict(result),
        "candidate_counts_by_edge": candidate_counts_by_edge,
        "every_source_edge_layer_preserved": True,
        "candidate_cohort_generated": True,
        "candidate_cohort_frozen": True,
        "candidate_membership_sha256": cohort_codes_hash,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "validation_policy_frozen": False,
        "formal_libraries_modified": False,
        "formal_evidence_modified": False,
        "theorem_candidate_proof_status_modified": False,
        "full_performance_core_count_known": False,
        "formal_eight_node_search_started": False,
        "global_eight_node_production_authorized": False,
        "global_eight_node_pareto_claim_allowed": False,
        "next_irreversible_boundary": (
            "freeze_validation_policy_before_first_eight_node_objective_access"
        ),
    }
    atomic_write_json(audit_payload, audit_path)

    artifacts = (
        cohort_codes_path,
        cohort_table_path,
        source_manifest_path,
        summary_path,
        policy_path,
        audit_path,
    )
    manifest_payload: dict[str, object] = {
        "phase_b_version": STEP53_PHASE_B_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": {
            str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
            for path in artifacts
        },
        "candidate_cohort_generated": True,
        "candidate_cohort_frozen": True,
        "candidate_membership_sha256": cohort_codes_hash,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "validation_policy_frozen": False,
        "global_eight_node_pareto_claim_allowed": False,
    }
    atomic_write_json(manifest_payload, manifest_path)
    validate_artifact_manifest(
        manifest_path,
        project_root=root,
        required_artifact_count=len(artifacts),
    )

    if sha256_file(cohort_codes_path) != cohort_codes_hash:
        raise RuntimeError("Frozen candidate membership hash changed after manifest write.")
    outputs = {
        "candidate_core_codes": str(cohort_codes_path),
        "candidate_table": str(cohort_table_path),
        "source_manifest": str(source_manifest_path),
        "summary": str(summary_path),
        "policy": str(policy_path),
        "audit": str(audit_path),
        "manifest": str(manifest_path),
    }
    return result, outputs


def _validate_candidate_membership_artifacts(
    codes_path: Path,
    table_path: Path,
    *,
    expected_sha256: str,
    expected_count: int,
) -> dict[str, object]:
    if not codes_path.is_file() or not table_path.is_file():
        raise FileNotFoundError("Frozen candidate membership artifacts are missing.")
    actual_hash = sha256_file(codes_path)
    if actual_hash != expected_sha256.lower():
        raise RuntimeError("Frozen candidate membership SHA-256 changed.")
    codes = np.load(codes_path, allow_pickle=False)
    if codes.dtype != np.uint64 or codes.ndim != 1:
        raise RuntimeError("Frozen candidate membership has the wrong dtype/shape.")
    if int(codes.size) != expected_count:
        raise RuntimeError("Frozen candidate membership count changed.")
    if codes.size and np.any(codes[1:] <= codes[:-1]):
        raise RuntimeError("Frozen candidate membership is not strictly ordered and unique.")

    with table_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise RuntimeError("Candidate table header is missing.")
        forbidden = sorted(set(reader.fieldnames).intersection(PRESELECTION_FORBIDDEN_LABELS))
        if forbidden:
            raise RuntimeError(
                "Forbidden eight-node objective columns leaked into candidate table: "
                + ", ".join(forbidden)
            )
        rows = list(reader)
    if len(rows) != expected_count:
        raise RuntimeError("Candidate table row count changed.")
    table_codes = sorted(int(row["canonical_core_code"]) for row in rows)
    if table_codes != [int(code) for code in codes]:
        raise RuntimeError("Candidate table membership differs from frozen NPY membership.")
    edge_counts = Counter(int(row["core_edge_count"]) for row in rows)
    if sorted(edge_counts) != list(range(SOURCE_EDGE_MIN, SOURCE_EDGE_MAX + 1)):
        raise RuntimeError("Candidate table no longer preserves every source edge layer.")
    return {
        "candidate_count": expected_count,
        "candidate_membership_sha256": actual_hash,
        "candidate_counts_by_edge": {str(key): edge_counts[key] for key in sorted(edge_counts)},
    }


def verify_frozen_candidate_cohort(project_root: Path) -> dict[str, object]:
    """Verify the sealed Phase-B cohort without accessing eight-node objectives."""

    root = project_root.resolve()
    phase_a = verify_phase_a_boundary(root)
    manifest_path = root / "results/logs/step53_eight_node_candidate_cohort_manifest.json"
    audit_path = root / "results/logs/step53_eight_node_candidate_cohort_audit.json"
    policy_path = root / "results/logs/step53_eight_node_candidate_cohort_policy.json"
    codes_path = (
        root
        / "data/intermediate/step53_phase_b_candidate_cohort/eight_node_candidate_core_codes.npy"
    )
    table_path = root / "results/tables/step53_eight_node_candidate_cohort.csv"
    for path in (manifest_path, audit_path, policy_path, codes_path, table_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = validate_artifact_manifest(
        manifest_path, project_root=root, required_artifact_count=6
    )
    audit = _load_json(audit_path)
    policy = _load_json(policy_path)
    if audit.get("step53_phase_b_candidate_cohort_complete") is not True:
        raise RuntimeError("Step53 Phase-B audit is not sealed complete.")
    required_true = ("candidate_cohort_generated", "candidate_cohort_frozen")
    changed_true = [key for key in required_true if audit.get(key) is not True]
    if changed_true:
        raise RuntimeError("Phase-B frozen status changed: " + ", ".join(changed_true))
    required_false = (
        "eight_node_objective_labels_accessed",
        "eight_node_objective_metrics_computed",
        "validation_policy_frozen",
        "formal_libraries_modified",
        "formal_evidence_modified",
        "theorem_candidate_proof_status_modified",
        "full_performance_core_count_known",
        "formal_eight_node_search_started",
        "global_eight_node_production_authorized",
        "global_eight_node_pareto_claim_allowed",
    )
    changed_false = [key for key in required_false if audit.get(key) is not False]
    if changed_false:
        raise RuntimeError("Phase-B research boundary changed: " + ", ".join(changed_false))
    if policy.get("eight_node_objective_labels_accessed") is not False:
        raise RuntimeError("Phase-B policy reports eight-node label access.")
    if policy.get("eight_node_objective_metrics_computed") is not False:
        raise RuntimeError("Phase-B policy reports eight-node objective computation.")
    selection = audit.get("selection")
    if not isinstance(selection, dict):
        raise RuntimeError("Phase-B selection audit is missing.")
    count = int(selection.get("candidate_count", -1))
    digest = str(audit.get("candidate_membership_sha256", "")).lower()
    if not 0 < count <= 9 * 7 * 7 * FINAL_CANDIDATES_PER_STRATUM:
        raise RuntimeError("Phase-B candidate count is outside the frozen bound.")
    membership = _validate_candidate_membership_artifacts(
        codes_path,
        table_path,
        expected_sha256=digest,
        expected_count=count,
    )
    return {
        "phase_a": phase_a,
        "manifest_sha256": str(manifest["manifest_sha256"]),
        "manifest_artifact_count": int(manifest["artifact_count"]),
        **membership,
        "candidate_cohort_generated": True,
        "candidate_cohort_frozen": True,
        "eight_node_objective_labels_accessed": False,
        "eight_node_objective_metrics_computed": False,
        "validation_policy_frozen": False,
        "global_eight_node_pareto_claim_allowed": False,
    }


__all__ = [
    "CandidateBuildResult",
    "CandidateRecord",
    "FINAL_CANDIDATES_PER_STRATUM",
    "FOLLOWER_COUNT",
    "MINHASH_PER_EDGE_ROOT_TIER",
    "MatrixScreenFeatures",
    "RootDistanceProfile",
    "SOURCE_BLOCK_SIZE",
    "STEP53_PHASE_B_VERSION",
    "STRUCTURAL_POOL_PER_STRATUM",
    "SourceLayer",
    "StructuralRecord",
    "build_candidate_cohort",
    "build_layer_sketch",
    "candidate_rows",
    "grounded_laplacian_from_core",
    "matrix_screen_features",
    "resolve_exact_source_layers",
    "root_distance_profile",
    "root_outgoing_edge_count",
    "select_final_candidates",
    "splitmix64",
    "structural_pool_from_sketches",
    "validate_static_phase_b_policy",
    "verify_frozen_candidate_cohort",
    "verify_phase_a_boundary",
]
