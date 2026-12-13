"""Leakage-safe Step57 v2 training-data materialization.

This module deliberately leaves every sealed Step55 artifact read-only.  It
reuses the frozen fixed-condition near-Pareto semantics, recovers real formal
identities from exact 4--7 libraries, applies the frozen B_balanced seven-node
ordinary-control sampling rule, and materializes target-free graph features
for later property discovery and predictor fitting.

Eleven-node strict truth is a locked holdout at this stage and is never read.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Final, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


STEP57_TRAINING_DATA_POLICY_VERSION: Final[str] = (
    "step57-v2-training-data-policy-1.0.0"
)
STEP57_TRAINING_DATA_SCHEMA_VERSION: Final[str] = (
    "step57-v2-training-data-schema-1.0.0"
)
STEP57_TRAINING_DATA_BUILDER_VERSION: Final[str] = (
    "step57-v2-training-data-builder-1.0.0"
)

PRIMARY_EXACT_SCALES: Final[tuple[int, ...]] = (4, 5, 6, 7)
AUXILIARY_STRICT_SCALES: Final[tuple[int, ...]] = (8, 9)
HOLDOUT_LOCKED_SCALES: Final[tuple[int, ...]] = (11,)

FROZEN_NEAR_RELATIVE_REGRET: Final[float] = 0.05
TRANSITION_NEAR_RELATIVE_REGRET: Final[float] = 0.10
FROZEN_MAXIMUM_SURVIVAL_COUNT_REGRET: Final[int] = 1
FAR_ORDINARY_BASE_QUOTA: Final[int] = 128
FAR_ORDINARY_SQRT_SCALE: Final[float] = 1.0

EXPECTED_EXACT_TOPOLOGY_COUNTS: Final[dict[int, int]] = {
    4: 21,
    5: 1_809,
    6: 216_959,
    7: 49_757_347,
}
EXPECTED_N7_CONDITION_COUNT: Final[int] = 404
EXPECTED_N7_PARETO_CORE_COUNT: Final[int] = 1_775
EXPECTED_N7_NEAR_5_COUNT: Final[int] = 37_771
EXPECTED_N7_HIGH_QUALITY_COUNT: Final[int] = 39_546
EXPECTED_N7_NEAR_10_COUNT: Final[int] = 146_767
EXPECTED_N7_TRANSITION_COUNT: Final[int] = 108_996
EXPECTED_N7_FAR_ORDINARY_COUNT: Final[int] = 49_608_805
EXPECTED_N7_SAMPLED_FAR_ORDINARY_COUNT: Final[int] = 109_144
EXPECTED_N7_SELECTED_COUNT: Final[int] = 257_686
EXPECTED_PRIMARY_EXACT_SELECTED_COUNT: Final[int] = 476_475
EXPECTED_AUXILIARY_STRICT_COUNTS: Final[dict[int, int]] = {8: 913, 9: 159}

PRIMARY_DATASET_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step57_v2_training_data_v1/primary_exact_4_7.parquet"
)
AUXILIARY_DATASET_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step57_v2_training_data_v1/auxiliary_strict_8_9.parquet"
)
CONDITION_INDEX_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step57_v2_training_data_v1/condition_index.parquet"
)
CHECKPOINT_ROOT_RELATIVE_PATH: Final[str] = (
    "data/intermediate/step57_v2_training_data_v1/conditions"
)
SUMMARY_RELATIVE_PATH: Final[str] = (
    "results/tables/step57_v2_training_data_summary.csv"
)
AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step57_v2_training_data_audit.json"
)
MANIFEST_RELATIVE_PATH: Final[str] = (
    "results/logs/step57_v2_training_data_manifest.json"
)
POLICY_RELATIVE_PATH: Final[str] = "configs/step57_v2_training_data_policy_v1.json"

QUALITY_PARETO_CORE: Final[str] = "pareto_core"
QUALITY_NEAR_5: Final[str] = "near_pareto_5pct"
QUALITY_TRANSITION: Final[str] = "transition_5_to_10pct"
QUALITY_FAR_ORDINARY: Final[str] = "far_ordinary"

QUALITY_LAYER_ORDER: Final[tuple[str, ...]] = (
    QUALITY_PARETO_CORE,
    QUALITY_NEAR_5,
    QUALITY_TRANSITION,
    QUALITY_FAR_ORDINARY,
)

_OBJECTIVE_KEYS: Final[tuple[str, ...]] = (
    "survival_numerator",
    "survival_denominator",
    "settling_time",
    "worst_case_error_energy",
)
_SOURCE_OBJECTIVE_COLUMNS: Final[tuple[str, ...]] = (
    "single_edge_survive_count",
    "single_edge_survival_total",
    "settling_time_math_eps_0_02",
    "worst_case_error_energy",
)

_HOLDOUT_PATH_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(^|[/\\])node_count=11([/\\]|$)", re.IGNORECASE),
    re.compile(r"(^|[/\\])N11_C\d+", re.IGNORECASE),
    re.compile(r"(^|[/\\])(?:11_node|eleven_node)(?:[/\\_.-]|$)", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class Step57TrainingDataPolicy:
    """Frozen Step57 v2 sampling and leakage contract."""

    policy_version: str = STEP57_TRAINING_DATA_POLICY_VERSION
    primary_exact_scales: tuple[int, ...] = PRIMARY_EXACT_SCALES
    auxiliary_strict_scales: tuple[int, ...] = AUXILIARY_STRICT_SCALES
    holdout_locked_scales: tuple[int, ...] = HOLDOUT_LOCKED_SCALES
    frozen_near_relative_regret: float = FROZEN_NEAR_RELATIVE_REGRET
    transition_near_relative_regret: float = TRANSITION_NEAR_RELATIVE_REGRET
    maximum_survival_count_regret: int = FROZEN_MAXIMUM_SURVIVAL_COUNT_REGRET
    far_ordinary_base_quota: int = FAR_ORDINARY_BASE_QUOTA
    far_ordinary_sqrt_scale: float = FAR_ORDINARY_SQRT_SCALE
    ordinary_sampling_order: str = "formal_topology_sha256_lexicographic"
    uses_weighted_composite_score: bool = False
    strict_metrics_authoritative: bool = True
    eleven_node_truth_access_allowed: bool = False

    def __post_init__(self) -> None:
        if self.policy_version != STEP57_TRAINING_DATA_POLICY_VERSION:
            raise ValueError("Unexpected Step57 training-data policy version.")
        if self.primary_exact_scales != PRIMARY_EXACT_SCALES:
            raise ValueError("Primary exact scale contract changed.")
        if self.auxiliary_strict_scales != AUXILIARY_STRICT_SCALES:
            raise ValueError("Auxiliary strict scale contract changed.")
        if self.holdout_locked_scales != HOLDOUT_LOCKED_SCALES:
            raise ValueError("Holdout scale contract changed.")
        if not math.isclose(
            self.frozen_near_relative_regret,
            FROZEN_NEAR_RELATIVE_REGRET,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError("Frozen 5% near-Pareto threshold changed.")
        if not math.isclose(
            self.transition_near_relative_regret,
            TRANSITION_NEAR_RELATIVE_REGRET,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError("Frozen 10% transition threshold changed.")
        if self.maximum_survival_count_regret != 1:
            raise ValueError("Survival-count regret contract changed.")
        if self.far_ordinary_base_quota != 128:
            raise ValueError("B_balanced base quota changed.")
        if not math.isclose(
            self.far_ordinary_sqrt_scale,
            1.0,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError("B_balanced square-root scale changed.")
        if self.ordinary_sampling_order != "formal_topology_sha256_lexicographic":
            raise ValueError("Ordinary sampling order changed.")
        if self.uses_weighted_composite_score:
            raise ValueError("A permanent weighted composite score is forbidden.")
        if not self.strict_metrics_authoritative:
            raise ValueError("Strict metrics must remain authoritative.")
        if self.eleven_node_truth_access_allowed:
            raise ValueError("Eleven-node truth must remain locked before v2 freeze.")

    def to_payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["primary_exact_scales"] = list(self.primary_exact_scales)
        payload["auxiliary_strict_scales"] = list(self.auxiliary_strict_scales)
        payload["holdout_locked_scales"] = list(self.holdout_locked_scales)
        payload.update(
            {
                "schema_version": STEP57_TRAINING_DATA_SCHEMA_VERSION,
                "seven_node_quality_zones": {
                    "high_quality": (
                        "fixed-(n,c,m) Pareto core plus frozen 5% near-Pareto"
                    ),
                    "hard_negative_transition": (
                        "10% near-Pareto minus frozen 5% near-Pareto"
                    ),
                    "far_ordinary": "outside the 10% near-Pareto envelope",
                },
                "seven_node_far_ordinary_quota": (
                    "q=min(N,max(128,ceil(sqrt(N)))) for N>0; q=0 for N=0"
                ),
                "classifier_positive_layers": [
                    QUALITY_PARETO_CORE,
                    QUALITY_NEAR_5,
                ],
                "classifier_hard_negative_layer": QUALITY_TRANSITION,
                "ordinary_negative_layer": QUALITY_FAR_ORDINARY,
                "regression_targets": ["R1", "T_0.02_math", "J_wc"],
                "prediction_is_not_proof": True,
            }
        )
        return payload


FROZEN_STEP57_POLICY: Final[Step57TrainingDataPolicy] = Step57TrainingDataPolicy()


@dataclass(frozen=True, slots=True)
class N7SamplingPlanRow:
    configuration_id: str
    edge_budget: int
    topology_count: int
    pareto_core_count: int
    near_5_count: int
    near_10_count: int
    high_quality_count: int
    transition_count: int
    far_ordinary_count: int
    far_ordinary_quota: int
    selected_count: int

    @property
    def condition_id(self) -> str:
        return f"{self.configuration_id}_M{self.edge_budget:03d}"

    def to_payload(self) -> dict[str, object]:
        return {
            **asdict(self),
            "condition_id": self.condition_id,
            "far_ordinary_inclusion_probability": (
                0.0
                if self.far_ordinary_count == 0
                else self.far_ordinary_quota / self.far_ordinary_count
            ),
        }


def far_ordinary_quota(
    population_count: int,
    *,
    policy: Step57TrainingDataPolicy = FROZEN_STEP57_POLICY,
) -> int:
    """Return the frozen B_balanced ordinary-control quota for one stratum."""

    if type(population_count) is not int or population_count < 0:
        raise ValueError("population_count must be a non-negative integer.")
    if population_count == 0:
        return 0
    requested = max(
        policy.far_ordinary_base_quota,
        math.ceil(policy.far_ordinary_sqrt_scale * math.sqrt(population_count)),
    )
    return min(population_count, requested)


def normalize_topology_id(value: object) -> str:
    """Normalize formal SHA-256 topology identities to lowercase hex strings."""

    if isinstance(value, str):
        normalized = value.strip().lower()
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) != 32:
            raise ValueError("Binary topology_id must contain exactly 32 bytes.")
        normalized = raw.hex()
    elif hasattr(value, "tobytes"):
        raw = value.tobytes()
        if len(raw) != 32:
            raise ValueError("Binary topology_id must contain exactly 32 bytes.")
        normalized = raw.hex()
    else:
        raise TypeError(f"Unsupported topology_id type: {type(value)!r}")
    if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
        raise ValueError("topology_id must be a complete SHA-256 hex digest.")
    return normalized


def topology_id_sampling_key(value: object) -> bytes:
    """Return the formal SHA-256 digest itself as the deterministic sample key."""

    return bytes.fromhex(normalize_topology_id(value))


def _full_sha256_lex_order(values: Sequence[object]) -> np.ndarray:
    """Exact lexicographic order of complete SHA-256 identities."""

    count = len(values)
    if count == 0:
        return np.empty(0, dtype=np.int64)
    normalized = [topology_id_sampling_key(value) for value in values]
    blob = b"".join(normalized)
    words = np.frombuffer(blob, dtype=">u8").reshape(count, 4)
    return np.lexsort((words[:, 3], words[:, 2], words[:, 1], words[:, 0]))


def deterministic_smallest_topology_ids(
    values: Sequence[object],
    quota: int,
) -> tuple[str, ...]:
    """Return exactly the smallest formal SHA-256 identities under frozen order."""

    if type(quota) is not int or quota < 0:
        raise ValueError("quota must be a non-negative integer.")
    if quota > len(values):
        raise ValueError("quota cannot exceed available identities.")
    if quota == 0:
        return ()
    order = _full_sha256_lex_order(values)[:quota]
    normalized = [normalize_topology_id(value) for value in values]
    return tuple(normalized[int(index)] for index in order)


def quality_layers_from_masks(
    core: Sequence[bool],
    near_5: Sequence[bool],
    near_10: Sequence[bool],
) -> np.ndarray:
    """Convert nested exact signature masks into frozen Step57 quality labels."""

    core_array = np.asarray(core, dtype=bool)
    near_5_array = np.asarray(near_5, dtype=bool)
    near_10_array = np.asarray(near_10, dtype=bool)
    if not (
        core_array.shape == near_5_array.shape == near_10_array.shape
        and core_array.ndim == 1
    ):
        raise ValueError("Quality masks must be aligned one-dimensional arrays.")
    if bool(np.any(core_array & near_5_array)) or bool(np.any(core_array & near_10_array)):
        raise ValueError("Pareto core must be excluded from near-Pareto masks.")
    if bool(np.any(near_5_array & ~near_10_array)):
        raise ValueError("Frozen 5% near layer must be nested inside the 10% layer.")
    labels = np.full(core_array.size, QUALITY_FAR_ORDINARY, dtype=object)
    labels[near_10_array] = QUALITY_TRANSITION
    labels[near_5_array] = QUALITY_NEAR_5
    labels[core_array] = QUALITY_PARETO_CORE
    return labels


def build_n7_sampling_plan(summary: pd.DataFrame) -> pd.DataFrame:
    """Build and validate the frozen seven-node three-zone sampling plan."""

    required = {
        "node_count",
        "configuration_id",
        "edge_budget",
        "topology_count",
        "pareto_core_topology_count",
        "near_pareto_topology_count",
        "relative_regret",
    }
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"Near-Pareto summary is missing columns: {sorted(missing)}")
    rows_5 = summary.loc[
        (summary["node_count"].astype(int) == 7)
        & np.isclose(summary["relative_regret"].astype(float), 0.05)
    ].copy()
    rows_10 = summary.loc[
        (summary["node_count"].astype(int) == 7)
        & np.isclose(summary["relative_regret"].astype(float), 0.10)
    ].copy()
    keys = ["configuration_id", "edge_budget"]
    rows_5 = rows_5.sort_values(keys, kind="stable").set_index(keys)
    rows_10 = rows_10.sort_values(keys, kind="stable").set_index(keys)
    if not rows_5.index.equals(rows_10.index):
        raise RuntimeError("5% and 10% condition sets differ.")
    if len(rows_5) != EXPECTED_N7_CONDITION_COUNT:
        raise RuntimeError("Seven-node fixed-condition coverage changed.")
    if not (
        rows_5["topology_count"].astype(int).to_numpy()
        == rows_10["topology_count"].astype(int).to_numpy()
    ).all():
        raise RuntimeError("Condition population counts changed across thresholds.")
    if not (
        rows_5["pareto_core_topology_count"].astype(int).to_numpy()
        == rows_10["pareto_core_topology_count"].astype(int).to_numpy()
    ).all():
        raise RuntimeError("Pareto core changed across sensitivity thresholds.")

    plan_rows: list[N7SamplingPlanRow] = []
    for key in rows_5.index:
        five = rows_5.loc[key]
        ten = rows_10.loc[key]
        topology_count = int(five["topology_count"])
        pareto_core = int(five["pareto_core_topology_count"])
        near_5 = int(five["near_pareto_topology_count"])
        near_10 = int(ten["near_pareto_topology_count"])
        if near_10 < near_5:
            raise RuntimeError("10% near-Pareto count is smaller than the 5% count.")
        high_quality = pareto_core + near_5
        transition = near_10 - near_5
        far = topology_count - pareto_core - near_10
        if far < 0:
            raise RuntimeError("Quality-zone counts exceed condition population.")
        quota = far_ordinary_quota(far)
        plan_rows.append(
            N7SamplingPlanRow(
                configuration_id=str(key[0]),
                edge_budget=int(key[1]),
                topology_count=topology_count,
                pareto_core_count=pareto_core,
                near_5_count=near_5,
                near_10_count=near_10,
                high_quality_count=high_quality,
                transition_count=transition,
                far_ordinary_count=far,
                far_ordinary_quota=quota,
                selected_count=high_quality + transition + quota,
            )
        )
    frame = pd.DataFrame(row.to_payload() for row in plan_rows)
    expected_totals = {
        "topology_count": EXPECTED_EXACT_TOPOLOGY_COUNTS[7],
        "pareto_core_count": EXPECTED_N7_PARETO_CORE_COUNT,
        "near_5_count": EXPECTED_N7_NEAR_5_COUNT,
        "near_10_count": EXPECTED_N7_NEAR_10_COUNT,
        "high_quality_count": EXPECTED_N7_HIGH_QUALITY_COUNT,
        "transition_count": EXPECTED_N7_TRANSITION_COUNT,
        "far_ordinary_count": EXPECTED_N7_FAR_ORDINARY_COUNT,
        "far_ordinary_quota": EXPECTED_N7_SAMPLED_FAR_ORDINARY_COUNT,
        "selected_count": EXPECTED_N7_SELECTED_COUNT,
    }
    for column, expected in expected_totals.items():
        actual = int(frame[column].sum())
        if actual != expected:
            raise RuntimeError(
                f"Seven-node sampling-plan {column} changed: {actual} != {expected}."
            )
    return frame.sort_values(
        ["configuration_id", "edge_budget"], kind="stable"
    ).reset_index(drop=True)


def detect_locked_holdout_paths(project_root: str | Path) -> tuple[str, ...]:
    """List data/result paths that look like eleven-node truth without opening them."""

    root = Path(project_root).resolve()
    matches: list[str] = []
    for base_relative in ("data", "results"):
        base = root / base_relative
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            if any(pattern.search(relative) for pattern in _HOLDOUT_PATH_PATTERNS):
                matches.append(relative)
    return tuple(sorted(set(matches)))


def assert_eleven_node_holdout_locked(project_root: str | Path) -> None:
    """Fail closed if potential eleven-node truth is present in data/results."""

    matches = detect_locked_holdout_paths(project_root)
    if matches:
        preview = ", ".join(matches[:5])
        raise RuntimeError(
            "Step57 v2 holdout lock refused to proceed because potential eleven-node "
            f"truth paths exist: {preview}"
        )


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected one JSON object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _policy_payload_matches_file(project_root: Path) -> str:
    path = project_root / POLICY_RELATIVE_PATH
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = _read_json(path)
    expected = FROZEN_STEP57_POLICY.to_payload()
    if payload != expected:
        raise RuntimeError("Installed Step57 policy JSON differs from frozen source contract.")
    return _sha256_file(path)


def _require_runtime_interfaces() -> dict[str, object]:
    """Validate existing sealed interfaces without changing them."""

    from ooda_topology.cross_scale import ground_truth as ground_truth_module
    from ooda_topology.cross_scale.ml import ML_FEATURE_NAMES
    from ooda_topology.cross_scale.near_pareto import (
        FROZEN_NEAR_PARETO_POLICY,
        NEAR_PARETO_POLICY_VERSION,
    )
    from ooda_topology.property_discovery.feature_registry import (
        build_scalar_feature_registry,
    )
    from ooda_topology.property_discovery.graph_features import (
        compute_scalar_topology_features,
    )
    from ooda_topology.search.seven_node_formal_library_pareto import (
        expand_canonical_mask_edges,
        topology_digest_from_canonical_mask,
    )

    if NEAR_PARETO_POLICY_VERSION != "near-pareto-policy-1.0.0":
        raise RuntimeError("Frozen Step55 near-Pareto policy version changed.")
    if not math.isclose(
        FROZEN_NEAR_PARETO_POLICY.maximum_settling_relative_regret,
        FROZEN_NEAR_RELATIVE_REGRET,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise RuntimeError("Frozen Step55 near-Pareto threshold changed.")
    if FROZEN_NEAR_PARETO_POLICY.maximum_survival_count_regret != 1:
        raise RuntimeError("Frozen Step55 survival regret changed.")
    for private_name in ("_core_signature_indices", "_near_mask"):
        if not hasattr(ground_truth_module, private_name):
            raise RuntimeError(
                f"Required sealed Step55 ground-truth helper disappeared: {private_name}"
            )
    scalar_names = tuple(
        definition.feature_name for definition in build_scalar_feature_registry()
    )
    if len(scalar_names) == 0 or len(set(scalar_names)) != len(scalar_names):
        raise RuntimeError("Scalar target-free feature registry is invalid.")
    missing_ml = [name for name in ML_FEATURE_NAMES[7:] if name not in scalar_names]
    if missing_ml:
        raise RuntimeError(
            "Frozen Step55 ML structural feature subset is absent from scalar registry: "
            f"{missing_ml}"
        )
    return {
        "scalar_feature_count": len(scalar_names),
        "scalar_feature_names": list(scalar_names),
        "ml_feature_count": len(ML_FEATURE_NAMES),
        "ml_feature_names": list(ML_FEATURE_NAMES),
        "graph_feature_callable": compute_scalar_topology_features.__name__,
        "seven_node_edge_decoder": expand_canonical_mask_edges.__name__,
        "seven_node_identity_rebuilder": topology_digest_from_canonical_mask.__name__,
    }


def preflight_step57_training_data(project_root: str | Path) -> dict[str, object]:
    """Read-only source/policy/leakage preflight before materialization."""

    from ooda_topology.cross_scale.ground_truth import discover_ground_truth_conditions

    root = Path(project_root).resolve()
    assert_eleven_node_holdout_locked(root)
    policy_sha256 = _policy_payload_matches_file(root)
    interfaces = _require_runtime_interfaces()

    near_summary_path = (
        root / "results/tables/step55_near_pareto_ground_truth_summary.parquet"
    )
    near_audit_path = root / "results/logs/step55_near_pareto_ground_truth_audit.json"
    if not near_summary_path.is_file() or not near_audit_path.is_file():
        raise FileNotFoundError("Step55 exact near-Pareto evidence is missing.")
    near_audit = _read_json(near_audit_path)
    if not bool(near_audit.get("step55_near_pareto_ground_truth_4_7_complete")):
        raise RuntimeError("Step55 4--7 near-Pareto validation is not complete.")
    if near_audit.get("near_pareto_policy_version") != "near-pareto-policy-1.0.0":
        raise RuntimeError("Step55 near-Pareto evidence policy changed.")
    if not math.isclose(
        float(near_audit.get("frozen_relative_regret", -1.0)),
        FROZEN_NEAR_RELATIVE_REGRET,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise RuntimeError("Step55 frozen near-Pareto evidence threshold changed.")

    summary = pd.read_parquet(near_summary_path)
    n7_plan = build_n7_sampling_plan(summary)
    condition_counts: dict[str, int] = {}
    topology_counts: dict[str, int] = {}
    for node_count in PRIMARY_EXACT_SCALES:
        conditions = discover_ground_truth_conditions(root, node_count)
        condition_counts[str(node_count)] = len(conditions)
        total = sum(condition.topology_count for condition in conditions)
        topology_counts[str(node_count)] = total
        if total != EXPECTED_EXACT_TOPOLOGY_COUNTS[node_count]:
            raise RuntimeError(
                f"Formal exact topology count changed for node_count={node_count}."
            )

    for node_count in (4, 5, 6):
        edge_path = (
            root
            / "data/topology_library"
            / f"node_count={node_count}"
            / "topology_edges.parquet"
        )
        if not edge_path.is_file():
            raise FileNotFoundError(edge_path)

    unified_path = (
        root
        / "data/topology_library/step55_unified_4_9_v1/layered_topologies.parquet"
    )
    if not unified_path.is_file():
        raise FileNotFoundError(unified_path)
    auxiliary = pd.read_parquet(
        unified_path,
        columns=["node_count", "strict_metrics_authoritative"],
    )
    auxiliary_counts: dict[str, int] = {}
    for node_count, expected in EXPECTED_AUXILIARY_STRICT_COUNTS.items():
        selected = auxiliary.loc[auxiliary["node_count"].astype(int) == node_count]
        count = len(selected)
        auxiliary_counts[str(node_count)] = count
        if count != expected:
            raise RuntimeError(
                f"Step55 auxiliary strict row count changed for node_count={node_count}."
            )
        if not selected["strict_metrics_authoritative"].astype(bool).all():
            raise RuntimeError("Auxiliary archive contains non-authoritative strict rows.")
    if bool((auxiliary["node_count"].astype(int) == 11).any()):
        raise RuntimeError("Unified Step55 archive unexpectedly contains eleven-node rows.")

    return {
        "preflight_complete": True,
        "builder_version": STEP57_TRAINING_DATA_BUILDER_VERSION,
        "policy_version": STEP57_TRAINING_DATA_POLICY_VERSION,
        "schema_version": STEP57_TRAINING_DATA_SCHEMA_VERSION,
        "policy_sha256": policy_sha256,
        "eleven_node_holdout_locked": True,
        "eleven_node_truth_paths_detected": 0,
        "primary_exact_condition_counts": condition_counts,
        "primary_exact_topology_counts": topology_counts,
        "n7_sampling_plan_condition_count": len(n7_plan),
        "n7_high_quality_count": int(n7_plan["high_quality_count"].sum()),
        "n7_transition_count": int(n7_plan["transition_count"].sum()),
        "n7_sampled_far_ordinary_count": int(n7_plan["far_ordinary_quota"].sum()),
        "n7_selected_count": int(n7_plan["selected_count"].sum()),
        "expected_primary_selected_count": EXPECTED_PRIMARY_EXACT_SELECTED_COUNT,
        "auxiliary_strict_counts": auxiliary_counts,
        "weighted_composite_score_used": False,
        "strict_metrics_authoritative": True,
        **interfaces,
    }


def _atomic_dataframe_write(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        if destination.suffix == ".parquet":
            frame.to_parquet(temporary, index=False, engine="pyarrow")
        elif destination.suffix == ".csv":
            frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        else:
            raise ValueError(f"Unsupported dataframe destination: {destination}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json_write(payload: Mapping[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _configuration_map(node_count: int) -> dict[str, object]:
    from ooda_topology.core import build_configuration_id, iter_ooda_configurations

    return {
        build_configuration_id(configuration): configuration
        for configuration in iter_ooda_configurations(node_count)
    }


def _signature_label_frame(condition: object) -> pd.DataFrame:
    """Recover exact Pareto/5%/10% labels on unique objective signatures."""

    from ooda_topology.cross_scale import ground_truth as ground_truth_module
    from ooda_topology.cross_scale.ground_truth import load_condition_objective_signatures
    from ooda_topology.cross_scale.near_pareto import FROZEN_NEAR_PARETO_POLICY

    signatures = load_condition_objective_signatures(condition)
    core_indices = ground_truth_module._core_signature_indices(condition, signatures)
    core = np.zeros(len(signatures), dtype=bool)
    core[core_indices] = True
    near_5 = ground_truth_module._near_mask(
        signatures,
        core_indices,
        maximum_survival_count_regret=(
            FROZEN_NEAR_PARETO_POLICY.maximum_survival_count_regret
        ),
        relative_regret=FROZEN_NEAR_RELATIVE_REGRET,
    )
    near_10 = ground_truth_module._near_mask(
        signatures,
        core_indices,
        maximum_survival_count_regret=(
            FROZEN_NEAR_PARETO_POLICY.maximum_survival_count_regret
        ),
        relative_regret=TRANSITION_NEAR_RELATIVE_REGRET,
    )
    labels = signatures.copy()
    labels["objective_signature_ordinal"] = np.arange(1, len(labels) + 1, dtype=np.int64)
    labels["quality_layer"] = quality_layers_from_masks(core, near_5, near_10)
    labels["is_high_quality_target"] = labels["quality_layer"].isin(
        [QUALITY_PARETO_CORE, QUALITY_NEAR_5]
    )
    labels["is_hard_negative"] = labels["quality_layer"].eq(QUALITY_TRANSITION)
    return labels.rename(columns={"topology_multiplicity": "objective_signature_multiplicity"})


def _rename_objectives(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(
        columns={
            "single_edge_survive_count": "survival_numerator",
            "single_edge_survival_total": "survival_denominator",
            "settling_time_math_eps_0_02": "settling_time",
        }
    )


def _join_signature_labels(frame: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    label_columns = list(_OBJECTIVE_KEYS) + [
        "objective_signature_multiplicity",
        "objective_signature_ordinal",
        "quality_layer",
        "is_high_quality_target",
        "is_hard_negative",
    ]
    joined = frame.merge(
        labels[label_columns],
        on=list(_OBJECTIVE_KEYS),
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if joined["quality_layer"].isna().any():
        raise RuntimeError("A formal topology failed exact objective-signature recovery.")
    return joined


def _optional_existing_columns(names: Iterable[str]) -> list[str]:
    candidates = (
        "readable_id",
        "topology_ordinal",
        "canonical_mask",
        "is_configuration_pareto",
        "is_global_pareto",
        "is_node_size_main",
        "is_configuration_fastest",
    )
    available = set(names)
    return [column for column in candidates if column in available]


def _read_small_scale_master(root: Path, node_count: int) -> pd.DataFrame:
    import pyarrow.parquet as pq

    path = root / f"data/topology_library/node_count={node_count}/topology_master.parquet"
    parquet = pq.ParquetFile(path)
    required = ["topology_id", "configuration_id", "edge_count", *_SOURCE_OBJECTIVE_COLUMNS]
    missing = [column for column in required if column not in parquet.schema_arrow.names]
    if missing:
        raise RuntimeError(f"Small-scale master schema is missing columns: {missing}")
    columns = list(
        dict.fromkeys(required + _optional_existing_columns(parquet.schema_arrow.names))
    )
    frame = parquet.read(columns=columns).to_pandas()
    frame["topology_id"] = frame["topology_id"].map(normalize_topology_id)
    return frame


def _edge_column(names: Sequence[str], candidates: Sequence[str], label: str) -> str:
    for candidate in candidates:
        if candidate in names:
            return candidate
    raise RuntimeError(f"Unable to identify {label} column in topology_edges schema.")


def _load_small_scale_edge_index(
    root: Path,
    node_count: int,
) -> dict[str, tuple[tuple[str, str], ...]]:
    import pyarrow.parquet as pq

    path = root / f"data/topology_library/node_count={node_count}/topology_edges.parquet"
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    if "topology_id" not in names:
        raise RuntimeError("topology_edges is missing topology_id.")
    source_column = _edge_column(
        names,
        ("source_node", "source", "sender_node"),
        "edge source",
    )
    target_column = _edge_column(
        names,
        ("target_node", "target", "receiver_node"),
        "edge target",
    )
    columns = ["topology_id", source_column, target_column]
    if "edge_index" in names:
        columns.append("edge_index")
    frame = parquet.read(columns=columns).to_pandas()
    frame["topology_id"] = frame["topology_id"].map(normalize_topology_id)
    if "edge_index" in frame.columns:
        frame = frame.sort_values(["topology_id", "edge_index"], kind="stable")
    else:
        frame = frame.sort_values(
            ["topology_id", source_column, target_column], kind="stable"
        )
    result: dict[str, tuple[tuple[str, str], ...]] = {}
    for topology_id, group in frame.groupby("topology_id", sort=False):
        result[str(topology_id)] = tuple(
            (str(source), str(target))
            for source, target in zip(
                group[source_column], group[target_column], strict=True
            )
        )
    return result


def _normalize_primary_rows(
    frame: pd.DataFrame,
    *,
    node_count: int,
    configuration_id: str,
    edge_budget: int,
    source_topology_count: int,
    far_population_count: int,
    far_quota: int,
) -> pd.DataFrame:
    result = frame.copy()
    result["topology_id"] = result["topology_id"].map(normalize_topology_id)
    result["node_count"] = int(node_count)
    result["configuration_id"] = str(configuration_id)
    result["edge_budget"] = int(edge_budget)
    result["source_condition_topology_count"] = int(source_topology_count)
    result["dataset_role"] = "PRIMARY_EXACT"
    result["quality_label_scope"] = "exact_complete_fixed_condition"
    result["classifier_target_eligible"] = True
    result["primary_regression_eligible"] = True
    result["strict_metrics_authoritative"] = True
    result["sampling_policy_version"] = STEP57_TRAINING_DATA_POLICY_VERSION
    result["sampling_order"] = FROZEN_STEP57_POLICY.ordinary_sampling_order
    result["sampling_rank"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["inclusion_probability"] = 1.0
    result["population_weight"] = 1.0
    far_mask = result["quality_layer"].eq(QUALITY_FAR_ORDINARY)
    if bool(far_mask.any()):
        if far_population_count <= 0 or far_quota <= 0:
            raise RuntimeError("Selected far-ordinary rows have an invalid sampling plan.")
        ordered = result.loc[far_mask, "topology_id"].sort_values(kind="stable")
        rank_by_id = {
            str(topology_id): index + 1 for index, topology_id in enumerate(ordered)
        }
        result.loc[far_mask, "sampling_rank"] = result.loc[far_mask, "topology_id"].map(
            rank_by_id
        )
        probability = far_quota / far_population_count
        result.loc[far_mask, "inclusion_probability"] = probability
        result.loc[far_mask, "population_weight"] = 1.0 / probability
    result["single_edge_failure_retention_R1"] = (
        result["survival_numerator"].astype(float)
        / result["survival_denominator"].astype(float)
    )
    if bool((result["settling_time"].astype(float) <= 0.0).any()):
        raise RuntimeError("Strict settling time must be positive.")
    if bool((result["worst_case_error_energy"].astype(float) <= 0.0).any()):
        raise RuntimeError("Strict worst-case error energy must be positive.")
    result["target_robustness_loss"] = 1.0 - result[
        "single_edge_failure_retention_R1"
    ]
    result["target_log_settling"] = np.log(result["settling_time"].astype(float))
    result["target_log_energy"] = np.log(
        result["worst_case_error_energy"].astype(float)
    )
    return result


def _select_n7_condition_rows(
    condition: object,
    labels: pd.DataFrame,
    plan_row: Mapping[str, object],
) -> pd.DataFrame:
    import pyarrow.parquet as pq

    required = ["topology_id", "canonical_mask", *_SOURCE_OBJECTIVE_COLUMNS]
    retained_parts: list[pd.DataFrame] = []
    far_pool: pd.DataFrame | None = None
    quota = int(plan_row["far_ordinary_quota"])
    total_seen = 0
    for path in condition.source_files:
        parquet = pq.ParquetFile(path)
        missing = [column for column in required if column not in parquet.schema_arrow.names]
        if missing:
            raise RuntimeError(f"Seven-node master schema is missing columns: {missing}")
        columns = list(
            dict.fromkeys(required + _optional_existing_columns(parquet.schema_arrow.names))
        )
        for batch in parquet.iter_batches(batch_size=65_536, columns=columns):
            frame = _rename_objectives(batch.to_pandas())
            total_seen += len(frame)
            joined = _join_signature_labels(frame, labels)
            priority = joined["quality_layer"].isin(
                [QUALITY_PARETO_CORE, QUALITY_NEAR_5, QUALITY_TRANSITION]
            )
            if bool(priority.any()):
                retained_parts.append(joined.loc[priority].copy())
            if quota > 0:
                far = joined.loc[joined["quality_layer"].eq(QUALITY_FAR_ORDINARY)].copy()
                if not far.empty:
                    order = _full_sha256_lex_order(far["topology_id"].tolist())
                    far = far.iloc[order[: min(quota, len(far))]].copy()
                    if far_pool is None:
                        far_pool = far
                    else:
                        combined = pd.concat((far_pool, far), ignore_index=True)
                        order = _full_sha256_lex_order(combined["topology_id"].tolist())
                        far_pool = combined.iloc[
                            order[: min(quota, len(combined))]
                        ].copy()
    if total_seen != condition.topology_count:
        raise RuntimeError("Seven-node source-row coverage changed during recovery.")
    if far_pool is not None:
        retained_parts.append(far_pool)
    if not retained_parts:
        raise RuntimeError("Seven-node fixed condition produced no retained rows.")
    selected = pd.concat(retained_parts, ignore_index=True)
    selected["topology_id"] = selected["topology_id"].map(normalize_topology_id)
    if selected["topology_id"].duplicated().any():
        raise RuntimeError("Seven-node selected identities are not unique.")
    expected = int(plan_row["selected_count"])
    if len(selected) != expected:
        raise RuntimeError(
            f"Seven-node selected count changed for {condition.condition_id}: "
            f"{len(selected)} != {expected}."
        )
    layer_counts = selected["quality_layer"].value_counts()
    expected_by_layer = {
        QUALITY_PARETO_CORE: int(plan_row["pareto_core_count"]),
        QUALITY_NEAR_5: int(plan_row["near_5_count"]),
        QUALITY_TRANSITION: int(plan_row["transition_count"]),
        QUALITY_FAR_ORDINARY: int(plan_row["far_ordinary_quota"]),
    }
    for layer, expected_count in expected_by_layer.items():
        if int(layer_counts.get(layer, 0)) != expected_count:
            raise RuntimeError(
                f"Seven-node quality-layer recovery changed for {condition.condition_id}: "
                f"{layer}."
            )
    return selected


def _scalar_feature_names() -> tuple[str, ...]:
    from ooda_topology.property_discovery.feature_registry import (
        build_scalar_feature_registry,
    )

    names = tuple(definition.feature_name for definition in build_scalar_feature_registry())
    if len(names) != len(set(names)) or not names:
        raise RuntimeError("Scalar feature registry is invalid.")
    return names


def _enrich_target_free_features(
    frame: pd.DataFrame,
    configuration: object,
    *,
    edge_index: Mapping[str, tuple[tuple[str, str], ...]] | None,
) -> pd.DataFrame:
    from ooda_topology.core import generate_allowed_edges
    from ooda_topology.cross_scale.ml import ML_FEATURE_NAMES
    from ooda_topology.property_discovery.graph_features import (
        compute_scalar_topology_features,
    )
    from ooda_topology.search.seven_node_formal_library_pareto import (
        expand_canonical_mask_edges,
    )

    scalar_names = _scalar_feature_names()
    allowed_count = len(generate_allowed_edges(configuration))
    node_count = int(configuration.node_count)
    condition_values = {
        "node_count": float(node_count),
        "observe_fraction": configuration.observe / node_count,
        "orient_fraction": configuration.orient / node_count,
        "decide_fraction": configuration.decide / node_count,
        "act_fraction": configuration.act / node_count,
        "edge_budget_per_follower": None,
        "edge_density_allowed": None,
    }
    output = frame.copy()
    output["configuration_tuple"] = ",".join(
        str(value) for value in configuration.configuration_tuple
    )
    feature_rows: list[dict[str, float]] = []
    canonical_edges_json: list[str] = []
    for position, row in enumerate(output.itertuples(index=False), start=1):
        topology_id = str(row.topology_id)
        edge_budget = int(row.edge_budget)
        if edge_index is None:
            canonical_mask = int(row.canonical_mask)
            edges = expand_canonical_mask_edges(configuration, canonical_mask)
        else:
            edges = edge_index.get(topology_id)
            if edges is None:
                raise RuntimeError(f"Missing topology_edges record for {topology_id}.")
        if len(edges) != edge_budget:
            raise RuntimeError("Recovered canonical edge count differs from edge budget.")
        values = compute_scalar_topology_features(configuration, edges)
        if set(values) != set(scalar_names):
            raise RuntimeError("Scalar target-free feature schema changed.")
        row_features = {name: float(values[name]) for name in scalar_names}
        row_features.update(condition_values)
        row_features["edge_budget_per_follower"] = edge_budget / (node_count - 1)
        row_features["edge_density_allowed"] = edge_budget / allowed_count
        for name in ML_FEATURE_NAMES[7:]:
            if name not in row_features:
                raise RuntimeError(f"Frozen ML structural feature is missing: {name}")
        feature_rows.append(row_features)
        canonical_edges_json.append(
            json.dumps([list(edge) for edge in edges], separators=(",", ":"))
        )
        if position % 5_000 == 0 or position == len(output):
            print(
                f"Step57 feature enrichment {position}/{len(output)} "
                f"for {output.iloc[0]['configuration_id']}",
                flush=True,
            )
    features = pd.DataFrame(feature_rows)
    if not bool(np.isfinite(features.to_numpy(dtype=float)).all()):
        raise RuntimeError("Target-free feature materialization produced non-finite values.")
    output["canonical_edges_json"] = canonical_edges_json
    for column in features.columns:
        output[column] = features[column].to_numpy()
    return output


def _condition_checkpoint_contract(
    *,
    policy_sha256: str,
    source_manifest_sha256: str,
    condition_id: str,
) -> dict[str, object]:
    return {
        "builder_version": STEP57_TRAINING_DATA_BUILDER_VERSION,
        "policy_version": STEP57_TRAINING_DATA_POLICY_VERSION,
        "policy_sha256": policy_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "condition_id": condition_id,
    }


def _normalize_checkpoint_frame(frame: pd.DataFrame) -> pd.DataFrame:
    from ooda_topology.cross_scale.ml import ML_FEATURE_NAMES

    result = frame.copy()
    if "readable_id" not in result.columns:
        result["readable_id"] = pd.Series(pd.NA, index=result.index, dtype="string")
    else:
        result["readable_id"] = result["readable_id"].astype("string")
    if "topology_ordinal" not in result.columns:
        result["topology_ordinal"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    else:
        result["topology_ordinal"] = result["topology_ordinal"].astype("Int64")
    if "canonical_mask" not in result.columns:
        result["canonical_mask"] = pd.Series(pd.NA, index=result.index, dtype="UInt64")
    else:
        result["canonical_mask"] = result["canonical_mask"].astype("UInt64")
    for column in (
        "is_configuration_pareto",
        "is_global_pareto",
        "is_node_size_main",
        "is_configuration_fastest",
    ):
        if column not in result.columns:
            result[column] = pd.Series(pd.NA, index=result.index, dtype="boolean")
        else:
            result[column] = result[column].astype("boolean")
    result["sampling_rank"] = result["sampling_rank"].astype("Int64")
    result["node_count"] = result["node_count"].astype("int64")
    result["edge_budget"] = result["edge_budget"].astype("int64")
    result["survival_numerator"] = result["survival_numerator"].astype("int64")
    result["survival_denominator"] = result["survival_denominator"].astype("int64")
    result["objective_signature_multiplicity"] = result[
        "objective_signature_multiplicity"
    ].astype("int64")
    result["objective_signature_ordinal"] = result[
        "objective_signature_ordinal"
    ].astype("int64")

    metadata_columns = [
        "topology_id",
        "readable_id",
        "node_count",
        "configuration_id",
        "configuration_tuple",
        "edge_budget",
        "canonical_mask",
        "topology_ordinal",
        "canonical_edges_json",
        "survival_numerator",
        "survival_denominator",
        "single_edge_failure_retention_R1",
        "settling_time",
        "worst_case_error_energy",
        "target_robustness_loss",
        "target_log_settling",
        "target_log_energy",
        "quality_layer",
        "is_high_quality_target",
        "is_hard_negative",
        "objective_signature_multiplicity",
        "objective_signature_ordinal",
        "is_configuration_pareto",
        "is_global_pareto",
        "is_configuration_fastest",
        "is_node_size_main",
        "source_condition_topology_count",
        "dataset_role",
        "quality_label_scope",
        "classifier_target_eligible",
        "primary_regression_eligible",
        "strict_metrics_authoritative",
        "sampling_policy_version",
        "sampling_order",
        "sampling_rank",
        "inclusion_probability",
        "population_weight",
    ]
    scalar_names = list(_scalar_feature_names())
    extra_ml_names = [
        name
        for name in ML_FEATURE_NAMES
        if name not in scalar_names and name not in metadata_columns
    ]
    ordered_columns = metadata_columns + scalar_names + extra_ml_names
    missing = [column for column in ordered_columns if column not in result.columns]
    if missing:
        raise RuntimeError(f"Step57 checkpoint schema is missing columns: {missing}")
    return (
        result.loc[:, ordered_columns]
        .sort_values("topology_id", kind="stable")
        .reset_index(drop=True)
    )


def _materialize_primary_conditions(
    root: Path,
    *,
    preflight: Mapping[str, object],
    n7_plan: pd.DataFrame,
) -> tuple[list[Path], list[dict[str, object]], int, int]:
    from ooda_topology.cross_scale.ground_truth import discover_ground_truth_conditions
    from ooda_topology.cross_scale.validation import _verify_formal_master_sources

    checkpoint_root = root / CHECKPOINT_ROOT_RELATIVE_PATH
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    source_manifest_hashes = _verify_formal_master_sources(root)
    policy_sha256 = str(preflight["policy_sha256"])
    plan_by_condition = n7_plan.set_index("condition_id").to_dict(orient="index")
    paths: list[Path] = []
    audits: list[dict[str, object]] = []
    computed = 0
    resumed = 0

    for node_count in PRIMARY_EXACT_SCALES:
        configurations = _configuration_map(node_count)
        small_master = None
        small_edge_index = None
        if node_count <= 6:
            small_master = _read_small_scale_master(root, node_count)
            small_edge_index = _load_small_scale_edge_index(root, node_count)
        conditions = discover_ground_truth_conditions(root, node_count)
        for position, condition in enumerate(conditions, start=1):
            table_path = checkpoint_root / f"{condition.condition_id}.parquet"
            audit_path = checkpoint_root / f"{condition.condition_id}.json"
            contract = _condition_checkpoint_contract(
                policy_sha256=policy_sha256,
                source_manifest_sha256=source_manifest_hashes[node_count],
                condition_id=condition.condition_id,
            )
            restored = False
            if table_path.is_file() and audit_path.is_file():
                audit_payload = _read_json(audit_path)
                if (
                    audit_payload.get("checkpoint_contract") == contract
                    and audit_payload.get("completion_status") == "complete"
                    and audit_payload.get("table_sha256") == _sha256_file(table_path)
                ):
                    frame = pd.read_parquet(table_path)
                    restored = True
                    resumed += 1
            if not restored:
                labels = _signature_label_frame(condition)
                configuration = configurations.get(condition.configuration_id)
                if configuration is None:
                    raise RuntimeError("Unable to resolve formal OODA configuration.")
                if node_count <= 6:
                    assert small_master is not None
                    source = small_master.loc[
                        (
                            small_master["configuration_id"].astype(str)
                            == condition.configuration_id
                        )
                        & (small_master["edge_count"].astype(int) == condition.edge_budget)
                    ].copy()
                    if len(source) != condition.topology_count:
                        raise RuntimeError("Small-scale fixed-condition source coverage changed.")
                    source = _rename_objectives(source)
                    selected = _join_signature_labels(source, labels)
                    far_population = int(
                        selected["quality_layer"].eq(QUALITY_FAR_ORDINARY).sum()
                    )
                    frame = _normalize_primary_rows(
                        selected,
                        node_count=node_count,
                        configuration_id=condition.configuration_id,
                        edge_budget=condition.edge_budget,
                        source_topology_count=condition.topology_count,
                        far_population_count=far_population,
                        far_quota=far_population,
                    )
                    frame = _enrich_target_free_features(
                        frame,
                        configuration,
                        edge_index=small_edge_index,
                    )
                else:
                    plan_row = plan_by_condition.get(condition.condition_id)
                    if plan_row is None:
                        raise RuntimeError("Seven-node condition is absent from frozen plan.")
                    selected = _select_n7_condition_rows(condition, labels, plan_row)
                    frame = _normalize_primary_rows(
                        selected,
                        node_count=node_count,
                        configuration_id=condition.configuration_id,
                        edge_budget=condition.edge_budget,
                        source_topology_count=condition.topology_count,
                        far_population_count=int(plan_row["far_ordinary_count"]),
                        far_quota=int(plan_row["far_ordinary_quota"]),
                    )
                    frame = _enrich_target_free_features(
                        frame,
                        configuration,
                        edge_index=None,
                    )
                frame = _normalize_checkpoint_frame(frame)
                if frame["topology_id"].duplicated().any():
                    raise RuntimeError("Condition output contains duplicate topology identities.")
                _atomic_dataframe_write(frame, table_path)
                audit_payload = {
                    "checkpoint_contract": contract,
                    "completion_status": "complete",
                    "node_count": node_count,
                    "configuration_id": condition.configuration_id,
                    "edge_budget": condition.edge_budget,
                    "source_topology_count": condition.topology_count,
                    "selected_row_count": len(frame),
                    "quality_layer_counts": {
                        key: int(value)
                        for key, value in frame["quality_layer"].value_counts().items()
                    },
                    "table_sha256": _sha256_file(table_path),
                }
                _atomic_json_write(audit_payload, audit_path)
                computed += 1
            paths.append(table_path)
            audits.append(audit_payload)
            print(
                f"Step57 primary n={node_count} condition {position}/{len(conditions)} "
                f"computed={computed} resumed={resumed}",
                flush=True,
            )
        del small_master
        del small_edge_index
    return paths, audits, computed, resumed


def _combine_parquet_tables(paths: Sequence[Path], destination: Path) -> int:
    import pyarrow.parquet as pq

    if not paths:
        raise ValueError("At least one parquet source is required.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.unlink(missing_ok=True)
    writer = None
    expected_schema = None
    total_rows = 0
    try:
        for path in paths:
            table = pq.read_table(path)
            if writer is None:
                expected_schema = table.schema
                writer = pq.ParquetWriter(temporary, expected_schema, compression="zstd")
            elif table.schema != expected_schema:
                raise RuntimeError("Condition checkpoint schemas differ.")
            writer.write_table(table)
            total_rows += table.num_rows
        assert writer is not None
        writer.close()
        writer = None
        os.replace(temporary, destination)
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    return total_rows


def _configuration_from_tuple(value: str) -> object:
    from ooda_topology.core import OODAConfiguration

    parts = tuple(int(part) for part in value.split(","))
    if len(parts) != 4:
        raise ValueError(f"Malformed OODA configuration tuple: {value}")
    return OODAConfiguration(*parts)


def _materialize_auxiliary(root: Path, destination: Path) -> pd.DataFrame:
    unified_path = (
        root
        / "data/topology_library/step55_unified_4_9_v1/layered_topologies.parquet"
    )
    source = pd.read_parquet(unified_path)
    source = source.loc[source["node_count"].astype(int).isin(AUXILIARY_STRICT_SCALES)].copy()
    counts = source.groupby("node_count", sort=True).size().to_dict()
    if counts != EXPECTED_AUXILIARY_STRICT_COUNTS:
        raise RuntimeError("Auxiliary strict archive counts changed.")
    if source["canonical_edges_json"].isna().any():
        raise RuntimeError("Auxiliary strict rows require explicit canonical edges.")
    rows: list[pd.DataFrame] = []
    for configuration_tuple, group in source.groupby("configuration_tuple", sort=True):
        configuration = _configuration_from_tuple(str(configuration_tuple))
        group = group.copy()
        group = group.rename(
            columns={
                "settling_time": "strict_settling_time_T_0.02_math_source",
                "worst_case_error_energy": "worst_case_error_energy_J_wc_source",
            }
        )
        group["settling_time"] = group["strict_settling_time_T_0.02_math_source"].astype(float)
        group["worst_case_error_energy"] = group[
            "worst_case_error_energy_J_wc_source"
        ].astype(float)
        group["survival_numerator"] = group["survival_numerator"].astype(int)
        group["survival_denominator"] = group["survival_denominator"].astype(int)
        group["topology_id"] = group["topology_id"].map(normalize_topology_id)
        group["dataset_role"] = "AUXILIARY_STRICT"
        group["quality_label_scope"] = "selected_archive_only"
        group["classifier_target_eligible"] = False
        group["primary_regression_eligible"] = False
        group["strict_metrics_authoritative"] = True
        group["sampling_policy_version"] = "source_archive_selection"
        group["sampling_order"] = "not_population_reconstructible"
        group["sampling_rank"] = pd.Series(pd.NA, index=group.index, dtype="Int64")
        group["inclusion_probability"] = np.nan
        group["population_weight"] = np.nan
        group["is_high_quality_target"] = pd.Series(pd.NA, index=group.index, dtype="boolean")
        group["is_hard_negative"] = pd.Series(pd.NA, index=group.index, dtype="boolean")
        group["objective_signature_multiplicity"] = pd.Series(
            pd.NA, index=group.index, dtype="Int64"
        )
        group["objective_signature_ordinal"] = pd.Series(
            pd.NA, index=group.index, dtype="Int64"
        )
        group["single_edge_failure_retention_R1"] = (
            group["survival_numerator"].astype(float)
            / group["survival_denominator"].astype(float)
        )
        group["target_robustness_loss"] = 1.0 - group[
            "single_edge_failure_retention_R1"
        ]
        group["target_log_settling"] = np.log(group["settling_time"].astype(float))
        group["target_log_energy"] = np.log(group["worst_case_error_energy"].astype(float))
        scalar_names = _scalar_feature_names()
        feature_records: list[dict[str, float]] = []
        from ooda_topology.core import generate_allowed_edges
        from ooda_topology.cross_scale.ml import ML_FEATURE_NAMES
        from ooda_topology.property_discovery.graph_features import (
            compute_scalar_topology_features,
        )

        allowed_count = len(generate_allowed_edges(configuration))
        for row in group.itertuples(index=False):
            edges = tuple(
                tuple(edge) for edge in json.loads(str(row.canonical_edges_json))
            )
            values = compute_scalar_topology_features(configuration, edges)
            features = {name: float(values[name]) for name in scalar_names}
            node_count = int(configuration.node_count)
            features.update(
                {
                    "node_count": float(node_count),
                    "observe_fraction": configuration.observe / node_count,
                    "orient_fraction": configuration.orient / node_count,
                    "decide_fraction": configuration.decide / node_count,
                    "act_fraction": configuration.act / node_count,
                    "edge_budget_per_follower": int(row.edge_budget) / (node_count - 1),
                    "edge_density_allowed": int(row.edge_budget) / allowed_count,
                }
            )
            if any(name not in features for name in ML_FEATURE_NAMES):
                raise RuntimeError("Auxiliary ML baseline feature recovery is incomplete.")
            feature_records.append(features)
        feature_frame = pd.DataFrame(feature_records, index=group.index)
        for column in feature_frame.columns:
            group[column] = feature_frame[column].to_numpy()
        rows.append(group)
    output = pd.concat(rows, ignore_index=True).sort_values(
        ["node_count", "configuration_id", "edge_budget", "topology_id"],
        kind="stable",
    ).reset_index(drop=True)
    _atomic_dataframe_write(output, destination)
    return output


def _build_condition_index(primary: pd.DataFrame, n7_plan: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        primary.groupby(["node_count", "configuration_id", "edge_budget"], sort=True)
        .agg(
            selected_row_count=("topology_id", "size"),
            source_topology_count=("source_condition_topology_count", "first"),
            pareto_core_count=(
                "quality_layer",
                lambda values: int((values == QUALITY_PARETO_CORE).sum()),
            ),
            near_5_count=(
                "quality_layer",
                lambda values: int((values == QUALITY_NEAR_5).sum()),
            ),
            transition_count=(
                "quality_layer",
                lambda values: int((values == QUALITY_TRANSITION).sum()),
            ),
            sampled_far_ordinary_count=(
                "quality_layer",
                lambda values: int((values == QUALITY_FAR_ORDINARY).sum()),
            ),
        )
        .reset_index()
    )
    grouped["sampling_policy_version"] = STEP57_TRAINING_DATA_POLICY_VERSION
    grouped["schema_version"] = STEP57_TRAINING_DATA_SCHEMA_VERSION
    plan_keys = ["configuration_id", "edge_budget"]
    plan = n7_plan[
        plan_keys
        + [
            "far_ordinary_count",
            "far_ordinary_quota",
            "far_ordinary_inclusion_probability",
        ]
    ].copy()
    n7 = grouped.loc[grouped["node_count"].astype(int) == 7].merge(
        plan,
        on=plan_keys,
        how="left",
        validate="one_to_one",
    )
    small = grouped.loc[grouped["node_count"].astype(int) <= 6].copy()
    small["far_ordinary_count"] = small["sampled_far_ordinary_count"]
    small["far_ordinary_quota"] = small["sampled_far_ordinary_count"]
    small["far_ordinary_inclusion_probability"] = np.where(
        small["far_ordinary_count"] > 0, 1.0, 0.0
    )
    result = pd.concat((small, n7), ignore_index=True).sort_values(
        ["node_count", "configuration_id", "edge_budget"], kind="stable"
    ).reset_index(drop=True)
    return result


def materialize_step57_training_data(project_root: str | Path) -> dict[str, object]:
    """Execute checkpointed Step57 v2 data materialization after read-only preflight."""

    root = Path(project_root).resolve()
    started = perf_counter()
    preflight = preflight_step57_training_data(root)
    summary_source = pd.read_parquet(
        root / "results/tables/step55_near_pareto_ground_truth_summary.parquet"
    )
    n7_plan = build_n7_sampling_plan(summary_source)

    condition_paths, condition_audits, computed, resumed = _materialize_primary_conditions(
        root,
        preflight=preflight,
        n7_plan=n7_plan,
    )
    primary_path = root / PRIMARY_DATASET_RELATIVE_PATH
    primary_count = _combine_parquet_tables(condition_paths, primary_path)
    if primary_count != EXPECTED_PRIMARY_EXACT_SELECTED_COUNT:
        raise RuntimeError("Primary exact Step57 selected-row count changed.")
    primary = pd.read_parquet(primary_path)
    if primary["topology_id"].duplicated().any():
        raise RuntimeError("Primary Step57 dataset contains duplicate topology identities.")
    if set(primary["node_count"].astype(int).unique()) != set(PRIMARY_EXACT_SCALES):
        raise RuntimeError("Primary Step57 scale coverage changed.")

    auxiliary_path = root / AUXILIARY_DATASET_RELATIVE_PATH
    auxiliary = _materialize_auxiliary(root, auxiliary_path)
    if set(auxiliary["node_count"].astype(int).unique()) != set(AUXILIARY_STRICT_SCALES):
        raise RuntimeError("Auxiliary Step57 scale coverage changed.")

    condition_index = _build_condition_index(primary, n7_plan)
    condition_index_path = root / CONDITION_INDEX_RELATIVE_PATH
    _atomic_dataframe_write(condition_index, condition_index_path)

    summary = pd.DataFrame(
        [
            {
                "dataset_role": "PRIMARY_EXACT",
                "node_count": node_count,
                "row_count": int((primary["node_count"].astype(int) == node_count).sum()),
                "population_inference_supported": True,
                "strict_metrics_authoritative": True,
                "default_primary_fit_eligible": True,
            }
            for node_count in PRIMARY_EXACT_SCALES
        ]
        + [
            {
                "dataset_role": "AUXILIARY_STRICT",
                "node_count": node_count,
                "row_count": int((auxiliary["node_count"].astype(int) == node_count).sum()),
                "population_inference_supported": False,
                "strict_metrics_authoritative": True,
                "default_primary_fit_eligible": False,
            }
            for node_count in AUXILIARY_STRICT_SCALES
        ]
        + [
            {
                "dataset_role": "HOLDOUT_LOCKED",
                "node_count": 11,
                "row_count": 0,
                "population_inference_supported": False,
                "strict_metrics_authoritative": False,
                "default_primary_fit_eligible": False,
            }
        ]
    )
    summary_path = root / SUMMARY_RELATIVE_PATH
    _atomic_dataframe_write(summary, summary_path)

    assert_eleven_node_holdout_locked(root)
    audit = {
        "completion_status": "complete",
        "builder_version": STEP57_TRAINING_DATA_BUILDER_VERSION,
        "policy_version": STEP57_TRAINING_DATA_POLICY_VERSION,
        "schema_version": STEP57_TRAINING_DATA_SCHEMA_VERSION,
        "preflight": preflight,
        "condition_checkpoint_count": len(condition_paths),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "primary_exact_row_count": len(primary),
        "primary_exact_expected_row_count": EXPECTED_PRIMARY_EXACT_SELECTED_COUNT,
        "primary_exact_by_scale": {
            str(node_count): int(
                (primary["node_count"].astype(int) == node_count).sum()
            )
            for node_count in PRIMARY_EXACT_SCALES
        },
        "n7_quality_layer_counts": {
            key: int(value)
            for key, value in primary.loc[
                primary["node_count"].astype(int) == 7, "quality_layer"
            ].value_counts().items()
        },
        "auxiliary_strict_row_count": len(auxiliary),
        "auxiliary_strict_by_scale": {
            str(node_count): int(
                (auxiliary["node_count"].astype(int) == node_count).sum()
            )
            for node_count in AUXILIARY_STRICT_SCALES
        },
        "primary_population_weights_available": True,
        "auxiliary_population_weights_available": False,
        "eleven_node_holdout_locked": True,
        "eleven_node_truth_accessed": False,
        "weighted_composite_score_used": False,
        "strict_metrics_authoritative": True,
        "formal_source_libraries_modified": False,
        "elapsed_seconds": perf_counter() - started,
    }
    audit_path = root / AUDIT_RELATIVE_PATH
    _atomic_json_write(audit, audit_path)

    artifacts = [
        Path(PRIMARY_DATASET_RELATIVE_PATH),
        Path(AUXILIARY_DATASET_RELATIVE_PATH),
        Path(CONDITION_INDEX_RELATIVE_PATH),
        Path(SUMMARY_RELATIVE_PATH),
        Path(AUDIT_RELATIVE_PATH),
        Path(POLICY_RELATIVE_PATH),
        Path("src/ooda_topology/cross_scale/step57_training_data_v2.py"),
        Path("scripts/materialize_step57_training_data_v2.py"),
        Path("tests/test_step57_training_data_v2.py"),
        Path("docs/STEP57_V2_TRAINING_DATA.md"),
    ]
    manifest = {
        "manifest_version": "1.0.0",
        "builder_version": STEP57_TRAINING_DATA_BUILDER_VERSION,
        "policy_version": STEP57_TRAINING_DATA_POLICY_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": {
            path.as_posix(): _sha256_file(root / path)
            for path in artifacts
        },
        "condition_checkpoint_count": len(condition_paths),
        "condition_checkpoint_table_hashes": {
            path.name: _sha256_file(path) for path in condition_paths
        },
        "eleven_node_holdout_locked": True,
        "formal_source_libraries_modified": False,
    }
    manifest_path = root / MANIFEST_RELATIVE_PATH
    _atomic_json_write(manifest, manifest_path)
    return {
        "completion_status": "complete",
        "builder_version": STEP57_TRAINING_DATA_BUILDER_VERSION,
        "policy_version": STEP57_TRAINING_DATA_POLICY_VERSION,
        "primary_exact_row_count": len(primary),
        "auxiliary_strict_row_count": len(auxiliary),
        "computed_checkpoint_count": computed,
        "resumed_checkpoint_count": resumed,
        "primary_path": str(primary_path),
        "auxiliary_path": str(auxiliary_path),
        "condition_index_path": str(condition_index_path),
        "summary_path": str(summary_path),
        "audit_path": str(audit_path),
        "manifest_path": str(manifest_path),
        "elapsed_seconds": audit["elapsed_seconds"],
    }


__all__ = [
    "AUXILIARY_STRICT_SCALES",
    "EXPECTED_N7_SELECTED_COUNT",
    "EXPECTED_PRIMARY_EXACT_SELECTED_COUNT",
    "FROZEN_STEP57_POLICY",
    "HOLDOUT_LOCKED_SCALES",
    "PRIMARY_EXACT_SCALES",
    "QUALITY_FAR_ORDINARY",
    "QUALITY_NEAR_5",
    "QUALITY_PARETO_CORE",
    "QUALITY_TRANSITION",
    "STEP57_TRAINING_DATA_BUILDER_VERSION",
    "STEP57_TRAINING_DATA_POLICY_VERSION",
    "STEP57_TRAINING_DATA_SCHEMA_VERSION",
    "Step57TrainingDataPolicy",
    "assert_eleven_node_holdout_locked",
    "build_n7_sampling_plan",
    "detect_locked_holdout_paths",
    "deterministic_smallest_topology_ids",
    "far_ordinary_quota",
    "materialize_step57_training_data",
    "normalize_topology_id",
    "preflight_step57_training_data",
    "quality_layers_from_masks",
]
