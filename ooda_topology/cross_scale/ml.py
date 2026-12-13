"""Leakage-safe lightweight ML ranking primitives for Step55."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import exp, log
from typing import Final, Sequence

import numpy as np

from ooda_topology.core import generate_allowed_edges
from ooda_topology.cross_scale.baselines import RuleFeatureRecord
from ooda_topology.cross_scale.protocol import (
    GenerationCondition,
    PredictedObjectiveMetrics,
    StrictObjectiveMetrics,
)
from ooda_topology.cross_scale.replay import StrictEvaluatedCandidate


ML_PROTOCOL_VERSION: Final[str] = "step55-ml-protocol-1.0.0"
RIDGE_MODEL_VERSION: Final[str] = "cross-scale-ridge-ranker-1.0.0"
RIDGE_ALPHA: Final[float] = 1.0
ML_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "node_count",
    "observe_fraction",
    "orient_fraction",
    "decide_fraction",
    "act_fraction",
    "edge_budget_per_follower",
    "edge_density_allowed",
    "root_outgoing_edge_share",
    "root_distance_max",
    "grounded_offdiagonal_frobenius_per_sqrt_follower",
    "root_distance_mean",
    "grounded_inverse_frobenius_per_sqrt_follower",
    "grounded_condition_number_2",
    "grounded_symmetric_part_eigen_min",
    "grounded_singular_min",
    "grounded_inverse_norm_2",
    "follower_out_degree_mean",
)


def ml_feature_matrix(
    condition: GenerationCondition,
    records: Sequence[RuleFeatureRecord],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Build the frozen target-free feature matrix in identity order."""

    if not records or len({record.topology_id for record in records}) != len(records):
        raise ValueError("records must be non-empty and identity-unique.")
    configuration = condition.configuration
    node_count = condition.node_count
    allowed_count = len(generate_allowed_edges(configuration))
    condition_values = (
        float(node_count),
        configuration.observe / node_count,
        configuration.orient / node_count,
        configuration.decide / node_count,
        configuration.act / node_count,
        condition.edge_budget / (node_count - 1),
        condition.edge_budget / allowed_count,
    )
    rows = []
    ids = []
    for record in records:
        ids.append(record.topology_id)
        rows.append(
            condition_values
            + tuple(float(getattr(record, name)) for name in ML_FEATURE_NAMES[7:])
        )
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape != (len(records), len(ML_FEATURE_NAMES)):
        raise RuntimeError("Frozen ML feature matrix shape changed.")
    if not bool(np.isfinite(matrix).all()):
        raise RuntimeError("Frozen ML features must be finite.")
    return tuple(ids), matrix


def transformed_targets(
    evaluated: Sequence[StrictEvaluatedCandidate],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Transform strict objectives into three minimized regression targets."""

    if not evaluated or len({item.topology_id for item in evaluated}) != len(evaluated):
        raise ValueError("evaluated must be non-empty and identity-unique.")
    ids = tuple(item.topology_id for item in evaluated)
    matrix = np.asarray(
        [
            (
                1.0 - float(item.metrics.r1),
                log(item.metrics.settling_time),
                log(item.metrics.worst_case_error_energy),
            )
            for item in evaluated
        ],
        dtype=np.float64,
    )
    if not bool(np.isfinite(matrix).all()):
        raise RuntimeError("Transformed strict targets must be finite.")
    return ids, matrix


def _tuples(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(value) for value in row) for row in matrix)


@dataclass(frozen=True, slots=True)
class RidgeObjectiveModel:
    """Serializable standardized multi-output ridge model."""

    train_node_counts: tuple[int, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    target_mean: tuple[float, ...]
    target_scale: tuple[float, ...]
    coefficients: tuple[tuple[float, ...], ...]
    training_row_count: int
    alpha: float = RIDGE_ALPHA
    version: str = RIDGE_MODEL_VERSION

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.train_node_counts))) != self.train_node_counts:
            raise ValueError("train_node_counts must be sorted and unique.")
        if len(self.feature_mean) != len(ML_FEATURE_NAMES):
            raise ValueError("Model feature schema changed.")
        if len(self.feature_scale) != len(ML_FEATURE_NAMES):
            raise ValueError("Model feature scaling schema changed.")
        if len(self.target_mean) != 3 or len(self.target_scale) != 3:
            raise ValueError("Model target schema changed.")
        if len(self.coefficients) != len(ML_FEATURE_NAMES) or any(
            len(row) != 3 for row in self.coefficients
        ):
            raise ValueError("Model coefficient shape changed.")
        values = np.asarray(
            self.feature_mean
            + self.feature_scale
            + self.target_mean
            + self.target_scale
            + tuple(value for row in self.coefficients for value in row),
            dtype=np.float64,
        )
        if not bool(np.isfinite(values).all()) or any(
            value <= 0.0 for value in self.feature_scale + self.target_scale
        ):
            raise ValueError("Model parameters must be finite with positive scales.")
        if self.training_row_count < 2 or self.alpha <= 0.0:
            raise ValueError("Model training coverage or ridge alpha is invalid.")

    def core_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "protocol_version": ML_PROTOCOL_VERSION,
            "train_node_counts": list(self.train_node_counts),
            "feature_names": list(ML_FEATURE_NAMES),
            "feature_mean": list(self.feature_mean),
            "feature_scale": list(self.feature_scale),
            "target_names": ["1-R1", "log_T", "log_J"],
            "target_mean": list(self.target_mean),
            "target_scale": list(self.target_scale),
            "coefficients": [list(row) for row in self.coefficients],
            "training_row_count": self.training_row_count,
            "alpha": self.alpha,
            "weighted_composite_score_used": False,
        }

    @property
    def model_id(self) -> str:
        encoded = json.dumps(
            self.core_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(encoded).hexdigest()

    def predict_transformed(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(ML_FEATURE_NAMES):
            raise ValueError("Prediction feature matrix has the wrong shape.")
        standardized = (
            matrix - np.asarray(self.feature_mean)
        ) / np.asarray(self.feature_scale)
        prediction = standardized @ np.asarray(self.coefficients)
        prediction = prediction * np.asarray(self.target_scale) + np.asarray(
            self.target_mean
        )
        if not bool(np.isfinite(prediction).all()):
            raise RuntimeError("Ridge model produced non-finite predictions.")
        return prediction

    def predict(self, features: np.ndarray) -> tuple[PredictedObjectiveMetrics, ...]:
        transformed = self.predict_transformed(features)
        return tuple(
            PredictedObjectiveMetrics(
                r1=float(np.clip(1.0 - row[0], 0.0, 1.0)),
                settling_time=float(exp(np.clip(row[1], -50.0, 50.0))),
                worst_case_error_energy=float(exp(np.clip(row[2], -50.0, 50.0))),
                model_id=self.model_id,
            )
            for row in transformed
        )

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> RidgeObjectiveModel:
        if payload.get("version") != RIDGE_MODEL_VERSION:
            raise ValueError("Unexpected ridge model version.")
        if tuple(payload.get("feature_names", ())) != ML_FEATURE_NAMES:
            raise ValueError("Serialized ridge feature schema changed.")
        return cls(
            train_node_counts=tuple(int(value) for value in payload["train_node_counts"]),
            feature_mean=tuple(float(value) for value in payload["feature_mean"]),
            feature_scale=tuple(float(value) for value in payload["feature_scale"]),
            target_mean=tuple(float(value) for value in payload["target_mean"]),
            target_scale=tuple(float(value) for value in payload["target_scale"]),
            coefficients=tuple(
                tuple(float(value) for value in row) for row in payload["coefficients"]
            ),
            training_row_count=int(payload["training_row_count"]),
            alpha=float(payload["alpha"]),
            version=str(payload["version"]),
        )


def fit_ridge_objective_model(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    train_node_counts: Sequence[int],
    alpha: float = RIDGE_ALPHA,
) -> RidgeObjectiveModel:
    """Fit the frozen closed-form ridge model with no evaluation-scale tuning."""

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(ML_FEATURE_NAMES):
        raise ValueError("Training feature matrix has the wrong shape.")
    if y.shape != (len(x), 3) or len(x) < 2:
        raise ValueError("Training targets must cover enough rows and three objectives.")
    if not bool(np.isfinite(x).all()) or not bool(np.isfinite(y).all()):
        raise ValueError("Training matrices must be finite.")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive.")
    feature_mean = np.mean(x, axis=0)
    feature_scale = np.std(x, axis=0)
    feature_scale[feature_scale <= np.finfo(np.float64).eps] = 1.0
    target_mean = np.mean(y, axis=0)
    target_scale = np.std(y, axis=0)
    target_scale[target_scale <= np.finfo(np.float64).eps] = 1.0
    standardized_x = (x - feature_mean) / feature_scale
    standardized_y = (y - target_mean) / target_scale
    gram = standardized_x.T @ standardized_x
    coefficients = np.linalg.solve(
        gram + float(alpha) * np.eye(gram.shape[0]),
        standardized_x.T @ standardized_y,
    )
    return RidgeObjectiveModel(
        train_node_counts=tuple(sorted(set(int(value) for value in train_node_counts))),
        feature_mean=tuple(float(value) for value in feature_mean),
        feature_scale=tuple(float(value) for value in feature_scale),
        target_mean=tuple(float(value) for value in target_mean),
        target_scale=tuple(float(value) for value in target_scale),
        coefficients=_tuples(coefficients),
        training_row_count=len(x),
        alpha=float(alpha),
    )


def _predicted_fronts(costs: np.ndarray) -> tuple[tuple[int, ...], ...]:
    count = len(costs)
    dominates: list[list[int]] = [[] for _ in range(count)]
    dominated_count = np.zeros(count, dtype=np.int64)
    for left in range(count):
        for right in range(left + 1, count):
            left_dominates = bool(
                np.all(costs[left] <= costs[right])
                and np.any(costs[left] < costs[right])
            )
            right_dominates = bool(
                np.all(costs[right] <= costs[left])
                and np.any(costs[right] < costs[left])
            )
            if left_dominates:
                dominates[left].append(right)
                dominated_count[right] += 1
            elif right_dominates:
                dominates[right].append(left)
                dominated_count[left] += 1
    current = [index for index, value in enumerate(dominated_count) if value == 0]
    fronts: list[tuple[int, ...]] = []
    while current:
        fronts.append(tuple(current))
        following: list[int] = []
        for index in current:
            for dominated in dominates[index]:
                dominated_count[dominated] -= 1
                if dominated_count[dominated] == 0:
                    following.append(dominated)
        current = following
    if sum(map(len, fronts)) != count:
        raise RuntimeError("Predicted nondominated sorting lost candidates.")
    return tuple(fronts)


def _crowding(costs: np.ndarray, front: Sequence[int]) -> dict[int, float]:
    distances = {index: 0.0 for index in front}
    for objective in range(costs.shape[1]):
        ordered = sorted(front, key=lambda index: (costs[index, objective], index))
        distances[ordered[0]] = float("inf")
        distances[ordered[-1]] = float("inf")
        low = costs[ordered[0], objective]
        high = costs[ordered[-1], objective]
        if len(ordered) <= 2 or high <= low:
            continue
        for position in range(1, len(ordered) - 1):
            distances[ordered[position]] += float(
                (costs[ordered[position + 1], objective] - costs[ordered[position - 1], objective])
                / (high - low)
            )
    return distances


def rank_ml_predictions(
    topology_ids: Sequence[str],
    predictions: Sequence[PredictedObjectiveMetrics],
) -> tuple[str, ...]:
    """Rank predicted Pareto layers without collapsing objectives to one score."""

    ids = tuple(topology_ids)
    if not ids or len(ids) != len(set(ids)) or len(ids) != len(predictions):
        raise ValueError("ML ranking requires aligned unique identities and predictions.")
    costs = np.asarray(
        [
            (1.0 - item.r1, item.settling_time, item.worst_case_error_energy)
            for item in predictions
        ],
        dtype=np.float64,
    )
    ranked: list[str] = []
    for front in _predicted_fronts(costs):
        crowding = _crowding(costs, front)
        ordered = sorted(front, key=lambda index: (-crowding[index], ids[index]))
        ranked.extend(ids[index] for index in ordered)
    return tuple(ranked)


def strict_metrics_from_transformed(row: Sequence[float], edge_count: int) -> StrictObjectiveMetrics:
    """Test helper for a valid strict metric projection from transformed values."""

    robustness_loss, log_settling, log_energy = map(float, row)
    numerator = int(round((1.0 - robustness_loss) * edge_count))
    return StrictObjectiveMetrics(
        edge_count=edge_count,
        survival_numerator=max(0, min(edge_count, numerator)),
        survival_denominator=edge_count,
        settling_time=exp(log_settling),
        worst_case_error_energy=exp(log_energy),
    )


__all__ = [
    "ML_FEATURE_NAMES",
    "ML_PROTOCOL_VERSION",
    "RIDGE_ALPHA",
    "RIDGE_MODEL_VERSION",
    "RidgeObjectiveModel",
    "fit_ridge_objective_model",
    "ml_feature_matrix",
    "rank_ml_predictions",
    "transformed_targets",
]
