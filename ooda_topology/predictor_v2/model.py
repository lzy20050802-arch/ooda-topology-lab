"""Auditable variable-schema multi-output ridge model for Predictor v2."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import exp
from typing import Final, Sequence

import numpy as np

from ooda_topology.cross_scale.protocol import PredictedObjectiveMetrics


MODEL_VERSION: Final[str] = "step58-weighted-ridge-1.0.0"


def _matrix_tuples(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(value) for value in row) for row in matrix)


@dataclass(frozen=True, slots=True)
class PredictorV2Model:
    feature_names: tuple[str, ...]
    train_node_counts: tuple[int, ...]
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    target_mean: tuple[float, float, float]
    target_scale: tuple[float, float, float]
    coefficients: tuple[tuple[float, float, float], ...]
    training_row_count: int
    alpha: float
    residual_q90: tuple[float, float, float] = (0.0, 0.0, 0.0)
    version: str = MODEL_VERSION

    def __post_init__(self) -> None:
        width = len(self.feature_names)
        if not self.feature_names or len(set(self.feature_names)) != width:
            raise ValueError("feature_names must be non-empty and unique.")
        if tuple(sorted(set(self.train_node_counts))) != self.train_node_counts:
            raise ValueError("train_node_counts must be sorted and unique.")
        if len(self.feature_mean) != width or len(self.feature_scale) != width:
            raise ValueError("Feature parameter width changed.")
        if len(self.coefficients) != width or any(len(row) != 3 for row in self.coefficients):
            raise ValueError("Coefficient shape changed.")
        values = np.asarray(
            self.feature_mean
            + self.feature_scale
            + self.target_mean
            + self.target_scale
            + self.residual_q90
            + tuple(value for row in self.coefficients for value in row),
            dtype=np.float64,
        )
        if not bool(np.isfinite(values).all()):
            raise ValueError("Model values must be finite.")
        if any(value <= 0.0 for value in self.feature_scale + self.target_scale):
            raise ValueError("Standardization scales must be positive.")
        if any(value < 0.0 for value in self.residual_q90):
            raise ValueError("Residual intervals must be non-negative.")
        if self.training_row_count < 2 or self.alpha <= 0.0:
            raise ValueError("Training coverage or alpha is invalid.")

    def core_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "feature_names": list(self.feature_names),
            "train_node_counts": list(self.train_node_counts),
            "feature_mean": list(self.feature_mean),
            "feature_scale": list(self.feature_scale),
            "target_names": ["1-R1", "log_T_0.02_math", "log_J_wc"],
            "target_mean": list(self.target_mean),
            "target_scale": list(self.target_scale),
            "coefficients": [list(row) for row in self.coefficients],
            "training_row_count": self.training_row_count,
            "alpha": self.alpha,
            "residual_q90": list(self.residual_q90),
            "strict_evaluator_is_final_authority": True,
            "weighted_composite_score_used": False,
        }

    @property
    def model_id(self) -> str:
        payload = json.dumps(
            self.core_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()

    def predict_transformed(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError("Prediction feature matrix has the wrong shape.")
        standardized = (matrix - np.asarray(self.feature_mean)) / np.asarray(
            self.feature_scale
        )
        result = standardized @ np.asarray(self.coefficients)
        result = result * np.asarray(self.target_scale) + np.asarray(self.target_mean)
        if not bool(np.isfinite(result).all()):
            raise RuntimeError("Predictor v2 produced non-finite values.")
        return result

    def predict(self, features: np.ndarray) -> tuple[PredictedObjectiveMetrics, ...]:
        transformed = self.predict_transformed(features)
        return tuple(
            PredictedObjectiveMetrics(
                r1=float(np.clip(1.0 - row[0], 0.0, 1.0)),
                settling_time=float(exp(np.clip(row[1], -50.0, 50.0))),
                worst_case_error_energy=float(exp(np.clip(row[2], -50.0, 50.0))),
                model_id=self.model_id,
                uncertainty=self.residual_q90,
            )
            for row in transformed
        )

    def with_residual_q90(self, values: Sequence[float]) -> PredictorV2Model:
        interval = tuple(float(value) for value in values)
        if len(interval) != 3:
            raise ValueError("Three residual quantiles are required.")
        return replace(self, residual_q90=interval)

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> PredictorV2Model:
        if payload.get("version") != MODEL_VERSION:
            raise ValueError("Unexpected Predictor v2 model version.")
        return cls(
            feature_names=tuple(str(value) for value in payload["feature_names"]),
            train_node_counts=tuple(int(value) for value in payload["train_node_counts"]),
            feature_mean=tuple(float(value) for value in payload["feature_mean"]),
            feature_scale=tuple(float(value) for value in payload["feature_scale"]),
            target_mean=tuple(float(value) for value in payload["target_mean"]),  # type: ignore[arg-type]
            target_scale=tuple(float(value) for value in payload["target_scale"]),  # type: ignore[arg-type]
            coefficients=tuple(
                tuple(float(value) for value in row) for row in payload["coefficients"]
            ),  # type: ignore[arg-type]
            training_row_count=int(payload["training_row_count"]),
            alpha=float(payload["alpha"]),
            residual_q90=tuple(float(value) for value in payload["residual_q90"]),  # type: ignore[arg-type]
            version=str(payload["version"]),
        )


def fit_predictor_v2(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    feature_names: Sequence[str],
    train_node_counts: Sequence[int],
    sample_weight: np.ndarray | None = None,
    alpha: float = 1.0,
) -> PredictorV2Model:
    """Fit deterministic weighted ridge without evaluation-scale tuning."""

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    names = tuple(feature_names)
    if x.ndim != 2 or x.shape[1] != len(names) or y.shape != (len(x), 3):
        raise ValueError("Training matrix shapes do not match the feature schema.")
    if len(x) < 2 or not bool(np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Training matrices must be finite and contain two rows.")
    weights = (
        np.ones(len(x), dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    if weights.shape != (len(x),) or not bool(np.isfinite(weights).all()) or bool(
        (weights <= 0.0).any()
    ):
        raise ValueError("sample_weight must be finite, positive, and row-aligned.")
    normalized_weight = weights / weights.sum()
    feature_mean = np.sum(x * normalized_weight[:, None], axis=0)
    target_mean = np.sum(y * normalized_weight[:, None], axis=0)
    feature_scale = np.sqrt(
        np.sum(np.square(x - feature_mean) * normalized_weight[:, None], axis=0)
    )
    target_scale = np.sqrt(
        np.sum(np.square(y - target_mean) * normalized_weight[:, None], axis=0)
    )
    feature_scale[feature_scale <= np.finfo(np.float64).eps] = 1.0
    target_scale[target_scale <= np.finfo(np.float64).eps] = 1.0
    standardized_x = (x - feature_mean) / feature_scale
    standardized_y = (y - target_mean) / target_scale
    root_weight = np.sqrt(weights / np.mean(weights))[:, None]
    weighted_x = standardized_x * root_weight
    weighted_y = standardized_y * root_weight
    gram = weighted_x.T @ weighted_x
    coefficients = np.linalg.solve(
        gram + float(alpha) * np.eye(gram.shape[0]), weighted_x.T @ weighted_y
    )
    return PredictorV2Model(
        feature_names=names,
        train_node_counts=tuple(sorted(set(int(value) for value in train_node_counts))),
        feature_mean=tuple(float(value) for value in feature_mean),
        feature_scale=tuple(float(value) for value in feature_scale),
        target_mean=tuple(float(value) for value in target_mean),  # type: ignore[arg-type]
        target_scale=tuple(float(value) for value in target_scale),  # type: ignore[arg-type]
        coefficients=_matrix_tuples(coefficients),  # type: ignore[arg-type]
        training_row_count=len(x),
        alpha=float(alpha),
    )


__all__ = ["MODEL_VERSION", "PredictorV2Model", "fit_predictor_v2"]
