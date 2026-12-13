"""Serializable per-objective Predictor v2 correction for Step58.1."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import exp
from typing import Final, Mapping, Sequence

import numpy as np

from ooda_topology.cross_scale.protocol import PredictedObjectiveMetrics
from ooda_topology.predictor_v2.model import PredictorV2Model


HYBRID_MODEL_VERSION: Final[str] = "step58.1-per-objective-hybrid-1.0.0"
OBJECTIVE_NAMES: Final[tuple[str, ...]] = ("R1", "T_0.02_math", "J_wc")
HEAD_NAMES: Final[tuple[str, ...]] = ("baseline_17", "extended_41")


def select_objective_heads_minimax(
    transformed_rmse: Mapping[str, Sequence[Sequence[float]]],
) -> tuple[str, str, str]:
    """Select each head by minimum worst-scale RMSE, tie-breaking to baseline."""

    if set(transformed_rmse) != set(HEAD_NAMES):
        raise ValueError("Both frozen Step58 candidate heads are required.")
    arrays = {
        name: np.asarray(transformed_rmse[name], dtype=np.float64)
        for name in HEAD_NAMES
    }
    if any(array.shape != (2, 3) for array in arrays.values()):
        raise ValueError("RMSE evidence must cover n6/n7 and three objectives.")
    if any(not bool(np.isfinite(array).all()) for array in arrays.values()):
        raise ValueError("RMSE evidence must be finite.")
    selected: list[str] = []
    for objective in range(3):
        baseline = float(arrays["baseline_17"][:, objective].max())
        extended = float(arrays["extended_41"][:, objective].max())
        selected.append("extended_41" if extended < baseline else "baseline_17")
    return tuple(selected)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class PerObjectivePredictor:
    """Compose objective columns from two independently auditable ridge heads."""

    baseline_model: PredictorV2Model
    extended_model: PredictorV2Model
    source_by_objective: tuple[str, str, str]
    residual_q90: tuple[float, float, float]
    version: str = HYBRID_MODEL_VERSION

    def __post_init__(self) -> None:
        if any(source not in HEAD_NAMES for source in self.source_by_objective):
            raise ValueError("Unknown per-objective source head.")
        if self.baseline_model.train_node_counts != self.extended_model.train_node_counts:
            raise ValueError("Child heads must use identical training scales.")
        if any(value < 0.0 or not np.isfinite(value) for value in self.residual_q90):
            raise ValueError("Residual quantiles must be finite and non-negative.")
        if self.version != HYBRID_MODEL_VERSION:
            raise ValueError("Unexpected per-objective model version.")

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (*self.baseline_model.feature_names, *self.extended_model.feature_names)
            )
        )

    @property
    def train_node_counts(self) -> tuple[int, ...]:
        return self.baseline_model.train_node_counts

    def core_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "objective_names": list(OBJECTIVE_NAMES),
            "source_by_objective": list(self.source_by_objective),
            "feature_names": list(self.feature_names),
            "train_node_counts": list(self.train_node_counts),
            "residual_q90": list(self.residual_q90),
            "baseline_model": self.baseline_model.core_payload(),
            "baseline_model_id": self.baseline_model.model_id,
            "extended_model": self.extended_model.core_payload(),
            "extended_model_id": self.extended_model.model_id,
            "strict_evaluator_is_final_authority": True,
            "weighted_composite_score_used": False,
        }

    @property
    def model_id(self) -> str:
        payload = json.dumps(
            self.core_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()

    def _child_features(
        self, features: np.ndarray, names: Sequence[str]
    ) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError("Hybrid prediction feature matrix has the wrong shape.")
        positions = {name: index for index, name in enumerate(self.feature_names)}
        return matrix[:, [positions[name] for name in names]]

    def predict_transformed(self, features: np.ndarray) -> np.ndarray:
        baseline = self.baseline_model.predict_transformed(
            self._child_features(features, self.baseline_model.feature_names)
        )
        extended = self.extended_model.predict_transformed(
            self._child_features(features, self.extended_model.feature_names)
        )
        result = np.empty_like(baseline)
        for objective, source in enumerate(self.source_by_objective):
            child = extended if source == "extended_41" else baseline
            result[:, objective] = child[:, objective]
        if not bool(np.isfinite(result).all()):
            raise RuntimeError("Per-objective model produced non-finite predictions.")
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

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> PerObjectivePredictor:
        if payload.get("version") != HYBRID_MODEL_VERSION:
            raise ValueError("Unexpected per-objective model version.")
        baseline = PredictorV2Model.from_payload(payload["baseline_model"])  # type: ignore[arg-type]
        extended = PredictorV2Model.from_payload(payload["extended_model"])  # type: ignore[arg-type]
        model = cls(
            baseline_model=baseline,
            extended_model=extended,
            source_by_objective=tuple(
                str(value) for value in payload["source_by_objective"]
            ),  # type: ignore[arg-type]
            residual_q90=tuple(float(value) for value in payload["residual_q90"]),  # type: ignore[arg-type]
            version=str(payload["version"]),
        )
        if model.baseline_model.model_id != payload.get("baseline_model_id"):
            raise ValueError("Serialized baseline child model ID changed.")
        if model.extended_model.model_id != payload.get("extended_model_id"):
            raise ValueError("Serialized extended child model ID changed.")
        return model


__all__ = [
    "HEAD_NAMES",
    "HYBRID_MODEL_VERSION",
    "OBJECTIVE_NAMES",
    "PerObjectivePredictor",
    "select_objective_heads_minimax",
]
