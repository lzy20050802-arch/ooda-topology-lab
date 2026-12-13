"""Leakage-safe progressive-size replay metrics under a strict budget."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log2
from typing import Final, Iterable, Literal, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from ooda_topology.cross_scale.protocol import StrictObjectiveMetrics, is_full_sha256


REPLAY_EVALUATION_VERSION: Final[str] = "progressive-replay-evaluation-1.0.0"
REPLAY_RELEVANCE: Final[dict[str, int]] = {
    "pareto_core": 2,
    "near_pareto": 1,
    "other": 0,
}
REPLAY_HYPERVOLUME_REFERENCE: Final[tuple[float, float, float]] = (1.05, 1.05, 1.05)


@dataclass(frozen=True, slots=True)
class ProgressiveReplayPlan:
    """One frozen train-size to evaluation-size replay boundary."""

    train_node_counts: tuple[int, ...]
    evaluation_node_count: int
    interpretation: Literal["ground_truth_replay", "retrospective_benchmark"]

    def __post_init__(self) -> None:
        if (
            not self.train_node_counts
            or tuple(sorted(set(self.train_node_counts))) != self.train_node_counts
            or any(type(value) is not int or value < 4 for value in self.train_node_counts)
        ):
            raise ValueError("train_node_counts must be sorted unique scales >= 4.")
        if (
            type(self.evaluation_node_count) is not int
            or max(self.train_node_counts) >= self.evaluation_node_count
        ):
            raise ValueError("evaluation scale must be larger than every training scale.")
        expected = {
            ((4, 5), 6): "ground_truth_replay",
            ((4, 5, 6), 7): "ground_truth_replay",
            ((4, 5, 6, 7), 8): "retrospective_benchmark",
        }
        if expected.get((self.train_node_counts, self.evaluation_node_count)) != (
            self.interpretation
        ):
            raise ValueError("Replay plan is not one of the frozen progressive-size stages.")


@dataclass(frozen=True, slots=True)
class ReplayTruthRecord:
    """Evaluator-only strict truth and frozen quality layer for one topology."""

    topology_id: str
    metrics: StrictObjectiveMetrics
    quality_layer: Literal["pareto_core", "near_pareto", "other"]

    def __post_init__(self) -> None:
        if not is_full_sha256(self.topology_id):
            raise ValueError("topology_id must be a complete lowercase SHA-256.")
        if self.quality_layer not in REPLAY_RELEVANCE:
            raise ValueError("Unexpected replay quality layer.")


@dataclass(frozen=True, slots=True)
class BudgetPoint:
    """Quality obtained after one cumulative number of strict evaluations."""

    strict_evaluations: int
    pareto_hits: int
    near_hits: int
    pareto_recall: float
    near_recall: float | None
    pareto_precision: float
    high_quality_precision: float
    ndcg: float
    hypervolume: float
    hypervolume_gap: float
    additive_epsilon: float
    truth_coverage: float


@dataclass(frozen=True, slots=True)
class ReplayEvaluation:
    """Evaluator-only result for one ranked list and strict budget."""

    truth_count: int
    truth_pareto_count: int
    truth_near_count: int
    ranked_count: int
    strict_budget: int
    evaluated_topology_ids: tuple[str, ...]
    budget_curve: tuple[BudgetPoint, ...]
    final: BudgetPoint
    version: str = REPLAY_EVALUATION_VERSION


@dataclass(frozen=True, slots=True)
class ObjectiveBounds:
    """Held-out-truth normalization bounds used only by replay evaluation."""

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.minimum) != 3 or len(self.maximum) != 3:
            raise ValueError("Objective bounds must contain R1-loss, T, and J.")
        if any(not isfinite(value) for value in self.minimum + self.maximum):
            raise ValueError("Objective bounds must be finite.")
        if any(low > high for low, high in zip(self.minimum, self.maximum)):
            raise ValueError("Every objective minimum must not exceed its maximum.")


@dataclass(frozen=True, slots=True)
class CompactReplayTruth:
    """Scalable truth: high-quality identities plus full-space metric bounds/count."""

    topology_count: int
    pareto_core: tuple[ReplayTruthRecord, ...]
    near_pareto: tuple[ReplayTruthRecord, ...]
    objective_bounds: ObjectiveBounds

    def __post_init__(self) -> None:
        if type(self.topology_count) is not int or self.topology_count <= 0:
            raise ValueError("topology_count must be a positive integer.")
        if not self.pareto_core:
            raise ValueError("Compact replay truth requires a Pareto core.")
        if any(record.quality_layer != "pareto_core" for record in self.pareto_core):
            raise ValueError("pareto_core contains a non-core record.")
        if any(record.quality_layer != "near_pareto" for record in self.near_pareto):
            raise ValueError("near_pareto contains a record from another layer.")
        records = self.pareto_core + self.near_pareto
        ids = [record.topology_id for record in records]
        if len(ids) != len(set(ids)):
            raise ValueError("Compact replay high-quality identities must be unique.")
        if len(records) > self.topology_count:
            raise ValueError("High-quality records exceed full truth topology count.")
        if len({record.metrics.edge_count for record in records}) != 1:
            raise ValueError("Compact replay truth must use one fixed edge budget.")

    @property
    def edge_budget(self) -> int:
        return self.pareto_core[0].metrics.edge_count


@dataclass(frozen=True, slots=True)
class StrictEvaluatedCandidate:
    """Ranked candidate after strict evaluation, without target-layer access."""

    topology_id: str
    metrics: StrictObjectiveMetrics

    def __post_init__(self) -> None:
        if not is_full_sha256(self.topology_id):
            raise ValueError("topology_id must be a complete lowercase SHA-256.")


def _truth_mapping(
    truth_records: Iterable[ReplayTruthRecord],
) -> dict[str, ReplayTruthRecord]:
    records = tuple(truth_records)
    if not records:
        raise ValueError("Replay truth cannot be empty.")
    mapping = {record.topology_id: record for record in records}
    if len(mapping) != len(records):
        raise ValueError("Replay truth contains duplicate topology IDs.")
    edge_counts = {record.metrics.edge_count for record in records}
    if len(edge_counts) != 1:
        raise ValueError("One replay query must use one fixed edge budget.")
    return mapping


def _normalized_minimized_objectives(
    records: Sequence[ReplayTruthRecord],
    *,
    bounds_from: Sequence[ReplayTruthRecord],
) -> np.ndarray:
    bounds = np.asarray(
        [
            (
                1.0 - float(record.metrics.r1),
                record.metrics.settling_time,
                record.metrics.worst_case_error_energy,
            )
            for record in bounds_from
        ],
        dtype=np.float64,
    )
    values = np.asarray(
        [
            (
                1.0 - float(record.metrics.r1),
                record.metrics.settling_time,
                record.metrics.worst_case_error_energy,
            )
            for record in records
        ],
        dtype=np.float64,
    )
    minimum = bounds.min(axis=0)
    span = bounds.max(axis=0) - minimum
    normalized = np.zeros_like(values)
    nonzero = span > 0.0
    normalized[:, nonzero] = (values[:, nonzero] - minimum[nonzero]) / span[nonzero]
    return normalized


def _normalized_with_bounds(
    records: Sequence[ReplayTruthRecord] | Sequence[StrictEvaluatedCandidate],
    bounds: ObjectiveBounds,
) -> np.ndarray:
    values = np.asarray(
        [
            (
                1.0 - float(record.metrics.r1),
                record.metrics.settling_time,
                record.metrics.worst_case_error_energy,
            )
            for record in records
        ],
        dtype=np.float64,
    )
    minimum = np.asarray(bounds.minimum, dtype=np.float64)
    span = np.asarray(bounds.maximum, dtype=np.float64) - minimum
    normalized = np.zeros_like(values)
    nonzero = span > 0.0
    normalized[:, nonzero] = (values[:, nonzero] - minimum[nonzero]) / span[nonzero]
    return normalized


def _union_area_2d(points: np.ndarray, reference: np.ndarray) -> float:
    if len(points) == 0:
        return 0.0
    y_breaks = sorted({float(value) for value in points[:, 0]} | {float(reference[0])})
    area = 0.0
    for lower, upper in zip(y_breaks, y_breaks[1:]):
        active = points[points[:, 0] <= lower]
        if len(active) == 0:
            continue
        lowest_z = float(active[:, 1].min())
        area += (upper - lower) * max(0.0, float(reference[1]) - lowest_z)
    return area


def hypervolume_3d_minimized(
    points: np.ndarray,
    reference: tuple[float, float, float] = REPLAY_HYPERVOLUME_REFERENCE,
) -> float:
    """Exact union volume of minimization boxes in three objectives."""

    array = np.asarray(points, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("points must have shape (n, 3).")
    if not np.isfinite(array).all() or not np.isfinite(reference_array).all():
        raise ValueError("Hypervolume inputs must be finite.")
    useful = array[(array < reference_array).all(axis=1)]
    if len(useful) == 0:
        return 0.0
    x_breaks = sorted({float(value) for value in useful[:, 0]} | {float(reference_array[0])})
    volume = 0.0
    for lower, upper in zip(x_breaks, x_breaks[1:]):
        active = useful[useful[:, 0] <= lower, 1:]
        volume += (upper - lower) * _union_area_2d(active, reference_array[1:])
    return float(volume)


def additive_epsilon_indicator(
    approximation: np.ndarray,
    reference_set: np.ndarray,
) -> float:
    """Return unary additive epsilon for minimized normalized objectives."""

    approximation = np.asarray(approximation, dtype=np.float64)
    reference_set = np.asarray(reference_set, dtype=np.float64)
    if len(approximation) == 0:
        return float("inf")
    return float(
        max(
            min(float(np.max(candidate - truth)) for candidate in approximation)
            for truth in reference_set
        )
    )


def coverage_indicator(approximation: np.ndarray, reference_set: np.ndarray) -> float:
    """Fraction of reference points weakly dominated by an approximation."""

    approximation = np.asarray(approximation, dtype=np.float64)
    reference_set = np.asarray(reference_set, dtype=np.float64)
    if len(reference_set) == 0:
        raise ValueError("reference_set cannot be empty.")
    if len(approximation) == 0:
        return 0.0
    covered = sum(
        any(np.less_equal(candidate, truth).all() for candidate in approximation)
        for truth in reference_set
    )
    return float(covered / len(reference_set))


def ndcg_from_layers(layers: Sequence[str], *, ideal_layers: Sequence[str]) -> float:
    """NDCG with frozen Pareto=2, near=1, other=0 relevance only for evaluation."""

    if not layers:
        return 0.0

    def dcg(values: Sequence[str]) -> float:
        return sum(
            (2 ** REPLAY_RELEVANCE[layer] - 1) / log2(index + 2)
            for index, layer in enumerate(values)
        )

    ideal = sorted(
        ideal_layers,
        key=lambda layer: REPLAY_RELEVANCE[layer],
        reverse=True,
    )[: len(layers)]
    ideal_dcg = dcg(ideal)
    return 0.0 if ideal_dcg == 0.0 else float(dcg(layers) / ideal_dcg)


def objective_spearman(
    predicted_values: Sequence[float],
    true_values: Sequence[float],
) -> float | None:
    """Return Spearman correlation, or None when one vector is constant."""

    if len(predicted_values) != len(true_values) or len(predicted_values) < 2:
        raise ValueError("Spearman inputs must have the same length of at least two.")
    if np.ptp(np.asarray(predicted_values, dtype=np.float64)) == 0.0 or np.ptp(
        np.asarray(true_values, dtype=np.float64)
    ) == 0.0:
        return None
    result = float(spearmanr(predicted_values, true_values).statistic)
    return result if isfinite(result) else None


def _budget_point(
    evaluated: Sequence[ReplayTruthRecord],
    truth: Sequence[ReplayTruthRecord],
    truth_pareto: Sequence[ReplayTruthRecord],
    truth_near: Sequence[ReplayTruthRecord],
) -> BudgetPoint:
    pareto_hits = sum(record.quality_layer == "pareto_core" for record in evaluated)
    near_hits = sum(record.quality_layer == "near_pareto" for record in evaluated)
    evaluated_normalized = _normalized_minimized_objectives(evaluated, bounds_from=truth)
    pareto_normalized = _normalized_minimized_objectives(truth_pareto, bounds_from=truth)
    candidate_hv = hypervolume_3d_minimized(evaluated_normalized)
    truth_hv = hypervolume_3d_minimized(pareto_normalized)
    return BudgetPoint(
        strict_evaluations=len(evaluated),
        pareto_hits=pareto_hits,
        near_hits=near_hits,
        pareto_recall=float(pareto_hits / len(truth_pareto)),
        near_recall=(
            None if not truth_near else float(near_hits / len(truth_near))
        ),
        pareto_precision=float(pareto_hits / len(evaluated)),
        high_quality_precision=float((pareto_hits + near_hits) / len(evaluated)),
        ndcg=ndcg_from_layers(
            [record.quality_layer for record in evaluated],
            ideal_layers=[record.quality_layer for record in truth],
        ),
        hypervolume=candidate_hv,
        hypervolume_gap=(
            0.0 if truth_hv == 0.0 else float(max(0.0, 1.0 - candidate_hv / truth_hv))
        ),
        additive_epsilon=additive_epsilon_indicator(
            evaluated_normalized,
            pareto_normalized,
        ),
        truth_coverage=coverage_indicator(evaluated_normalized, pareto_normalized),
    )


def evaluate_ranked_replay(
    truth_records: Iterable[ReplayTruthRecord],
    ranked_topology_ids: Sequence[str],
    *,
    strict_budget: int,
    budget_checkpoints: Sequence[int] | None = None,
) -> ReplayEvaluation:
    """Evaluate only the ranked prefix permitted by the strict budget."""

    truth_by_id = _truth_mapping(truth_records)
    ranked = tuple(ranked_topology_ids)
    if not ranked or len(ranked) != len(set(ranked)):
        raise ValueError("ranked_topology_ids must be non-empty and unique.")
    unknown = [topology_id for topology_id in ranked if topology_id not in truth_by_id]
    if unknown:
        raise ValueError("Ranked candidates contain identities outside replay truth.")
    if type(strict_budget) is not int or strict_budget <= 0 or strict_budget > len(ranked):
        raise ValueError("strict_budget must be positive and not exceed ranked candidates.")
    truth = tuple(truth_by_id.values())
    truth_pareto = tuple(record for record in truth if record.quality_layer == "pareto_core")
    truth_near = tuple(record for record in truth if record.quality_layer == "near_pareto")
    if not truth_pareto:
        raise ValueError("Replay truth must contain a Pareto core.")
    if budget_checkpoints is None:
        checkpoints = tuple(
            sorted({value for value in (1, 5, 10, 20, 50, strict_budget) if value <= strict_budget})
        )
    else:
        checkpoints = tuple(budget_checkpoints)
        if (
            not checkpoints
            or tuple(sorted(set(checkpoints))) != checkpoints
            or checkpoints[-1] != strict_budget
            or any(type(value) is not int or value <= 0 for value in checkpoints)
        ):
            raise ValueError("Budget checkpoints must be sorted unique and end at budget.")
    evaluated = tuple(truth_by_id[topology_id] for topology_id in ranked[:strict_budget])
    curve = tuple(
        _budget_point(evaluated[:checkpoint], truth, truth_pareto, truth_near)
        for checkpoint in checkpoints
    )
    return ReplayEvaluation(
        truth_count=len(truth),
        truth_pareto_count=len(truth_pareto),
        truth_near_count=len(truth_near),
        ranked_count=len(ranked),
        strict_budget=strict_budget,
        evaluated_topology_ids=ranked[:strict_budget],
        budget_curve=curve,
        final=curve[-1],
    )


def build_compact_replay_truth(
    truth_records: Iterable[ReplayTruthRecord],
) -> CompactReplayTruth:
    """Collapse full replay truth to high-quality identities and objective bounds."""

    truth_by_id = _truth_mapping(truth_records)
    truth = tuple(truth_by_id.values())
    raw = np.asarray(
        [
            (
                1.0 - float(record.metrics.r1),
                record.metrics.settling_time,
                record.metrics.worst_case_error_energy,
            )
            for record in truth
        ],
        dtype=np.float64,
    )
    return CompactReplayTruth(
        topology_count=len(truth),
        pareto_core=tuple(record for record in truth if record.quality_layer == "pareto_core"),
        near_pareto=tuple(record for record in truth if record.quality_layer == "near_pareto"),
        objective_bounds=ObjectiveBounds(
            minimum=tuple(float(value) for value in raw.min(axis=0)),
            maximum=tuple(float(value) for value in raw.max(axis=0)),
        ),
    )


def _compact_budget_point(
    evaluated: Sequence[StrictEvaluatedCandidate],
    truth: CompactReplayTruth,
) -> BudgetPoint:
    core_ids = {record.topology_id for record in truth.pareto_core}
    near_ids = {record.topology_id for record in truth.near_pareto}
    layers = [
        "pareto_core"
        if record.topology_id in core_ids
        else "near_pareto"
        if record.topology_id in near_ids
        else "other"
        for record in evaluated
    ]
    pareto_hits = layers.count("pareto_core")
    near_hits = layers.count("near_pareto")
    evaluated_normalized = _normalized_with_bounds(evaluated, truth.objective_bounds)
    pareto_normalized = _normalized_with_bounds(truth.pareto_core, truth.objective_bounds)
    candidate_hv = hypervolume_3d_minimized(evaluated_normalized)
    truth_hv = hypervolume_3d_minimized(pareto_normalized)
    ideal_layers = (
        ["pareto_core"] * min(len(truth.pareto_core), len(evaluated))
        + ["near_pareto"]
        * min(
            len(truth.near_pareto),
            max(0, len(evaluated) - len(truth.pareto_core)),
        )
    )
    ideal_layers += ["other"] * (len(evaluated) - len(ideal_layers))
    return BudgetPoint(
        strict_evaluations=len(evaluated),
        pareto_hits=pareto_hits,
        near_hits=near_hits,
        pareto_recall=float(pareto_hits / len(truth.pareto_core)),
        near_recall=(
            None
            if not truth.near_pareto
            else float(near_hits / len(truth.near_pareto))
        ),
        pareto_precision=float(pareto_hits / len(evaluated)),
        high_quality_precision=float((pareto_hits + near_hits) / len(evaluated)),
        ndcg=ndcg_from_layers(layers, ideal_layers=ideal_layers),
        hypervolume=candidate_hv,
        hypervolume_gap=(
            0.0 if truth_hv == 0.0 else float(max(0.0, 1.0 - candidate_hv / truth_hv))
        ),
        additive_epsilon=additive_epsilon_indicator(
            evaluated_normalized,
            pareto_normalized,
        ),
        truth_coverage=coverage_indicator(evaluated_normalized, pareto_normalized),
    )


def evaluate_compact_ranked_replay(
    truth: CompactReplayTruth,
    ranked_strict_candidates: Sequence[StrictEvaluatedCandidate],
    *,
    strict_budget: int,
    budget_checkpoints: Sequence[int] | None = None,
) -> ReplayEvaluation:
    """Evaluate a large truth space without materializing dominated records."""

    ranked = tuple(ranked_strict_candidates)
    ids = tuple(candidate.topology_id for candidate in ranked)
    if not ranked or len(ids) != len(set(ids)):
        raise ValueError("ranked_strict_candidates must be non-empty and unique.")
    if any(candidate.metrics.edge_count != truth.edge_budget for candidate in ranked):
        raise ValueError("Every evaluated candidate must match the fixed edge budget.")
    if type(strict_budget) is not int or strict_budget <= 0 or strict_budget > len(ranked):
        raise ValueError("strict_budget must be positive and not exceed ranked candidates.")
    if budget_checkpoints is None:
        checkpoints = tuple(
            sorted({value for value in (1, 5, 10, 20, 50, strict_budget) if value <= strict_budget})
        )
    else:
        checkpoints = tuple(budget_checkpoints)
        if (
            not checkpoints
            or tuple(sorted(set(checkpoints))) != checkpoints
            or checkpoints[-1] != strict_budget
            or any(type(value) is not int or value <= 0 for value in checkpoints)
        ):
            raise ValueError("Budget checkpoints must be sorted unique and end at budget.")
    evaluated = ranked[:strict_budget]
    curve = tuple(
        _compact_budget_point(evaluated[:checkpoint], truth)
        for checkpoint in checkpoints
    )
    return ReplayEvaluation(
        truth_count=truth.topology_count,
        truth_pareto_count=len(truth.pareto_core),
        truth_near_count=len(truth.near_pareto),
        ranked_count=len(ranked),
        strict_budget=strict_budget,
        evaluated_topology_ids=ids[:strict_budget],
        budget_curve=curve,
        final=curve[-1],
    )


def validate_fair_replay_results(
    method_results: Mapping[str, ReplayEvaluation],
) -> None:
    """Require identical truth and strict budget across compared methods."""

    if len(method_results) < 2 or any(not name for name in method_results):
        raise ValueError("At least two named method results are required.")
    contracts = {
        (
            result.truth_count,
            result.truth_pareto_count,
            result.truth_near_count,
            result.strict_budget,
            tuple(point.strict_evaluations for point in result.budget_curve),
        )
        for result in method_results.values()
    }
    if len(contracts) != 1:
        raise ValueError("Method replay results do not share one fair evaluation contract.")


__all__ = [
    "REPLAY_EVALUATION_VERSION",
    "REPLAY_HYPERVOLUME_REFERENCE",
    "REPLAY_RELEVANCE",
    "BudgetPoint",
    "CompactReplayTruth",
    "ObjectiveBounds",
    "ProgressiveReplayPlan",
    "ReplayEvaluation",
    "ReplayTruthRecord",
    "StrictEvaluatedCandidate",
    "additive_epsilon_indicator",
    "coverage_indicator",
    "build_compact_replay_truth",
    "evaluate_compact_ranked_replay",
    "evaluate_ranked_replay",
    "hypervolume_3d_minimized",
    "ndcg_from_layers",
    "objective_spearman",
    "validate_fair_replay_results",
]
