"""Strict-authority cross-edge-budget aggregation for Step79."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Final, Iterable

from ooda_topology.analysis import TopologyObjectiveRecord, topology_dominates
from ooda_topology.cross_scale.protocol import TaskConstraints, TopologyCandidate


STEP79_CROSS_M_VERSION: Final[str] = "step79-cross-m-strict-aggregation-1.0.0"
FEASIBLE_STATUS: Final[str] = "strict_feasible"
INFEASIBLE_STATUS: Final[str] = "budget_bounded_infeasible"


@dataclass(frozen=True, slots=True)
class StrictCrossMPoint:
    topology_id: str
    readable_id: str
    node_count: int
    configuration_id: str
    edge_count: int
    survival_numerator: int
    survival_denominator: int
    settling_time: float
    worst_case_error_energy: float

    def __post_init__(self) -> None:
        self.as_objective_record()

    @property
    def r1(self) -> Fraction:
        return Fraction(self.survival_numerator, self.survival_denominator)

    def as_objective_record(self) -> TopologyObjectiveRecord:
        return TopologyObjectiveRecord(
            topology_id=self.topology_id,
            readable_id=self.readable_id,
            node_count=self.node_count,
            configuration_id=self.configuration_id,
            edge_count=self.edge_count,
            survival_numerator=self.survival_numerator,
            survival_denominator=self.survival_denominator,
            settling_time=self.settling_time,
            worst_case_error_energy=self.worst_case_error_energy,
        )

    @classmethod
    def from_candidate(cls, candidate: TopologyCandidate) -> StrictCrossMPoint:
        metrics = candidate.strict_metrics
        if metrics is None:
            raise ValueError("Cross-m aggregation requires authoritative strict metrics")
        return cls(
            topology_id=candidate.topology_id,
            readable_id=candidate.readable_id,
            node_count=candidate.condition.node_count,
            configuration_id=candidate.condition.configuration_id,
            edge_count=metrics.edge_count,
            survival_numerator=metrics.survival_numerator,
            survival_denominator=metrics.survival_denominator,
            settling_time=metrics.settling_time,
            worst_case_error_energy=metrics.worst_case_error_energy,
        )


@dataclass(frozen=True, slots=True)
class CrossMSelectionResult:
    status: str
    pareto_core: tuple[StrictCrossMPoint, ...]
    strictly_feasible: tuple[StrictCrossMPoint, ...]
    low_cost_representative: StrictCrossMPoint | None
    evaluated_count: int
    version: str = STEP79_CROSS_M_VERSION


def benchmark_constraints(node_count: int) -> dict[str, TaskConstraints]:
    """Return the four pre-registered Step79 benchmark constraints."""

    if type(node_count) is not int or node_count < 4:
        raise ValueError("node_count must be an integer of at least four")
    minimum_r1 = Fraction(1, 2)
    maximum_t = node_count / 2.0
    maximum_j = 3.0 * node_count / 20.0
    return {
        "R": TaskConstraints(minimum_r1=minimum_r1),
        "T": TaskConstraints(maximum_settling_time=maximum_t),
        "J": TaskConstraints(maximum_error_energy=maximum_j),
        "ALL": TaskConstraints(
            minimum_r1=minimum_r1,
            maximum_settling_time=maximum_t,
            maximum_error_energy=maximum_j,
        ),
    }


def strictly_satisfies(point: StrictCrossMPoint, constraints: TaskConstraints) -> bool:
    """Evaluate constraints only from authoritative strict objectives."""

    return (
        (constraints.minimum_r1 is None or point.r1 >= constraints.minimum_r1)
        and (
            constraints.maximum_settling_time is None
            or point.settling_time <= constraints.maximum_settling_time
        )
        and (
            constraints.maximum_error_energy is None
            or point.worst_case_error_energy <= constraints.maximum_error_energy
        )
        and (
            constraints.maximum_edge_count is None
            or point.edge_count <= constraints.maximum_edge_count
        )
    )


def _validated_points(points: Iterable[StrictCrossMPoint]) -> tuple[StrictCrossMPoint, ...]:
    items = tuple(points)
    if not items:
        raise ValueError("Cross-m aggregation requires at least one strict point")
    if len({item.topology_id for item in items}) != len(items):
        raise ValueError("Cross-m topology identities must be unique")
    scopes = {(item.node_count, item.configuration_id) for item in items}
    if len(scopes) != 1:
        raise ValueError("Cross-m points must share node count and OODA configuration")
    if len({item.edge_count for item in items}) < 2:
        raise ValueError("Cross-m aggregation requires at least two edge budgets")
    return tuple(sorted(items, key=lambda item: (item.edge_count, item.topology_id)))


def cross_m_pareto(points: Iterable[StrictCrossMPoint]) -> tuple[StrictCrossMPoint, ...]:
    """Return the deterministic strict four-objective frontier across m."""

    items = _validated_points(points)
    records = {item.topology_id: item.as_objective_record() for item in items}
    return tuple(
        item
        for item in items
        if not any(
            other.topology_id != item.topology_id
            and topology_dominates(records[other.topology_id], records[item.topology_id])
            for other in items
        )
    )


def select_cross_m(
    points: Iterable[StrictCrossMPoint],
    constraints: TaskConstraints,
) -> CrossMSelectionResult:
    """Build a cross-m frontier and choose a minimum-cost strict-feasible point."""

    items = _validated_points(points)
    front = cross_m_pareto(items)
    feasible = tuple(item for item in items if strictly_satisfies(item, constraints))
    representative = min(
        feasible,
        key=lambda item: (
            item.edge_count,
            -item.r1,
            item.settling_time,
            item.worst_case_error_energy,
            item.topology_id,
        ),
        default=None,
    )
    return CrossMSelectionResult(
        status=FEASIBLE_STATUS if representative is not None else INFEASIBLE_STATUS,
        pareto_core=front,
        strictly_feasible=feasible,
        low_cost_representative=representative,
        evaluated_count=len(items),
    )


def aggregate_layered_candidates(
    candidates: Iterable[TopologyCandidate],
    constraints: TaskConstraints,
) -> CrossMSelectionResult:
    """Adapt strict candidates from fixed-m layered libraries to the cross-m API."""

    return select_cross_m(
        (StrictCrossMPoint.from_candidate(candidate) for candidate in candidates),
        constraints,
    )


__all__ = [
    "FEASIBLE_STATUS",
    "INFEASIBLE_STATUS",
    "STEP79_CROSS_M_VERSION",
    "CrossMSelectionResult",
    "StrictCrossMPoint",
    "aggregate_layered_candidates",
    "benchmark_constraints",
    "cross_m_pareto",
    "select_cross_m",
    "strictly_satisfies",
]
