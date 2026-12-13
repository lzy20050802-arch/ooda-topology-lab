"""Versioned fixed-condition Pareto and near-Pareto labeling."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Final, Iterable

from ooda_topology.analysis import (
    TopologyObjectiveRecord,
    pareto_topology_ids,
    topology_dominates,
)
from ooda_topology.metrics import (
    SETTLING_TIME_ATOL,
    WORST_CASE_ERROR_ENERGY_ATOL,
)


NEAR_PARETO_POLICY_VERSION: Final[str] = "near-pareto-policy-1.0.0"
DEFAULT_MAXIMUM_SURVIVAL_COUNT_REGRET: Final[int] = 1
DEFAULT_MAXIMUM_SETTLING_RELATIVE_REGRET: Final[float] = 0.05
DEFAULT_MAXIMUM_ENERGY_RELATIVE_REGRET: Final[float] = 0.05


@dataclass(frozen=True, slots=True)
class NearParetoPolicy:
    """Direct-Pareto-witness vector regret policy for fixed ``(n,c,m)``."""

    maximum_survival_count_regret: int = DEFAULT_MAXIMUM_SURVIVAL_COUNT_REGRET
    maximum_settling_relative_regret: float = (
        DEFAULT_MAXIMUM_SETTLING_RELATIVE_REGRET
    )
    maximum_energy_relative_regret: float = DEFAULT_MAXIMUM_ENERGY_RELATIVE_REGRET
    policy_version: str = NEAR_PARETO_POLICY_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.maximum_survival_count_regret) is not int
            or self.maximum_survival_count_regret < 0
        ):
            raise ValueError("maximum_survival_count_regret must be non-negative.")
        for field_name, value in (
            ("maximum_settling_relative_regret", self.maximum_settling_relative_regret),
            ("maximum_energy_relative_regret", self.maximum_energy_relative_regret),
        ):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and non-negative.")
        if self.policy_version != NEAR_PARETO_POLICY_VERSION:
            raise ValueError("Unexpected near-Pareto policy version.")

    def to_payload(self) -> dict[str, object]:
        return {
            "policy_version": self.policy_version,
            "scope": "fixed_node_count_configuration_and_edge_budget",
            "requires_direct_formal_pareto_dominance_witness": True,
            "maximum_survival_count_regret": self.maximum_survival_count_regret,
            "maximum_settling_relative_regret": self.maximum_settling_relative_regret,
            "maximum_energy_relative_regret": self.maximum_energy_relative_regret,
            "settling_absolute_tolerance": SETTLING_TIME_ATOL,
            "energy_absolute_tolerance": WORST_CASE_ERROR_ENERGY_ATOL,
            "uses_weighted_composite_score": False,
        }


FROZEN_NEAR_PARETO_POLICY: Final[NearParetoPolicy] = NearParetoPolicy()


@dataclass(frozen=True, slots=True)
class NearParetoWitness:
    """One direct formal Pareto witness and its objective-wise regrets."""

    pareto_topology_id: str
    survival_count_regret: int
    settling_relative_regret: float
    energy_relative_regret: float


@dataclass(frozen=True, slots=True)
class ConditionQualityLayers:
    """Deterministic fixed-condition core and near-Pareto identities."""

    node_count: int
    configuration_id: str
    edge_budget: int
    pareto_core_ids: frozenset[str]
    near_pareto_witnesses: tuple[tuple[str, tuple[NearParetoWitness, ...]], ...]
    policy_version: str = NEAR_PARETO_POLICY_VERSION

    @property
    def near_pareto_ids(self) -> frozenset[str]:
        return frozenset(topology_id for topology_id, _ in self.near_pareto_witnesses)

    def witnesses_for(self, topology_id: str) -> tuple[NearParetoWitness, ...]:
        for candidate_id, witnesses in self.near_pareto_witnesses:
            if candidate_id == topology_id:
                return witnesses
        return ()


def _validate_fixed_condition(
    records: tuple[TopologyObjectiveRecord, ...],
) -> tuple[int, str, int]:
    if not records:
        raise ValueError("At least one objective record is required.")
    conditions = {
        (record.node_count, record.configuration_id, record.edge_count)
        for record in records
    }
    if len(conditions) != 1:
        raise ValueError("near-Pareto labeling requires one fixed (n, config, m).")
    return next(iter(conditions))


def _relative_regret(candidate_value: float, witness_value: float) -> float:
    return max(0.0, candidate_value / witness_value - 1.0)


def label_condition_quality_layers(
    records: Iterable[TopologyObjectiveRecord],
    *,
    policy: NearParetoPolicy = FROZEN_NEAR_PARETO_POLICY,
) -> ConditionQualityLayers:
    """Label formal Pareto and vector-regret near-Pareto layers."""

    record_tuple = tuple(records)
    node_count, configuration_id, edge_budget = _validate_fixed_condition(record_tuple)
    pareto_ids = pareto_topology_ids(record_tuple)
    records_by_id = {record.topology_id: record for record in record_tuple}
    pareto_records = tuple(
        records_by_id[topology_id] for topology_id in sorted(pareto_ids)
    )
    near_records: list[tuple[str, tuple[NearParetoWitness, ...]]] = []

    for candidate in sorted(record_tuple, key=lambda item: item.topology_id):
        if candidate.topology_id in pareto_ids:
            continue
        witnesses: list[NearParetoWitness] = []
        for pareto_record in pareto_records:
            if not topology_dominates(pareto_record, candidate):
                continue
            survival_regret = (
                pareto_record.survival_numerator - candidate.survival_numerator
            )
            settling_limit = (
                pareto_record.settling_time
                * (1.0 + policy.maximum_settling_relative_regret)
                + SETTLING_TIME_ATOL
            )
            energy_limit = (
                pareto_record.worst_case_error_energy
                * (1.0 + policy.maximum_energy_relative_regret)
                + WORST_CASE_ERROR_ENERGY_ATOL
            )
            if (
                survival_regret <= policy.maximum_survival_count_regret
                and candidate.settling_time <= settling_limit
                and candidate.worst_case_error_energy <= energy_limit
            ):
                witnesses.append(
                    NearParetoWitness(
                        pareto_topology_id=pareto_record.topology_id,
                        survival_count_regret=survival_regret,
                        settling_relative_regret=_relative_regret(
                            candidate.settling_time,
                            pareto_record.settling_time,
                        ),
                        energy_relative_regret=_relative_regret(
                            candidate.worst_case_error_energy,
                            pareto_record.worst_case_error_energy,
                        ),
                    )
                )
        if witnesses:
            near_records.append((candidate.topology_id, tuple(witnesses)))

    return ConditionQualityLayers(
        node_count=node_count,
        configuration_id=configuration_id,
        edge_budget=edge_budget,
        pareto_core_ids=pareto_ids,
        near_pareto_witnesses=tuple(near_records),
        policy_version=policy.policy_version,
    )


__all__ = [
    "DEFAULT_MAXIMUM_ENERGY_RELATIVE_REGRET",
    "DEFAULT_MAXIMUM_SETTLING_RELATIVE_REGRET",
    "DEFAULT_MAXIMUM_SURVIVAL_COUNT_REGRET",
    "FROZEN_NEAR_PARETO_POLICY",
    "NEAR_PARETO_POLICY_VERSION",
    "ConditionQualityLayers",
    "NearParetoPolicy",
    "NearParetoWitness",
    "label_condition_quality_layers",
]
