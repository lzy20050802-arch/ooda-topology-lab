"""Lossless scalable Pareto labeling for large exact topology libraries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Iterable

import pandas as pd

from ooda_topology.analysis.pareto import (
    PARETO_POLICY_VERSION,
    TopologyObjectiveRecord,
    compare_exact_fractions,
    select_fastest_topology,
    topology_dominates,
)
from ooda_topology.metrics import compare_settling_times
from ooda_topology.metrics.numerical_policy import NUMERICAL_POLICY_VERSION
from ooda_topology.storage import TopologyLibraryTables, validate_topology_library_tables


SCALABLE_PARETO_ENGINE_VERSION: Final[str] = "scalable-pareto-engine-1.0.0"


@dataclass(frozen=True, slots=True)
class ScalableParetoSetResult:
    """One exact Pareto set and its query diagnostics."""

    topology_ids: frozenset[str]
    topology_count: int
    discrete_group_count: int
    group_query_count: int

    def __post_init__(self) -> None:
        """Reject inconsistent set diagnostics."""

        if not self.topology_ids:
            raise ValueError("An exact Pareto set cannot be empty.")

        if self.topology_count <= 0 or self.discrete_group_count <= 0:
            raise ValueError("Pareto diagnostic counts must be positive.")

        if self.group_query_count < 0:
            raise ValueError("group_query_count cannot be negative.")


@dataclass(frozen=True, slots=True)
class ScalableParetoSummary:
    """Audit summary for configuration and node-size Pareto labels."""

    engine_version: str
    pareto_policy_version: str
    numerical_policy_version: str
    node_count: int
    topology_count: int
    configuration_count: int
    configuration_pareto_count: int
    global_pareto_count: int
    configuration_fastest_count: int
    node_size_main_count: int
    total_group_query_count: int

    def __post_init__(self) -> None:
        """Validate labeling conservation."""

        if self.engine_version != SCALABLE_PARETO_ENGINE_VERSION:
            raise ValueError("Unexpected scalable Pareto engine version.")

        if self.pareto_policy_version != PARETO_POLICY_VERSION:
            raise ValueError("Unexpected Pareto policy version.")

        if self.numerical_policy_version != NUMERICAL_POLICY_VERSION:
            raise ValueError("Unexpected numerical policy version.")

        if self.node_count < 4 or self.topology_count <= 0:
            raise ValueError("Node and topology counts are invalid.")

        if self.configuration_count <= 0:
            raise ValueError("configuration_count must be positive.")

        if not 1 <= self.configuration_pareto_count <= self.topology_count:
            raise ValueError("configuration_pareto_count is invalid.")

        if not 1 <= self.global_pareto_count <= self.topology_count:
            raise ValueError("global_pareto_count is invalid.")

        if self.configuration_fastest_count != self.configuration_count:
            raise ValueError("Every configuration must have one fastest topology.")

        if self.node_size_main_count != 1:
            raise ValueError("One node size must have exactly one main topology.")

        if self.total_group_query_count < 0:
            raise ValueError("total_group_query_count cannot be negative.")


@dataclass(frozen=True, slots=True)
class ScalableParetoLabelingResult:
    """Labeled formal tables and scalable exact-Pareto audit summary."""

    tables: TopologyLibraryTables
    summary: ScalableParetoSummary

    def __post_init__(self) -> None:
        """Validate final table conservation."""

        validate_topology_library_tables(self.tables)

        if len(self.tables.topology_master) != self.summary.topology_count:
            raise ValueError("Pareto summary topology count is inconsistent.")


@dataclass(frozen=True, slots=True)
class _DiscreteGroupProfile:
    """Time-sorted records and prefix minimum-energy representatives."""

    edge_count: int
    survival_numerator: int
    record_indices: tuple[int, ...]
    sorted_times: tuple[float, ...]
    prefix_min_energy_record_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate profile array lengths."""

        profile_length = len(self.record_indices)

        if profile_length <= 0:
            raise ValueError("A discrete Pareto group cannot be empty.")

        if len(self.sorted_times) != profile_length:
            raise ValueError("Group time and record arrays disagree.")

        if len(self.prefix_min_energy_record_indices) != profile_length:
            raise ValueError("Group prefix-minimum arrays disagree.")

        if tuple(sorted(self.sorted_times)) != self.sorted_times:
            raise ValueError("Group settling times must be sorted.")


def _objective_records_from_master(
    topology_master: pd.DataFrame,
) -> tuple[TopologyObjectiveRecord, ...]:
    """Extract formal objective records from one complete node-size master."""

    required_columns = [
        "topology_id",
        "readable_id",
        "node_count",
        "configuration_id",
        "edge_count",
        "single_edge_survive_count",
        "single_edge_survival_total",
        "settling_time_math_eps_0_02",
        "worst_case_error_energy",
        "metrics_complete",
        "configuration_search_complete",
        "node_size_global_complete",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in topology_master.columns
    ]

    if missing_columns:
        raise ValueError(
            "Topology master is missing scalable Pareto fields: "
            + ", ".join(missing_columns)
        )

    if topology_master.empty:
        raise ValueError("Topology master cannot be empty.")

    if not topology_master["metrics_complete"].all():
        raise ValueError("Scalable Pareto labeling requires complete metrics.")

    if not topology_master["configuration_search_complete"].all():
        raise ValueError("Scalable Pareto labeling requires complete searches.")

    if not topology_master["node_size_global_complete"].all():
        raise ValueError("Global Pareto labeling requires complete node coverage.")

    numeric_columns = [
        "edge_count",
        "single_edge_survive_count",
        "single_edge_survival_total",
        "settling_time_math_eps_0_02",
        "worst_case_error_energy",
    ]

    if topology_master[numeric_columns].isna().any().any():
        raise ValueError("Pareto objective columns cannot contain missing values.")

    node_counts = tuple(
        int(value)
        for value in topology_master["node_count"].unique()
    )

    if len(node_counts) != 1:
        raise ValueError("One Pareto run must contain exactly one node count.")

    records = tuple(
        TopologyObjectiveRecord(
            topology_id=str(row["topology_id"]),
            readable_id=str(row["readable_id"]),
            node_count=int(row["node_count"]),
            configuration_id=str(row["configuration_id"]),
            edge_count=int(row["edge_count"]),
            survival_numerator=int(row["single_edge_survive_count"]),
            survival_denominator=int(row["single_edge_survival_total"]),
            settling_time=float(row["settling_time_math_eps_0_02"]),
            worst_case_error_energy=float(row["worst_case_error_energy"]),
        )
        for _, row in topology_master.iterrows()
    )

    topology_ids = tuple(record.topology_id for record in records)

    if len(topology_ids) != len(set(topology_ids)):
        raise ValueError("Objective records contain duplicate topology IDs.")

    return records


def _build_group_profiles(
    records: tuple[TopologyObjectiveRecord, ...],
) -> dict[tuple[int, int], _DiscreteGroupProfile]:
    """Build exact discrete cost-robustness groups."""

    grouped_indices: dict[tuple[int, int], list[int]] = {}

    for record_index, record in enumerate(records):
        grouped_indices.setdefault(
            (record.edge_count, record.survival_numerator),
            [],
        ).append(record_index)

    profiles: dict[tuple[int, int], _DiscreteGroupProfile] = {}

    for key, indices in grouped_indices.items():
        sorted_indices = tuple(
            sorted(
                indices,
                key=lambda index: (
                    records[index].settling_time,
                    records[index].worst_case_error_energy,
                    records[index].topology_id,
                ),
            )
        )

        sorted_times = tuple(
            records[index].settling_time
            for index in sorted_indices
        )

        prefix_indices: list[int] = []
        best_record_index = sorted_indices[0]

        for record_index in sorted_indices:
            record = records[record_index]
            best_record = records[best_record_index]

            if (
                record.worst_case_error_energy
                < best_record.worst_case_error_energy
            ) or (
                record.worst_case_error_energy
                == best_record.worst_case_error_energy
                and record.topology_id < best_record.topology_id
            ):
                best_record_index = record_index

            prefix_indices.append(best_record_index)

        profiles[key] = _DiscreteGroupProfile(
            edge_count=key[0],
            survival_numerator=key[1],
            record_indices=sorted_indices,
            sorted_times=sorted_times,
            prefix_min_energy_record_indices=tuple(prefix_indices),
        )

    return profiles


def _prefix_count_with_time_no_worse(
    profile: _DiscreteGroupProfile,
    candidate_time: float,
    records: tuple[TopologyObjectiveRecord, ...],
) -> int:
    """Return the exact prefix count whose settling time is not worse."""

    low = 0
    high = len(profile.record_indices)

    while low < high:
        middle = (low + high) // 2
        record = records[profile.record_indices[middle]]

        if compare_settling_times(record.settling_time, candidate_time) <= 0:
            low = middle + 1
        else:
            high = middle

    return low


def _prefix_count_with_time_strictly_better(
    profile: _DiscreteGroupProfile,
    candidate_time: float,
    records: tuple[TopologyObjectiveRecord, ...],
) -> int:
    """Return the exact prefix count whose settling time is strictly better."""

    low = 0
    high = len(profile.record_indices)

    while low < high:
        middle = (low + high) // 2
        record = records[profile.record_indices[middle]]

        if compare_settling_times(record.settling_time, candidate_time) < 0:
            low = middle + 1
        else:
            high = middle

    return low


def _prefix_min_record(
    profile: _DiscreteGroupProfile,
    prefix_count: int,
    records: tuple[TopologyObjectiveRecord, ...],
) -> TopologyObjectiveRecord | None:
    """Return the minimum raw-energy record inside one non-empty prefix."""

    if prefix_count <= 0:
        return None

    record_index = profile.prefix_min_energy_record_indices[prefix_count - 1]
    return records[record_index]


def _potential_group_keys(
    target_key: tuple[int, int],
    all_keys: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Return all discrete groups that could dominate the target group."""

    target_edge_count, target_survive_count = target_key

    potential = [
        source_key
        for source_key in all_keys
        if source_key[0] <= target_edge_count
        and compare_exact_fractions(
            source_key[1],
            source_key[0],
            target_survive_count,
            target_edge_count,
        )
        >= 0
    ]

    return tuple(
        sorted(
            potential,
            key=lambda key: (
                key == target_key,
                key[0],
                -key[1] / key[0],
                -key[1],
            ),
        )
    )


def scalable_pareto_topology_ids(
    records: Iterable[TopologyObjectiveRecord],
) -> ScalableParetoSetResult:
    """Return the exact non-dominated set without an all-pairs scan.

    The method is lossless. Discrete edge-count and rational-robustness groups
    restrict possible dominators. Inside each group, time-sorted prefix minima
    answer the remaining two-objective existence query. Every positive query is
    finally verified by the original four-objective dominance predicate.
    """

    record_tuple = tuple(records)

    if not record_tuple:
        raise ValueError("At least one objective record is required.")

    topology_ids = tuple(record.topology_id for record in record_tuple)

    if len(topology_ids) != len(set(topology_ids)):
        raise ValueError("Objective records contain duplicate topology IDs.")

    profiles = _build_group_profiles(record_tuple)
    all_keys = tuple(sorted(profiles))

    potential_keys_by_target = {
        target_key: _potential_group_keys(target_key, all_keys)
        for target_key in all_keys
    }

    non_dominated_ids: set[str] = set()
    group_query_count = 0

    for candidate in record_tuple:
        target_key = (
            candidate.edge_count,
            candidate.survival_numerator,
        )

        is_dominated = False

        for source_key in potential_keys_by_target[target_key]:
            profile = profiles[source_key]
            group_query_count += 1

            no_worse_count = _prefix_count_with_time_no_worse(
                profile,
                candidate.settling_time,
                record_tuple,
            )

            representative = _prefix_min_record(
                profile,
                no_worse_count,
                record_tuple,
            )

            if representative is not None and topology_dominates(
                representative,
                candidate,
            ):
                is_dominated = True
                break

            if source_key != target_key:
                continue

            strict_time_count = _prefix_count_with_time_strictly_better(
                profile,
                candidate.settling_time,
                record_tuple,
            )

            strict_time_representative = _prefix_min_record(
                profile,
                strict_time_count,
                record_tuple,
            )

            if strict_time_representative is not None and topology_dominates(
                strict_time_representative,
                candidate,
            ):
                is_dominated = True
                break

        if not is_dominated:
            non_dominated_ids.add(candidate.topology_id)

    return ScalableParetoSetResult(
        topology_ids=frozenset(non_dominated_ids),
        topology_count=len(record_tuple),
        discrete_group_count=len(profiles),
        group_query_count=group_query_count,
    )


def label_topology_library_pareto_scalable(
    tables: TopologyLibraryTables,
) -> ScalableParetoLabelingResult:
    """Apply exact configuration/global Pareto and fastest labels at scale."""

    validate_topology_library_tables(tables)

    topology_master = tables.topology_master.copy(deep=True)
    topology_edges = tables.topology_edges.copy(deep=True)
    records = _objective_records_from_master(topology_master)

    records_by_configuration: dict[str, list[TopologyObjectiveRecord]] = {}

    for record in records:
        records_by_configuration.setdefault(record.configuration_id, []).append(record)

    configuration_pareto_ids: set[str] = set()
    configuration_fastest_ids: set[str] = set()
    total_query_count = 0

    for configuration_id in sorted(records_by_configuration):
        configuration_records = tuple(records_by_configuration[configuration_id])
        pareto_result = scalable_pareto_topology_ids(configuration_records)
        configuration_pareto_ids.update(pareto_result.topology_ids)
        total_query_count += pareto_result.group_query_count

        configuration_fastest_ids.add(
            select_fastest_topology(configuration_records).topology_id
        )

    global_result = scalable_pareto_topology_ids(records)
    global_pareto_ids = set(global_result.topology_ids)
    total_query_count += global_result.group_query_count

    node_size_main = select_fastest_topology(records)

    if not configuration_fastest_ids.issubset(configuration_pareto_ids):
        raise RuntimeError("A configuration-fastest topology is not Pareto.")

    if node_size_main.topology_id not in global_pareto_ids:
        raise RuntimeError("The node-size main topology is not globally Pareto.")

    topology_ids_series = topology_master["topology_id"].astype(str)

    topology_master["is_config_pareto"] = topology_ids_series.isin(
        configuration_pareto_ids
    ).astype("boolean")

    topology_master["is_node_size_global_pareto"] = topology_ids_series.isin(
        global_pareto_ids
    ).astype("boolean")

    topology_master["is_configuration_fastest"] = topology_ids_series.isin(
        configuration_fastest_ids
    ).astype("boolean")

    topology_master["is_node_size_main"] = (
        topology_ids_series == node_size_main.topology_id
    ).astype("boolean")

    topology_master["pareto_complete"] = True
    topology_master["pareto_policy_version"] = pd.Series(
        [PARETO_POLICY_VERSION] * len(topology_master),
        index=topology_master.index,
        dtype="string",
    )

    labeled_tables = TopologyLibraryTables(
        topology_master=topology_master,
        topology_edges=topology_edges,
    )

    validate_topology_library_tables(labeled_tables)

    summary = ScalableParetoSummary(
        engine_version=SCALABLE_PARETO_ENGINE_VERSION,
        pareto_policy_version=PARETO_POLICY_VERSION,
        numerical_policy_version=NUMERICAL_POLICY_VERSION,
        node_count=records[0].node_count,
        topology_count=len(records),
        configuration_count=len(records_by_configuration),
        configuration_pareto_count=len(configuration_pareto_ids),
        global_pareto_count=len(global_pareto_ids),
        configuration_fastest_count=len(configuration_fastest_ids),
        node_size_main_count=1,
        total_group_query_count=total_query_count,
    )

    return ScalableParetoLabelingResult(
        tables=labeled_tables,
        summary=summary,
    )
