"""Exact four-objective Pareto labeling and deterministic fastest selection."""

from dataclasses import dataclass
from functools import cmp_to_key
from typing import Final, Iterable

import numpy as np
import pandas as pd

from ooda_topology.metrics import (
    NUMERICAL_POLICY_VERSION,
    compare_error_energies,
    compare_settling_times,
)
from ooda_topology.storage import (
    TopologyLibraryTables,
    validate_topology_library_tables,
)


PARETO_POLICY_VERSION: Final[str] = "pareto-policy-1.0.0"


@dataclass(frozen=True, slots=True)
class TopologyObjectiveRecord:
    """Four formal objectives and stable identity for one topology."""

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
        """Reject incomplete or inconsistent objective records."""

        if (
            not isinstance(self.topology_id, str)
            or len(self.topology_id) != 64
        ):
            raise ValueError(
                "topology_id must be a complete SHA-256 digest."
            )

        if (
            not isinstance(self.readable_id, str)
            or not self.readable_id
        ):
            raise ValueError(
                "readable_id must be non-empty."
            )

        if (
            type(self.node_count) is not int
            or self.node_count < 2
        ):
            raise ValueError(
                "node_count must be an integer of at least two."
            )

        if (
            not isinstance(self.configuration_id, str)
            or not self.configuration_id
        ):
            raise ValueError(
                "configuration_id must be non-empty."
            )

        if (
            type(self.edge_count) is not int
            or self.edge_count <= 0
        ):
            raise ValueError(
                "edge_count must be a positive integer."
            )

        if (
            type(self.survival_numerator) is not int
            or type(self.survival_denominator) is not int
            or self.survival_denominator <= 0
            or self.survival_numerator < 0
            or self.survival_numerator
            > self.survival_denominator
        ):
            raise ValueError(
                "The survival fraction is invalid."
            )

        if self.survival_denominator != self.edge_count:
            raise ValueError(
                "Formal survival denominator must equal edge_count."
            )

        if (
            not np.isfinite(self.settling_time)
            or self.settling_time < 0.0
        ):
            raise ValueError(
                "settling_time must be finite and non-negative."
            )

        if (
            not np.isfinite(self.worst_case_error_energy)
            or self.worst_case_error_energy <= 0.0
        ):
            raise ValueError(
                "worst_case_error_energy must be finite and positive."
            )


@dataclass(frozen=True, slots=True)
class ParetoLabelingSummary:
    """Audit summary for one node-count Pareto-labeling run."""

    policy_version: str
    numerical_policy_version: str
    node_count: int
    topology_count: int
    configuration_count: int
    configuration_pareto_count: int
    global_pareto_count: int
    configuration_fastest_count: int
    node_size_main_count: int

    def __post_init__(self) -> None:
        """Reject incomplete Pareto audit summaries."""

        if self.policy_version != PARETO_POLICY_VERSION:
            raise ValueError(
                "Unexpected Pareto policy version."
            )

        if self.numerical_policy_version != NUMERICAL_POLICY_VERSION:
            raise ValueError(
                "Unexpected numerical policy version."
            )

        for field_name, value in {
            "node_count": self.node_count,
            "topology_count": self.topology_count,
            "configuration_count": self.configuration_count,
            "configuration_pareto_count": (
                self.configuration_pareto_count
            ),
            "global_pareto_count": self.global_pareto_count,
            "configuration_fastest_count": (
                self.configuration_fastest_count
            ),
            "node_size_main_count": self.node_size_main_count,
        }.items():
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer."
                )

        if self.configuration_pareto_count > self.topology_count:
            raise ValueError(
                "Configuration Pareto count exceeds topology count."
            )

        if self.global_pareto_count > self.topology_count:
            raise ValueError(
                "Global Pareto count exceeds topology count."
            )

        if (
            self.configuration_fastest_count
            != self.configuration_count
        ):
            raise ValueError(
                "Every configuration must have exactly one fastest topology."
            )

        if self.node_size_main_count != 1:
            raise ValueError(
                "One node-count library must have exactly one main topology."
            )


@dataclass(frozen=True, slots=True)
class ParetoLabelingResult:
    """Labeled formal tables and their Pareto audit summary."""

    tables: TopologyLibraryTables
    summary: ParetoLabelingSummary


@dataclass(frozen=True, slots=True)
class ParetoViews:
    """Derived result views for downstream analysis and reporting."""

    global_pareto: pd.DataFrame
    configuration_fastest: pd.DataFrame
    node_size_main: pd.DataFrame


def compare_exact_fractions(
    first_numerator: int,
    first_denominator: int,
    second_numerator: int,
    second_denominator: int,
) -> int:
    """Compare two non-negative fractions by exact cross multiplication.

    Returns:
        -1: first fraction is smaller.
         0: fractions are equal.
         1: first fraction is larger.
    """

    values = (
        first_numerator,
        first_denominator,
        second_numerator,
        second_denominator,
    )

    if any(type(value) is not int for value in values):
        raise ValueError(
            "Fraction components must be integers."
        )

    if (
        first_denominator <= 0
        or second_denominator <= 0
        or first_numerator < 0
        or second_numerator < 0
    ):
        raise ValueError(
            "Fractions must be non-negative with positive denominators."
        )

    left_product = (
        first_numerator
        * second_denominator
    )

    right_product = (
        second_numerator
        * first_denominator
    )

    if left_product < right_product:
        return -1

    if left_product > right_product:
        return 1

    return 0


def topology_dominates(
    first: TopologyObjectiveRecord,
    second: TopologyObjectiveRecord,
) -> bool:
    """Return whether first Pareto-dominates second.

    Objectives:
        edge_count: minimize, exact integer comparison.
        survival fraction: maximize, exact rational comparison.
        settling time: minimize, frozen numerical tolerance.
        worst-case error energy: minimize, frozen numerical tolerance.
    """

    edge_comparison = (
        -1
        if first.edge_count < second.edge_count
        else 1
        if first.edge_count > second.edge_count
        else 0
    )

    robustness_comparison = compare_exact_fractions(
        first.survival_numerator,
        first.survival_denominator,
        second.survival_numerator,
        second.survival_denominator,
    )

    settling_comparison = compare_settling_times(
        first.settling_time,
        second.settling_time,
    )

    energy_comparison = compare_error_energies(
        first.worst_case_error_energy,
        second.worst_case_error_energy,
    )

    no_worse = (
        edge_comparison <= 0
        and robustness_comparison >= 0
        and settling_comparison <= 0
        and energy_comparison <= 0
    )

    strictly_better = (
        edge_comparison < 0
        or robustness_comparison > 0
        or settling_comparison < 0
        or energy_comparison < 0
    )

    return no_worse and strictly_better


def pareto_topology_ids(
    records: Iterable[TopologyObjectiveRecord],
) -> frozenset[str]:
    """Return all non-dominated topology IDs using exact pairwise checks.

    The reference implementation intentionally performs pairwise checks.
    This is slower than heuristic skyline pruning, but it cannot lose a
    topology because of non-transitive floating-point tolerance ties.
    """

    record_tuple = tuple(records)

    if not record_tuple:
        raise ValueError(
            "At least one objective record is required."
        )

    topology_ids = tuple(
        record.topology_id
        for record in record_tuple
    )

    if len(topology_ids) != len(set(topology_ids)):
        raise ValueError(
            "Objective records contain duplicate topology IDs."
        )

    non_dominated_ids: set[str] = set()

    for candidate in record_tuple:
        is_dominated = any(
            challenger.topology_id
            != candidate.topology_id
            and topology_dominates(
                challenger,
                candidate,
            )
            for challenger in record_tuple
        )

        if not is_dominated:
            non_dominated_ids.add(
                candidate.topology_id
            )

    return frozenset(
        non_dominated_ids
    )


def _compare_fastest_selection(
    first: TopologyObjectiveRecord,
    second: TopologyObjectiveRecord,
) -> int:
    """Deterministic comparator for fastest representative selection."""

    settling_comparison = compare_settling_times(
        first.settling_time,
        second.settling_time,
    )

    if settling_comparison != 0:
        return settling_comparison

    if first.edge_count != second.edge_count:
        return (
            -1
            if first.edge_count < second.edge_count
            else 1
        )

    robustness_comparison = compare_exact_fractions(
        first.survival_numerator,
        first.survival_denominator,
        second.survival_numerator,
        second.survival_denominator,
    )

    if robustness_comparison != 0:
        return (
            -1
            if robustness_comparison > 0
            else 1
        )

    energy_comparison = compare_error_energies(
        first.worst_case_error_energy,
        second.worst_case_error_energy,
    )

    if energy_comparison != 0:
        return energy_comparison

    if first.topology_id < second.topology_id:
        return -1

    if first.topology_id > second.topology_id:
        return 1

    return 0


def select_fastest_topology(
    records: Iterable[TopologyObjectiveRecord],
) -> TopologyObjectiveRecord:
    """Select one fastest topology with the formal tie-break sequence."""

    record_tuple = tuple(records)

    if not record_tuple:
        raise ValueError(
            "At least one objective record is required."
        )

    return sorted(
        record_tuple,
        key=cmp_to_key(
            _compare_fastest_selection
        ),
    )[0]


def _records_from_master(
    topology_master: pd.DataFrame,
) -> tuple[TopologyObjectiveRecord, ...]:
    """Extract validated formal objective records."""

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
            "Topology master is missing Pareto fields: "
            + ", ".join(missing_columns)
        )

    if topology_master.empty:
        raise ValueError(
            "Topology master cannot be empty."
        )

    if not topology_master[
        "metrics_complete"
    ].all():
        raise ValueError(
            "Pareto labeling requires complete formal metrics."
        )

    if not topology_master[
        "configuration_search_complete"
    ].all():
        raise ValueError(
            "Pareto labeling requires complete configuration searches."
        )

    if not topology_master[
        "node_size_global_complete"
    ].all():
        raise ValueError(
            "Global Pareto labeling requires a globally complete node size."
        )

    numeric_required_columns = [
        "edge_count",
        "single_edge_survive_count",
        "single_edge_survival_total",
        "settling_time_math_eps_0_02",
        "worst_case_error_energy",
    ]

    if topology_master[
        numeric_required_columns
    ].isna().any().any():
        raise ValueError(
            "Pareto objective columns cannot contain missing values."
        )

    node_counts = tuple(
        int(value)
        for value in topology_master[
            "node_count"
        ].unique()
    )

    if len(node_counts) != 1:
        raise ValueError(
            "One Pareto-labeling run must contain one node count."
        )

    records = tuple(
        TopologyObjectiveRecord(
            topology_id=str(
                row["topology_id"]
            ),
            readable_id=str(
                row["readable_id"]
            ),
            node_count=int(
                row["node_count"]
            ),
            configuration_id=str(
                row["configuration_id"]
            ),
            edge_count=int(
                row["edge_count"]
            ),
            survival_numerator=int(
                row["single_edge_survive_count"]
            ),
            survival_denominator=int(
                row["single_edge_survival_total"]
            ),
            settling_time=float(
                row["settling_time_math_eps_0_02"]
            ),
            worst_case_error_energy=float(
                row["worst_case_error_energy"]
            ),
        )
        for _, row in topology_master.iterrows()
    )

    return records


def label_topology_library_pareto(
    tables: TopologyLibraryTables,
) -> ParetoLabelingResult:
    """Apply configuration/global Pareto and fastest labels."""

    validate_topology_library_tables(
        tables
    )

    topology_master = tables.topology_master.copy(
        deep=True
    )

    topology_edges = tables.topology_edges.copy(
        deep=True
    )

    records = _records_from_master(
        topology_master
    )

    records_by_configuration: dict[
        str,
        list[TopologyObjectiveRecord],
    ] = {}

    for record in records:
        records_by_configuration.setdefault(
            record.configuration_id,
            [],
        ).append(record)

    configuration_pareto_ids: set[str] = set()
    configuration_fastest_ids: set[str] = set()

    for configuration_id in sorted(
        records_by_configuration
    ):
        configuration_records = tuple(
            records_by_configuration[
                configuration_id
            ]
        )

        configuration_pareto_ids.update(
            pareto_topology_ids(
                configuration_records
            )
        )

        configuration_fastest_ids.add(
            select_fastest_topology(
                configuration_records
            ).topology_id
        )

    global_pareto_ids = set(
        pareto_topology_ids(records)
    )

    node_size_main = select_fastest_topology(
        records
    )

    if not configuration_fastest_ids.issubset(
        configuration_pareto_ids
    ):
        raise RuntimeError(
            "A configuration-fastest topology is not configuration Pareto."
        )

    if node_size_main.topology_id not in global_pareto_ids:
        raise RuntimeError(
            "The node-size main topology is not globally Pareto."
        )

    topology_ids = topology_master[
        "topology_id"
    ].astype(str)

    topology_master[
        "is_config_pareto"
    ] = topology_ids.isin(
        configuration_pareto_ids
    ).astype("boolean")

    topology_master[
        "is_node_size_global_pareto"
    ] = topology_ids.isin(
        global_pareto_ids
    ).astype("boolean")

    topology_master[
        "is_configuration_fastest"
    ] = topology_ids.isin(
        configuration_fastest_ids
    ).astype("boolean")

    topology_master[
        "is_node_size_main"
    ] = (
        topology_ids
        == node_size_main.topology_id
    ).astype("boolean")

    topology_master[
        "pareto_complete"
    ] = True

    topology_master[
        "pareto_policy_version"
    ] = pd.Series(
        [
            PARETO_POLICY_VERSION
        ]
        * len(topology_master),
        index=topology_master.index,
        dtype="string",
    )

    labeled_tables = TopologyLibraryTables(
        topology_master=topology_master,
        topology_edges=topology_edges,
    )

    validate_topology_library_tables(
        labeled_tables
    )

    node_count = records[0].node_count

    summary = ParetoLabelingSummary(
        policy_version=PARETO_POLICY_VERSION,
        numerical_policy_version=(
            NUMERICAL_POLICY_VERSION
        ),
        node_count=node_count,
        topology_count=len(records),
        configuration_count=len(
            records_by_configuration
        ),
        configuration_pareto_count=len(
            configuration_pareto_ids
        ),
        global_pareto_count=len(
            global_pareto_ids
        ),
        configuration_fastest_count=len(
            configuration_fastest_ids
        ),
        node_size_main_count=1,
    )

    return ParetoLabelingResult(
        tables=labeled_tables,
        summary=summary,
    )


def build_pareto_views(
    tables: TopologyLibraryTables,
) -> ParetoViews:
    """Build stable CSV-ready Pareto and fastest-result views."""

    validate_topology_library_tables(
        tables
    )

    master = tables.topology_master

    if not master["pareto_complete"].all():
        raise ValueError(
            "Pareto views require completed Pareto labels."
        )

    sort_columns = [
        "node_count",
        "configuration_id",
        "edge_count",
        "settling_time_math_eps_0_02",
        "worst_case_error_energy",
        "topology_id",
    ]

    global_pareto = (
        master.loc[
            master[
                "is_node_size_global_pareto"
            ].fillna(False)
        ]
        .copy()
        .sort_values(
            sort_columns,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    configuration_fastest = (
        master.loc[
            master[
                "is_configuration_fastest"
            ].fillna(False)
        ]
        .copy()
        .sort_values(
            [
                "node_count",
                "configuration_id",
                "topology_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    node_size_main = (
        master.loc[
            master[
                "is_node_size_main"
            ].fillna(False)
        ]
        .copy()
        .sort_values(
            [
                "node_count",
                "topology_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    if global_pareto.empty:
        raise RuntimeError(
            "The global Pareto view cannot be empty."
        )

    configuration_count = int(
        master[
            "configuration_id"
        ].nunique()
    )

    if len(configuration_fastest) != configuration_count:
        raise RuntimeError(
            "Configuration-fastest view has an invalid row count."
        )

    if len(node_size_main) != 1:
        raise RuntimeError(
            "Node-size main view must contain exactly one row."
        )

    return ParetoViews(
        global_pareto=global_pareto,
        configuration_fastest=configuration_fastest,
        node_size_main=node_size_main,
    )
