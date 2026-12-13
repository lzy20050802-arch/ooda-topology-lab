"""Strict settling-time bundles and formal library enrichment."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from ooda_topology.core import Edge, OODAConfiguration
from ooda_topology.metrics.basis_settling import (
    BasisSettlingTimeResult,
    evaluate_basis_settling_time,
)
from ooda_topology.metrics.energy import (
    LOGICAL_METRIC_POLICY_VERSION,
)
from ooda_topology.metrics.settling import (
    StrictSettlingTimeResult,
    evaluate_math_settling_time,
)
from ooda_topology.storage import (
    TopologyLibraryTables,
    validate_topology_library_tables,
)


SETTLING_BUNDLE_POLICY_VERSION: Final[str] = (
    "settling-bundle-1.0.0"
)


@dataclass(frozen=True, slots=True)
class SettlingMetricBundle:
    """All formal and compatibility settling metrics for one topology."""

    math_eps_0_01: StrictSettlingTimeResult
    math_eps_0_02: StrictSettlingTimeResult
    math_eps_0_05: StrictSettlingTimeResult
    basis_eps_0_02: BasisSettlingTimeResult
    time_tolerance: float
    policy_version: str = SETTLING_BUNDLE_POLICY_VERSION

    def __post_init__(self) -> None:
        """Validate one complete settling-metric bundle."""

        if (
            not np.isfinite(self.time_tolerance)
            or self.time_tolerance <= 0.0
        ):
            raise ValueError(
                "time_tolerance must be finite and positive."
            )

        if not (
            self.math_eps_0_01.threshold == 0.01
            and self.math_eps_0_02.threshold == 0.02
            and self.math_eps_0_05.threshold == 0.05
            and self.basis_eps_0_02.threshold == 0.02
        ):
            raise ValueError(
                "The settling bundle contains unexpected thresholds."
            )

        if not (
            self.math_eps_0_01.settling_time
            >= self.math_eps_0_02.settling_time
            >= self.math_eps_0_05.settling_time
        ):
            raise ValueError(
                "Mathematical settling times violate threshold ordering."
            )

        if (
            self.basis_eps_0_02.worst_basis_settling_time
            > self.math_eps_0_02.settling_time
            + 2.0 * self.time_tolerance
        ):
            raise ValueError(
                "The standard-basis metric exceeds the mathematical "
                "worst-case metric."
            )


def evaluate_settling_metric_bundle(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
    *,
    time_tolerance: float = 1e-7,
) -> SettlingMetricBundle:
    """Evaluate three mathematical thresholds and one basis metric."""

    if isinstance(time_tolerance, bool):
        raise ValueError(
            "time_tolerance must be finite and positive."
        )

    validated_tolerance = float(time_tolerance)

    if (
        not np.isfinite(validated_tolerance)
        or validated_tolerance <= 0.0
    ):
        raise ValueError(
            "time_tolerance must be finite and positive."
        )

    edge_tuple = tuple(edges)

    math_eps_0_01 = evaluate_math_settling_time(
        configuration,
        edge_tuple,
        threshold=0.01,
        time_tolerance=validated_tolerance,
    )

    math_eps_0_02 = evaluate_math_settling_time(
        configuration,
        edge_tuple,
        threshold=0.02,
        time_tolerance=validated_tolerance,
    )

    math_eps_0_05 = evaluate_math_settling_time(
        configuration,
        edge_tuple,
        threshold=0.05,
        time_tolerance=validated_tolerance,
    )

    basis_eps_0_02 = evaluate_basis_settling_time(
        configuration,
        edge_tuple,
        threshold=0.02,
        time_tolerance=validated_tolerance,
    )

    return SettlingMetricBundle(
        math_eps_0_01=math_eps_0_01,
        math_eps_0_02=math_eps_0_02,
        math_eps_0_05=math_eps_0_05,
        basis_eps_0_02=basis_eps_0_02,
        time_tolerance=validated_tolerance,
    )


def enrich_topology_library_settling(
    tables: TopologyLibraryTables,
    *,
    time_tolerance: float = 1e-7,
) -> TopologyLibraryTables:
    """Populate all strict settling-time fields in a formal library."""

    validate_topology_library_tables(tables)

    if isinstance(time_tolerance, bool):
        raise ValueError(
            "time_tolerance must be finite and positive."
        )

    validated_tolerance = float(time_tolerance)

    if (
        not np.isfinite(validated_tolerance)
        or validated_tolerance <= 0.0
    ):
        raise ValueError(
            "time_tolerance must be finite and positive."
        )

    topology_master = tables.topology_master.copy(deep=True)
    topology_edges = tables.topology_edges.copy(deep=True)

    edges_by_topology_id = {
        str(topology_id): tuple(
            (
                str(source),
                str(target),
            )
            for source, target in group.sort_values(
                "edge_index"
            )[
                [
                    "source_node",
                    "target_node",
                ]
            ].itertuples(
                index=False,
                name=None,
            )
        )
        for topology_id, group in topology_edges.groupby(
            "topology_id",
            sort=False,
        )
    }

    metrics_by_topology_id: dict[
        str,
        SettlingMetricBundle,
    ] = {}

    for _, row in topology_master.iterrows():
        topology_id = str(row["topology_id"])

        configuration = OODAConfiguration(
            observe=int(row["observe_count"]),
            orient=int(row["orient_count"]),
            decide=int(row["decide_count"]),
            act=int(row["act_count"]),
        )

        try:
            edges = edges_by_topology_id[topology_id]
        except KeyError as error:
            raise ValueError(
                f"Missing edge records for topology {topology_id}."
            ) from error

        metrics_by_topology_id[
            topology_id
        ] = evaluate_settling_metric_bundle(
            configuration,
            edges,
            time_tolerance=validated_tolerance,
        )

    topology_ids = topology_master[
        "topology_id"
    ].astype(str)

    def metric(
        topology_id: str,
    ) -> SettlingMetricBundle:
        return metrics_by_topology_id[topology_id]

    topology_master[
        "settling_time_math_eps_0_01"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).math_eps_0_01.settling_time
    ).astype("Float64")

    topology_master[
        "settling_time_math_eps_0_02"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).math_eps_0_02.settling_time
    ).astype("Float64")

    topology_master[
        "settling_time_math_eps_0_05"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).math_eps_0_05.settling_time
    ).astype("Float64")

    topology_master[
        "settling_time_basis_eps_0_02"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).basis_eps_0_02.worst_basis_settling_time
    ).astype("Float64")

    topology_master[
        "settling_time_math_uncertainty_eps_0_01"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).math_eps_0_01.uncertainty_width
    ).astype("Float64")

    topology_master[
        "settling_time_math_uncertainty_eps_0_02"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).math_eps_0_02.uncertainty_width
    ).astype("Float64")

    topology_master[
        "settling_time_math_uncertainty_eps_0_05"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).math_eps_0_05.uncertainty_width
    ).astype("Float64")

    topology_master[
        "settling_time_basis_uncertainty_eps_0_02"
    ] = topology_ids.map(
        lambda topology_id: metric(
            topology_id
        ).basis_eps_0_02.maximum_uncertainty_width
    ).astype("Float64")

    topology_master[
        "settling_time_tolerance"
    ] = validated_tolerance

    topology_master[
        "settling_metric_complete"
    ] = True

    topology_master[
        "settling_time_policy_version"
    ] = pd.Series(
        [SETTLING_BUNDLE_POLICY_VERSION] * len(topology_master),
        index=topology_master.index,
        dtype="string",
    )

    topology_master[
        "metric_policy_version"
    ] = pd.Series(
        [LOGICAL_METRIC_POLICY_VERSION] * len(topology_master),
        index=topology_master.index,
        dtype="string",
    )

    robustness_columns = [
        "single_edge_survive_count",
        "single_edge_survival_total",
        "single_edge_survival_rate",
        "effective_single_edge_survive_count",
        "effective_single_edge_survival_total",
        "effective_single_edge_survival_rate",
    ]

    robustness_complete = topology_master[
        robustness_columns
    ].notna().all(axis=1)

    topology_master[
        "metrics_complete"
    ] = (
        robustness_complete
        & topology_master["energy_metric_complete"]
        & topology_master["settling_metric_complete"]
    )

    enriched_tables = TopologyLibraryTables(
        topology_master=topology_master,
        topology_edges=topology_edges,
    )

    validate_topology_library_tables(enriched_tables)

    return enriched_tables
