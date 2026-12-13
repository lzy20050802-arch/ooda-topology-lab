"""Exact single-edge structural robustness metrics."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import pandas as pd

from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    normalize_edges,
    validate_topology,
)
from ooda_topology.storage import (
    TopologyLibraryTables,
    validate_topology_library_tables,
)


ROBUSTNESS_POLICY_VERSION: Final[str] = "robustness-1.0.0"


@dataclass(frozen=True, slots=True)
class SingleEdgeRobustnessMetrics:
    """Exact counts for full-edge and effective-edge fault survival."""

    edge_count: int
    single_edge_survive_count: int
    effective_edge_count: int
    effective_single_edge_survive_count: int
    root_incoming_edge_count: int

    def __post_init__(self) -> None:
        """Reject mathematically inconsistent robustness results."""

        positive_integer_fields = {
            "edge_count": self.edge_count,
            "effective_edge_count": self.effective_edge_count,
        }

        for field_name, value in positive_integer_fields.items():
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer."
                )

        non_negative_integer_fields = {
            "single_edge_survive_count": (
                self.single_edge_survive_count
            ),
            "effective_single_edge_survive_count": (
                self.effective_single_edge_survive_count
            ),
            "root_incoming_edge_count": (
                self.root_incoming_edge_count
            ),
        }

        for field_name, value in non_negative_integer_fields.items():
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )

        if self.single_edge_survive_count > self.edge_count:
            raise ValueError(
                "single_edge_survive_count cannot exceed edge_count."
            )

        if (
            self.effective_single_edge_survive_count
            > self.effective_edge_count
        ):
            raise ValueError(
                "effective survive count cannot exceed effective edge count."
            )

        if (
            self.effective_edge_count
            + self.root_incoming_edge_count
            != self.edge_count
        ):
            raise ValueError(
                "Effective and root-incoming edge counts must reproduce "
                "the complete edge count."
            )

        if (
            self.single_edge_survive_count
            != self.effective_single_edge_survive_count
            + self.root_incoming_edge_count
        ):
            raise ValueError(
                "Every root-incoming edge must be structurally noncritical."
            )

    @property
    def single_edge_survival_fraction(self) -> Fraction:
        """Return the formal full-edge robustness as an exact fraction."""

        return Fraction(
            self.single_edge_survive_count,
            self.edge_count,
        )

    @property
    def effective_single_edge_survival_fraction(
        self,
    ) -> Fraction:
        """Return effective robustness as an exact fraction."""

        return Fraction(
            self.effective_single_edge_survive_count,
            self.effective_edge_count,
        )

    @property
    def single_edge_survival_rate(self) -> float:
        """Return the formal robustness rate for storage and plotting."""

        return float(self.single_edge_survival_fraction)

    @property
    def effective_single_edge_survival_rate(self) -> float:
        """Return the effective robustness rate for storage and plotting."""

        return float(
            self.effective_single_edge_survival_fraction
        )


def compare_survival_fractions(
    left_success: int,
    left_total: int,
    right_success: int,
    right_total: int,
) -> int:
    """Compare two robustness ratios using exact integer arithmetic.

    Returns
    -------
    int
        1 when the left ratio is greater, 0 when equal, and -1 when less.
    """

    values = {
        "left_success": left_success,
        "left_total": left_total,
        "right_success": right_success,
        "right_total": right_total,
    }

    for field_name, value in values.items():
        if type(value) is not int:
            raise ValueError(
                f"{field_name} must be an integer."
            )

    if left_total <= 0 or right_total <= 0:
        raise ValueError(
            "Robustness denominators must be positive."
        )

    if not 0 <= left_success <= left_total:
        raise ValueError(
            "left_success must lie between zero and left_total."
        )

    if not 0 <= right_success <= right_total:
        raise ValueError(
            "right_success must lie between zero and right_total."
        )

    left_cross_product = left_success * right_total
    right_cross_product = right_success * left_total

    return (
        (left_cross_product > right_cross_product)
        - (left_cross_product < right_cross_product)
    )


def _failure_preserves_root_reachability(
    configuration: OODAConfiguration,
    normalized_edges: tuple[Edge, ...],
    failed_edge_index: int,
) -> bool:
    """Check root reachability after deleting one indexed edge."""

    node_order = configuration.canonical_nodes
    node_position = {
        node: index
        for index, node in enumerate(node_order)
    }

    outgoing_edges: list[list[tuple[int, int]]] = [
        []
        for _ in node_order
    ]

    for edge_index, (source, target) in enumerate(
        normalized_edges
    ):
        outgoing_edges[node_position[source]].append(
            (
                edge_index,
                node_position[target],
            )
        )

    root_index = node_position[configuration.root_node]
    visited_mask = 1 << root_index
    search_stack = [root_index]

    while search_stack:
        source_index = search_stack.pop()

        for edge_index, target_index in outgoing_edges[
            source_index
        ]:
            if edge_index == failed_edge_index:
                continue

            target_mask = 1 << target_index

            if visited_mask & target_mask:
                continue

            visited_mask |= target_mask
            search_stack.append(target_index)

    all_nodes_mask = (1 << len(node_order)) - 1

    return visited_mask == all_nodes_mask


def evaluate_single_edge_robustness(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> SingleEdgeRobustnessMetrics:
    """Evaluate every existing edge failure of one legal topology."""

    validation = validate_topology(
        configuration,
        edges,
    )

    if not validation.is_root_reachable:
        unreachable_text = ", ".join(
            validation.unreachable_followers
        )

        raise ValueError(
            "Single-edge robustness is defined only for legal "
            "root-reachable topologies; unreachable followers: "
            f"{unreachable_text}."
        )

    normalized_edges = normalize_edges(
        configuration,
        validation.normalized_edges,
    )

    root_node = configuration.root_node

    failure_survival_results = tuple(
        _failure_preserves_root_reachability(
            configuration,
            normalized_edges,
            failed_edge_index,
        )
        for failed_edge_index in range(
            len(normalized_edges)
        )
    )

    root_incoming_indices = {
        edge_index
        for edge_index, (_, target) in enumerate(
            normalized_edges
        )
        if target == root_node
    }

    effective_edge_indices = tuple(
        edge_index
        for edge_index in range(len(normalized_edges))
        if edge_index not in root_incoming_indices
    )

    return SingleEdgeRobustnessMetrics(
        edge_count=len(normalized_edges),
        single_edge_survive_count=sum(
            failure_survival_results
        ),
        effective_edge_count=len(
            effective_edge_indices
        ),
        effective_single_edge_survive_count=sum(
            failure_survival_results[edge_index]
            for edge_index in effective_edge_indices
        ),
        root_incoming_edge_count=len(
            root_incoming_indices
        ),
    )


def enrich_topology_library_robustness(
    tables: TopologyLibraryTables,
) -> TopologyLibraryTables:
    """Populate formal and effective robustness fields in a library."""

    validate_topology_library_tables(tables)

    topology_master = tables.topology_master.copy(
        deep=True
    )

    topology_edges = tables.topology_edges.copy(
        deep=True
    )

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
        SingleEdgeRobustnessMetrics,
    ] = {}

    for _, row in topology_master.iterrows():
        topology_id = str(row["topology_id"])

        configuration = OODAConfiguration(
            observe=int(row["observe_count"]),
            orient=int(row["orient_count"]),
            decide=int(row["decide_count"]),
            act=int(row["act_count"]),
        )

        if str(row["root_node"]) != configuration.root_node:
            raise ValueError(
                f"Unexpected root node for topology {topology_id}."
            )

        try:
            edges = edges_by_topology_id[topology_id]
        except KeyError as error:
            raise ValueError(
                f"Missing edge records for topology {topology_id}."
            ) from error

        metrics = evaluate_single_edge_robustness(
            configuration,
            edges,
        )

        if metrics.edge_count != int(row["edge_count"]):
            raise ValueError(
                f"Edge-count mismatch for topology {topology_id}."
            )

        metrics_by_topology_id[topology_id] = metrics

    topology_ids = topology_master[
        "topology_id"
    ].astype(str)

    topology_master["single_edge_survive_count"] = (
        topology_ids.map(
            lambda topology_id: metrics_by_topology_id[
                topology_id
            ].single_edge_survive_count
        ).astype("Int64")
    )

    topology_master["single_edge_survival_total"] = (
        topology_ids.map(
            lambda topology_id: metrics_by_topology_id[
                topology_id
            ].edge_count
        ).astype("Int64")
    )

    topology_master["single_edge_survival_rate"] = (
        topology_ids.map(
            lambda topology_id: metrics_by_topology_id[
                topology_id
            ].single_edge_survival_rate
        ).astype("Float64")
    )

    topology_master[
        "effective_single_edge_survive_count"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].effective_single_edge_survive_count
    ).astype("Int64")

    topology_master[
        "effective_single_edge_survival_total"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].effective_edge_count
    ).astype("Int64")

    topology_master[
        "effective_single_edge_survival_rate"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].effective_single_edge_survival_rate
    ).astype("Float64")

    topology_master["metric_policy_version"] = (
        pd.Series(
            [ROBUSTNESS_POLICY_VERSION]
            * len(topology_master),
            index=topology_master.index,
            dtype="string",
        )
    )

    enriched_tables = TopologyLibraryTables(
        topology_master=topology_master,
        topology_edges=topology_edges,
    )

    validate_topology_library_tables(
        enriched_tables
    )

    return enriched_tables