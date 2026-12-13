"""Deterministic combination ranking and stable search partitions."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import comb

from ooda_topology.core.identity import (
    build_configuration_id,
    normalize_edges,
)
from ooda_topology.core.ooda import (
    Edge,
    OODAConfiguration,
    generate_allowed_edges,
)


def _validate_combination_dimensions(
    item_count: int,
    selection_count: int,
) -> None:
    """Validate the size of a fixed-cardinality combination space."""

    if type(item_count) is not int or item_count < 0:
        raise ValueError(
            "item_count must be a non-negative integer."
        )

    if (
        type(selection_count) is not int
        or selection_count < 0
        or selection_count > item_count
    ):
        raise ValueError(
            "selection_count must be an integer between 0 and item_count."
        )


def combination_count(
    item_count: int,
    selection_count: int,
) -> int:
    """Return the exact number of fixed-cardinality combinations."""

    _validate_combination_dimensions(
        item_count,
        selection_count,
    )

    return comb(item_count, selection_count)


def rank_combination(
    item_count: int,
    selection_count: int,
    combination: Iterable[int],
) -> int:
    """Return the zero-based lexicographic rank of one combination.

    The ordering exactly matches itertools.combinations(range(item_count),
    selection_count).
    """

    _validate_combination_dimensions(
        item_count,
        selection_count,
    )

    selected_indices = tuple(combination)

    if len(selected_indices) != selection_count:
        raise ValueError(
            "The combination length must equal selection_count."
        )

    if any(type(index) is not int for index in selected_indices):
        raise ValueError(
            "Combination indices must be integers."
        )

    if any(
        index < 0 or index >= item_count
        for index in selected_indices
    ):
        raise ValueError(
            "Combination indices must lie inside the item range."
        )

    if any(
        left >= right
        for left, right in zip(
            selected_indices,
            selected_indices[1:],
        )
    ):
        raise ValueError(
            "Combination indices must be strictly increasing."
        )

    rank = 0
    previous_index = -1

    for position, selected_index in enumerate(selected_indices):
        remaining_slots = selection_count - position - 1

        for skipped_index in range(
            previous_index + 1,
            selected_index,
        ):
            rank += comb(
                item_count - skipped_index - 1,
                remaining_slots,
            )

        previous_index = selected_index

    return rank


def unrank_combination(
    item_count: int,
    selection_count: int,
    rank: int,
) -> tuple[int, ...]:
    """Return the combination at a zero-based lexicographic rank."""

    _validate_combination_dimensions(
        item_count,
        selection_count,
    )

    total_count = comb(item_count, selection_count)

    if (
        type(rank) is not int
        or rank < 0
        or rank >= total_count
    ):
        raise ValueError(
            f"rank must be an integer from 0 to {total_count - 1}."
        )

    if selection_count == 0:
        return ()

    selected_indices: list[int] = []
    remaining_rank = rank
    next_minimum_index = 0

    for position in range(selection_count):
        remaining_slots = selection_count - position - 1
        latest_possible_index = item_count - (
            selection_count - position
        )

        for candidate_index in range(
            next_minimum_index,
            latest_possible_index + 1,
        ):
            suffix_count = comb(
                item_count - candidate_index - 1,
                remaining_slots,
            )

            if remaining_rank < suffix_count:
                selected_indices.append(candidate_index)
                next_minimum_index = candidate_index + 1
                break

            remaining_rank -= suffix_count
        else:
            raise RuntimeError(
                "Combination unranking failed because of an internal error."
            )

    return tuple(selected_indices)


def edge_combination_from_rank(
    configuration: OODAConfiguration,
    edge_count: int,
    rank: int,
) -> tuple[Edge, ...]:
    """Return the legal allowed-edge subset at a stable combination rank."""

    allowed_edges = generate_allowed_edges(configuration)

    selected_indices = unrank_combination(
        item_count=len(allowed_edges),
        selection_count=edge_count,
        rank=rank,
    )

    return tuple(
        allowed_edges[index]
        for index in selected_indices
    )


def rank_edge_combination(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> int:
    """Return the stable combination rank of one legal edge subset."""

    normalized_edges = normalize_edges(
        configuration,
        edges,
    )

    allowed_edges = generate_allowed_edges(configuration)

    edge_position = {
        edge: index
        for index, edge in enumerate(allowed_edges)
    }

    selected_indices = tuple(
        edge_position[edge]
        for edge in normalized_edges
    )

    return rank_combination(
        item_count=len(allowed_edges),
        selection_count=len(selected_indices),
        combination=selected_indices,
    )


@dataclass(frozen=True, slots=True)
class CombinationPartition:
    """One stable interval of a fixed-edge-count candidate space."""

    configuration: OODAConfiguration
    configuration_id: str
    edge_count: int
    allowed_edge_count: int
    candidate_rank_start: int
    candidate_rank_end: int
    total_candidate_count: int
    partition_index: int
    partition_count: int
    partition_id: str

    @property
    def candidate_count(self) -> int:
        """Return the number of candidates assigned to this partition."""

        return self.candidate_rank_end - self.candidate_rank_start


def build_combination_partitions(
    configuration: OODAConfiguration,
    edge_count: int,
    partition_size: int,
) -> tuple[CombinationPartition, ...]:
    """Split one fixed-edge-count search space into stable rank intervals."""

    allowed_edge_count = len(
        generate_allowed_edges(configuration)
    )

    _validate_combination_dimensions(
        allowed_edge_count,
        edge_count,
    )

    if type(partition_size) is not int or partition_size <= 0:
        raise ValueError(
            "partition_size must be a positive integer."
        )

    total_candidate_count = comb(
        allowed_edge_count,
        edge_count,
    )

    partition_count = (
        total_candidate_count + partition_size - 1
    ) // partition_size

    configuration_id = build_configuration_id(
        configuration
    )

    partitions: list[CombinationPartition] = []

    for zero_based_index in range(partition_count):
        partition_index = zero_based_index + 1

        candidate_rank_start = (
            zero_based_index * partition_size
        )

        candidate_rank_end = min(
            candidate_rank_start + partition_size,
            total_candidate_count,
        )

        partition_id = (
            f"{configuration_id}"
            f"_M{edge_count:03d}"
            f"_P{partition_index:06d}"
        )

        partitions.append(
            CombinationPartition(
                configuration=configuration,
                configuration_id=configuration_id,
                edge_count=edge_count,
                allowed_edge_count=allowed_edge_count,
                candidate_rank_start=candidate_rank_start,
                candidate_rank_end=candidate_rank_end,
                total_candidate_count=total_candidate_count,
                partition_index=partition_index,
                partition_count=partition_count,
                partition_id=partition_id,
            )
        )

    return tuple(partitions)


def iter_partition_edge_sets(
    partition: CombinationPartition,
) -> Iterator[tuple[Edge, ...]]:
    """Yield every edge subset assigned to a stable partition."""

    for candidate_rank in range(
        partition.candidate_rank_start,
        partition.candidate_rank_end,
    ):
        yield edge_combination_from_rank(
            configuration=partition.configuration,
            edge_count=partition.edge_count,
            rank=candidate_rank,
        )