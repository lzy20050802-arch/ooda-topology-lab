"""Lossless bitmask backend for exact seven-node candidate generation.

The backend preserves the original fixed-edge-count combination order while
directly unranking only candidates in which every follower has nonzero
in-degree. It also implements exact root reachability and layer-preserving
canonicalization using compact integer bitmasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import Final

from ooda_topology.core.identity import (
    build_configuration_id,
    iter_layer_preserving_node_maps,
)
from ooda_topology.core.ooda import (
    Edge,
    OODAConfiguration,
    generate_allowed_edges,
)


SEVEN_NODE_FAST_BACKEND_VERSION: Final[str] = (
    "seven-node-fast-backend-1.0.0"
)


@dataclass(frozen=True, slots=True)
class FastCanonicalResult:
    """Exact canonical representative of one edge-mask orbit."""

    canonical_mask: int
    canonical_bitstring: str
    equivalent_labeled_count: int


@dataclass(frozen=True, slots=True)
class ReducedFixedEdgeProfile:
    """Exact reduced candidate count for one configuration and edge count."""

    configuration: OODAConfiguration
    configuration_id: str
    edge_count: int
    allowed_edge_count: int
    full_candidate_count: int
    reduced_candidate_count: int

    def __post_init__(self) -> None:
        """Reject inconsistent reduced-space records."""

        if self.configuration.node_count != 7:
            raise ValueError("A reduced seven-node profile needs seven nodes.")

        if self.configuration_id != build_configuration_id(
            self.configuration
        ):
            raise ValueError("configuration_id is inconsistent.")

        if not 0 <= self.edge_count <= self.allowed_edge_count:
            raise ValueError("edge_count lies outside the allowed range.")

        if not 0 <= self.reduced_candidate_count <= self.full_candidate_count:
            raise ValueError("Reduced count cannot exceed the full count.")


@dataclass(frozen=True, slots=True)
class ReducedCombinationPartition:
    """Stable rank interval in the filtered fixed-edge candidate space."""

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

    def __post_init__(self) -> None:
        """Validate exact partition coverage fields."""

        if self.configuration.node_count != 7:
            raise ValueError("A seven-node partition needs seven nodes.")

        if self.configuration_id != build_configuration_id(
            self.configuration
        ):
            raise ValueError("configuration_id is inconsistent.")

        if self.candidate_rank_start < 0:
            raise ValueError("candidate_rank_start must be non-negative.")

        if self.candidate_rank_end <= self.candidate_rank_start:
            raise ValueError("candidate_rank_end must exceed the start.")

        if self.candidate_rank_end > self.total_candidate_count:
            raise ValueError("The partition exceeds its reduced space.")

        if not 1 <= self.partition_index <= self.partition_count:
            raise ValueError("partition_index is outside the valid range.")

    @property
    def candidate_count(self) -> int:
        """Return the exact number of assigned reduced candidates."""

        return self.candidate_rank_end - self.candidate_rank_start


class FilteredCombinationIndexer:
    """Rank and unrank exact fixed-cardinality candidates with full coverage."""

    __slots__ = (
        "allowed_edge_count",
        "edge_count",
        "coverage_bits",
        "full_coverage_mask",
        "suffix_coverage",
        "_count_cache",
    )

    def __init__(
        self,
        coverage_bits: tuple[int, ...],
        *,
        edge_count: int,
        full_coverage_mask: int,
    ) -> None:
        """Build one dynamic-programming index for a fixed edge count."""

        allowed_edge_count = len(coverage_bits)

        if not 0 <= edge_count <= allowed_edge_count:
            raise ValueError("edge_count lies outside the allowed range.")

        if full_coverage_mask <= 0:
            raise ValueError("full_coverage_mask must be positive.")

        self.allowed_edge_count = allowed_edge_count
        self.edge_count = edge_count
        self.coverage_bits = coverage_bits
        self.full_coverage_mask = full_coverage_mask

        suffix: list[int] = [0] * (allowed_edge_count + 1)

        for index in range(allowed_edge_count - 1, -1, -1):
            suffix[index] = suffix[index + 1] | coverage_bits[index]

        self.suffix_coverage = tuple(suffix)
        self._count_cache: dict[tuple[int, int, int], int] = {}

    def _count(
        self,
        start_index: int,
        remaining_edges: int,
        covered_mask: int,
    ) -> int:
        """Count valid suffix combinations with memoized exact recursion."""

        key = (start_index, remaining_edges, covered_mask)
        cached = self._count_cache.get(key)

        if cached is not None:
            return cached

        if remaining_edges == 0:
            result = int(covered_mask == self.full_coverage_mask)
            self._count_cache[key] = result
            return result

        if (
            remaining_edges < 0
            or self.allowed_edge_count - start_index < remaining_edges
        ):
            self._count_cache[key] = 0
            return 0

        possible_coverage = covered_mask | self.suffix_coverage[start_index]

        if possible_coverage != self.full_coverage_mask:
            self._count_cache[key] = 0
            return 0

        without_current = self._count(
            start_index + 1,
            remaining_edges,
            covered_mask,
        )

        with_current = self._count(
            start_index + 1,
            remaining_edges - 1,
            covered_mask | self.coverage_bits[start_index],
        )

        result = without_current + with_current
        self._count_cache[key] = result
        return result

    @property
    def total_count(self) -> int:
        """Return the exact reduced fixed-edge candidate count."""

        return self._count(
            0,
            self.edge_count,
            0,
        )

    def unrank_mask(self, rank: int) -> int:
        """Return the reduced candidate at an original-combination lexicographic rank."""

        total = self.total_count

        if type(rank) is not int or not 0 <= rank < total:
            raise ValueError(
                f"rank must be an integer from 0 to {total - 1}."
            )

        selected_mask = 0
        covered_mask = 0
        remaining_rank = rank
        next_minimum_index = 0

        for position in range(self.edge_count):
            remaining_after_choice = self.edge_count - position - 1
            latest_candidate = self.allowed_edge_count - (
                self.edge_count - position
            )

            for candidate_index in range(
                next_minimum_index,
                latest_candidate + 1,
            ):
                completion_count = self._count(
                    candidate_index + 1,
                    remaining_after_choice,
                    covered_mask | self.coverage_bits[candidate_index],
                )

                if remaining_rank < completion_count:
                    selected_mask |= 1 << candidate_index
                    covered_mask |= self.coverage_bits[candidate_index]
                    next_minimum_index = candidate_index + 1
                    break

                remaining_rank -= completion_count
            else:
                raise RuntimeError(
                    "Filtered combination unranking failed internally."
                )

        if covered_mask != self.full_coverage_mask:
            raise RuntimeError("Unranked candidate does not cover all followers.")

        return selected_mask

    def rank_mask(self, edge_mask: int) -> int:
        """Return the reduced rank of one valid fixed-edge candidate mask."""

        if type(edge_mask) is not int or edge_mask < 0:
            raise ValueError("edge_mask must be a non-negative integer.")

        if edge_mask.bit_count() != self.edge_count:
            raise ValueError("edge_mask has an unexpected edge count.")

        if edge_mask >> self.allowed_edge_count:
            raise ValueError("edge_mask contains an out-of-range edge.")

        selected_indices = tuple(
            index
            for index in range(self.allowed_edge_count)
            if edge_mask & (1 << index)
        )

        covered_mask = 0

        for index in selected_indices:
            covered_mask |= self.coverage_bits[index]

        if covered_mask != self.full_coverage_mask:
            raise ValueError("edge_mask leaves at least one follower with zero input.")

        rank = 0
        covered_mask = 0
        next_minimum_index = 0

        for position, selected_index in enumerate(selected_indices):
            remaining_after_choice = self.edge_count - position - 1

            for candidate_index in range(
                next_minimum_index,
                selected_index,
            ):
                rank += self._count(
                    candidate_index + 1,
                    remaining_after_choice,
                    covered_mask | self.coverage_bits[candidate_index],
                )

            covered_mask |= self.coverage_bits[selected_index]
            next_minimum_index = selected_index + 1

        return rank


class SevenNodeBitmaskKernel:
    """Precomputed exact operations for one seven-node OODA configuration."""

    __slots__ = (
        "configuration",
        "configuration_id",
        "allowed_edges",
        "allowed_edge_count",
        "node_order",
        "node_position",
        "root_index",
        "full_node_mask",
        "full_follower_coverage_mask",
        "coverage_bits",
        "edge_sources",
        "edge_target_bits",
        "permutation_edge_maps",
        "lex_weights",
    )

    def __init__(self, configuration: OODAConfiguration) -> None:
        """Precompute bit-level reachability and canonicalization tables."""

        if configuration.node_count != 7:
            raise ValueError("SevenNodeBitmaskKernel requires seven nodes.")

        self.configuration = configuration
        self.configuration_id = build_configuration_id(configuration)
        self.allowed_edges = generate_allowed_edges(configuration)
        self.allowed_edge_count = len(self.allowed_edges)
        self.node_order = configuration.canonical_nodes
        self.node_position = {
            node: index
            for index, node in enumerate(self.node_order)
        }
        self.root_index = self.node_position[configuration.root_node]
        self.full_node_mask = (1 << configuration.node_count) - 1

        follower_nodes = tuple(
            node
            for node in self.node_order
            if node != configuration.root_node
        )
        follower_position = {
            node: index
            for index, node in enumerate(follower_nodes)
        }
        self.full_follower_coverage_mask = (
            1 << len(follower_nodes)
        ) - 1

        coverage_bits: list[int] = []
        edge_sources: list[int] = []
        edge_target_bits: list[int] = []

        for source, target in self.allowed_edges:
            edge_sources.append(self.node_position[source])
            edge_target_bits.append(1 << self.node_position[target])

            if target == configuration.root_node:
                coverage_bits.append(0)
            else:
                coverage_bits.append(1 << follower_position[target])

        self.coverage_bits = tuple(coverage_bits)
        self.edge_sources = tuple(edge_sources)
        self.edge_target_bits = tuple(edge_target_bits)
        self.lex_weights = tuple(
            1 << (self.allowed_edge_count - 1 - index)
            for index in range(self.allowed_edge_count)
        )

        edge_position = {
            edge: index
            for index, edge in enumerate(self.allowed_edges)
        }
        permutation_edge_maps: list[tuple[int, ...]] = []

        for node_map in iter_layer_preserving_node_maps(configuration):
            permutation_edge_maps.append(
                tuple(
                    edge_position[
                        (
                            node_map[source],
                            node_map[target],
                        )
                    ]
                    for source, target in self.allowed_edges
                )
            )

        self.permutation_edge_maps = tuple(permutation_edge_maps)

    @lru_cache(maxsize=None)
    def build_indexer(
        self,
        edge_count: int,
    ) -> FilteredCombinationIndexer:
        """Build and cache one exact fixed-edge reduced indexer."""

        return FilteredCombinationIndexer(
            self.coverage_bits,
            edge_count=edge_count,
            full_coverage_mask=self.full_follower_coverage_mask,
        )

    def mask_to_edges(self, edge_mask: int) -> tuple[Edge, ...]:
        """Convert one validated bitmask to canonical allowed-edge order."""

        self._validate_edge_mask(edge_mask)

        return tuple(
            edge
            for index, edge in enumerate(self.allowed_edges)
            if edge_mask & (1 << index)
        )

    def mask_to_bitstring(self, edge_mask: int) -> str:
        """Return the exact historical canonical bitstring representation."""

        self._validate_edge_mask(edge_mask)

        return "".join(
            "1" if edge_mask & (1 << index) else "0"
            for index in range(self.allowed_edge_count)
        )

    def _validate_edge_mask(self, edge_mask: int) -> None:
        """Reject malformed edge masks."""

        if type(edge_mask) is not int or edge_mask < 0:
            raise ValueError("edge_mask must be a non-negative integer.")

        if edge_mask >> self.allowed_edge_count:
            raise ValueError("edge_mask contains an out-of-range edge.")

    def is_root_reachable(self, edge_mask: int) -> bool:
        """Return exact root reachability using only integer bit operations."""

        self._validate_edge_mask(edge_mask)

        outgoing_masks = [0] * self.configuration.node_count
        remaining = edge_mask

        while remaining:
            edge_bit = remaining & -remaining
            edge_index = edge_bit.bit_length() - 1
            source_index = self.edge_sources[edge_index]
            outgoing_masks[source_index] |= self.edge_target_bits[edge_index]
            remaining ^= edge_bit

        visited = 1 << self.root_index

        while True:
            expanded = visited
            frontier = visited

            while frontier:
                node_bit = frontier & -frontier
                node_index = node_bit.bit_length() - 1
                expanded |= outgoing_masks[node_index]
                frontier ^= node_bit

            if expanded == visited:
                return visited == self.full_node_mask

            visited = expanded

    def canonicalize_mask(
        self,
        edge_mask: int,
    ) -> FastCanonicalResult:
        """Return the exact old-contract layer-preserving canonical representative."""

        self._validate_edge_mask(edge_mask)

        transformed_masks: set[int] = set()
        best_key: int | None = None
        best_mask = 0

        for edge_map in self.permutation_edge_maps:
            transformed_mask = 0
            lex_key = 0
            remaining = edge_mask

            while remaining:
                edge_bit = remaining & -remaining
                old_index = edge_bit.bit_length() - 1
                new_index = edge_map[old_index]
                transformed_mask |= 1 << new_index
                lex_key |= self.lex_weights[new_index]
                remaining ^= edge_bit

            transformed_masks.add(transformed_mask)

            if best_key is None or lex_key < best_key:
                best_key = lex_key
                best_mask = transformed_mask

        if best_key is None:
            best_key = 0

        return FastCanonicalResult(
            canonical_mask=best_mask,
            canonical_bitstring=f"{best_key:0{self.allowed_edge_count}b}",
            equivalent_labeled_count=len(transformed_masks),
        )

    def canonical_digest(self, edge_mask: int) -> str:
        """Return a compact deterministic digest for benchmark consistency checks."""

        result = self.canonicalize_mask(edge_mask)
        payload = (
            f"{result.canonical_bitstring}:"
            f"{result.equivalent_labeled_count}"
        ).encode("ascii")
        return sha256(payload).hexdigest()


@lru_cache(maxsize=None)
def build_seven_node_bitmask_kernel(
    configuration_tuple: tuple[int, int, int, int],
) -> SevenNodeBitmaskKernel:
    """Build one cached seven-node kernel from a stable configuration tuple."""

    return SevenNodeBitmaskKernel(
        OODAConfiguration(
            observe=configuration_tuple[0],
            orient=configuration_tuple[1],
            decide=configuration_tuple[2],
            act=configuration_tuple[3],
        )
    )


def count_reduced_fixed_edge_candidates(
    configuration: OODAConfiguration,
    edge_count: int,
) -> int:
    """Count exact fixed-edge candidates with nonzero follower in-degree."""

    kernel = build_seven_node_bitmask_kernel(
        configuration.configuration_tuple
    )
    return kernel.build_indexer(edge_count).total_count


def build_reduced_fixed_edge_profiles(
    configuration: OODAConfiguration,
) -> tuple[ReducedFixedEdgeProfile, ...]:
    """Return every exact fixed-edge reduced count for one configuration."""

    from math import comb

    kernel = build_seven_node_bitmask_kernel(
        configuration.configuration_tuple
    )

    return tuple(
        ReducedFixedEdgeProfile(
            configuration=configuration,
            configuration_id=kernel.configuration_id,
            edge_count=edge_count,
            allowed_edge_count=kernel.allowed_edge_count,
            full_candidate_count=comb(
                kernel.allowed_edge_count,
                edge_count,
            ),
            reduced_candidate_count=(
                kernel.build_indexer(edge_count).total_count
            ),
        )
        for edge_count in range(
            configuration.node_count - 1,
            kernel.allowed_edge_count + 1,
        )
    )


def build_reduced_combination_partitions(
    configuration: OODAConfiguration,
    *,
    edge_count: int,
    partition_size: int,
) -> tuple[ReducedCombinationPartition, ...]:
    """Build stable intervals in the exact filtered combination order."""

    if type(partition_size) is not int or partition_size <= 0:
        raise ValueError("partition_size must be a positive integer.")

    kernel = build_seven_node_bitmask_kernel(
        configuration.configuration_tuple
    )
    total = kernel.build_indexer(edge_count).total_count

    if total == 0:
        return ()

    partition_count = (total + partition_size - 1) // partition_size

    return tuple(
        ReducedCombinationPartition(
            configuration=configuration,
            configuration_id=kernel.configuration_id,
            edge_count=edge_count,
            allowed_edge_count=kernel.allowed_edge_count,
            candidate_rank_start=index * partition_size,
            candidate_rank_end=min(
                (index + 1) * partition_size,
                total,
            ),
            total_candidate_count=total,
            partition_index=index + 1,
            partition_count=partition_count,
            partition_id=(
                f"{kernel.configuration_id}"
                f"_M{edge_count:03d}"
                f"_NZIN_P{index + 1:06d}"
            ),
        )
        for index in range(partition_count)
    )
