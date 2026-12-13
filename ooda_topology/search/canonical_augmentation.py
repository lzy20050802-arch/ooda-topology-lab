"""Exact canonical construction paths for root-reachable OODA topologies.

The generator works on the finite group of layer-preserving node permutations
that fixes OBS1.  It generates one representative per isomorphism orbit without
first scanning every labelled topology.

Correctness rests on a canonical-parent construction path:

* every root-reachable graph with n-1 edges is a rooted spanning arborescence;
* every root-reachable graph with more than n-1 edges has at least one removable
  edge whose deletion preserves root reachability;
* the canonical parent is obtained by canonicalizing the graph, deleting a
  deterministic removable edge, and canonicalizing again;
* children are formed from one absent-edge representative per automorphism orbit
  of the parent and are accepted only when their canonical parent is the parent.

This module does not start any eight-node production search and does not use
Step 50 empirical properties to eliminate candidates.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from time import perf_counter
from typing import Final, Iterator

from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    build_configuration_id,
    generate_allowed_edges,
    iter_layer_preserving_node_maps,
)


CANONICAL_AUGMENTATION_VERSION: Final[str] = "canonical-augmentation-1.0.0"
DEFAULT_CACHE_LIMIT: Final[int] = 200_000


@dataclass(frozen=True, slots=True)
class CanonicalAugmentationProfile:
    """Exact generated counts for one configuration and edge-count interval."""

    configuration_id: str
    configuration_tuple: tuple[int, int, int, int]
    node_count: int
    allowed_edge_count: int
    minimum_edge_count: int
    maximum_edge_count: int
    generated_count: int
    count_by_edge_count: tuple[tuple[int, int], ...]
    elapsed_seconds: float
    generated_per_second: float


@dataclass(frozen=True, slots=True)
class CanonicalAugmentationKernel:
    """Immutable public metadata for one exact construction-path kernel."""

    configuration: OODAConfiguration
    configuration_id: str
    allowed_edges: tuple[Edge, ...]
    group_size: int


class ExactCanonicalAugmentor:
    """Generate exact layer-preserving canonical root-reachable representatives."""

    def __init__(
        self,
        configuration: OODAConfiguration,
        *,
        cache_limit: int = DEFAULT_CACHE_LIMIT,
    ) -> None:
        if not 4 <= configuration.node_count <= 8:
            raise ValueError("canonical augmentation currently supports 4..8 nodes.")
        if type(cache_limit) is not int or cache_limit <= 0:
            raise ValueError("cache_limit must be a positive integer.")

        self.configuration = configuration
        self.configuration_id = build_configuration_id(configuration)
        self.allowed_edges = generate_allowed_edges(configuration)
        self.allowed_edge_count = len(self.allowed_edges)
        self.node_order = configuration.canonical_nodes
        self.node_position = {
            node: index for index, node in enumerate(self.node_order)
        }
        self.root_index = self.node_position["OBS1"]
        self.full_node_mask = (1 << configuration.node_count) - 1
        self.full_edge_mask = (1 << self.allowed_edge_count) - 1
        self.minimum_edge_count = configuration.node_count - 1
        self.cache_limit = cache_limit

        edge_position = {
            edge: index for index, edge in enumerate(self.allowed_edges)
        }

        self.edge_sources = tuple(
            self.node_position[source] for source, _ in self.allowed_edges
        )
        self.edge_target_bits = tuple(
            1 << self.node_position[target] for _, target in self.allowed_edges
        )

        follower_nodes = tuple(
            node for node in self.node_order if node != "OBS1"
        )
        incoming_by_follower: list[tuple[int, ...]] = []
        for follower in follower_nodes:
            indices = tuple(
                index
                for index, (_, target) in enumerate(self.allowed_edges)
                if target == follower
            )
            if not indices:
                raise RuntimeError("A follower has no legal incoming edge.")
            incoming_by_follower.append(indices)
        self.incoming_by_follower = tuple(incoming_by_follower)

        edge_maps: list[tuple[int, ...]] = []
        edge_image_bits: list[tuple[int, ...]] = []
        edge_image_lex_bits: list[tuple[int, ...]] = []
        lex_weights = tuple(
            1 << (self.allowed_edge_count - 1 - index)
            for index in range(self.allowed_edge_count)
        )

        for node_map in iter_layer_preserving_node_maps(configuration):
            edge_map = tuple(
                edge_position[(node_map[source], node_map[target])]
                for source, target in self.allowed_edges
            )
            edge_maps.append(edge_map)
            edge_image_bits.append(tuple(1 << target for target in edge_map))
            edge_image_lex_bits.append(
                tuple(lex_weights[target] for target in edge_map)
            )

        self.edge_maps = tuple(edge_maps)
        self.edge_image_bits = tuple(edge_image_bits)
        self.edge_image_lex_bits = tuple(edge_image_lex_bits)
        self.group_size = len(self.edge_maps)

        self._canonical_cache: dict[int, int] = {}
        self._reachable_cache: dict[int, bool] = {}
        self._parent_cache: dict[int, int | None] = {}
        self._automorphism_cache: dict[int, tuple[int, ...]] = {}

    @property
    def public_kernel(self) -> CanonicalAugmentationKernel:
        return CanonicalAugmentationKernel(
            configuration=self.configuration,
            configuration_id=self.configuration_id,
            allowed_edges=self.allowed_edges,
            group_size=self.group_size,
        )

    def _bounded_store(self, cache: dict, key: object, value: object) -> None:
        if len(cache) >= self.cache_limit:
            cache.clear()
        cache[key] = value

    def _validate_mask(self, mask: int) -> None:
        if type(mask) is not int or mask < 0:
            raise ValueError("mask must be a non-negative integer.")
        if mask >> self.allowed_edge_count:
            raise ValueError("mask contains an out-of-range edge.")

    def transform_mask(self, mask: int, permutation_index: int) -> int:
        """Apply one layer-preserving permutation to an edge mask."""

        self._validate_mask(mask)
        if not 0 <= permutation_index < self.group_size:
            raise ValueError("permutation_index lies outside the group.")

        image_bits = self.edge_image_bits[permutation_index]
        transformed = 0
        remaining = mask
        while remaining:
            edge_bit = remaining & -remaining
            edge_index = edge_bit.bit_length() - 1
            transformed |= image_bits[edge_index]
            remaining ^= edge_bit
        return transformed

    def canonicalize_mask(self, mask: int) -> int:
        """Return the exact historical lexicographically minimum orbit mask."""

        self._validate_mask(mask)
        cached = self._canonical_cache.get(mask)
        if cached is not None:
            return cached

        best_key: int | None = None
        best_mask = 0

        for image_bits, lex_bits in zip(
            self.edge_image_bits,
            self.edge_image_lex_bits,
            strict=True,
        ):
            transformed = 0
            lex_key = 0
            remaining = mask
            while remaining:
                edge_bit = remaining & -remaining
                edge_index = edge_bit.bit_length() - 1
                transformed |= image_bits[edge_index]
                lex_key |= lex_bits[edge_index]
                remaining ^= edge_bit

            if best_key is None or lex_key < best_key:
                best_key = lex_key
                best_mask = transformed

        self._bounded_store(self._canonical_cache, mask, best_mask)
        self._bounded_store(self._canonical_cache, best_mask, best_mask)
        return best_mask

    def is_canonical(self, mask: int) -> bool:
        return self.canonicalize_mask(mask) == mask

    def is_root_reachable(self, mask: int) -> bool:
        """Return exact root reachability using integer bit operations."""

        self._validate_mask(mask)
        cached = self._reachable_cache.get(mask)
        if cached is not None:
            return cached

        outgoing_masks = [0] * self.configuration.node_count
        remaining = mask
        while remaining:
            edge_bit = remaining & -remaining
            edge_index = edge_bit.bit_length() - 1
            outgoing_masks[self.edge_sources[edge_index]] |= (
                self.edge_target_bits[edge_index]
            )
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
                result = visited == self.full_node_mask
                self._bounded_store(self._reachable_cache, mask, result)
                return result
            visited = expanded

    def automorphism_indices(self, canonical_mask: int) -> tuple[int, ...]:
        """Return all group elements fixing one canonical parent exactly."""

        if not self.is_canonical(canonical_mask):
            raise ValueError("automorphism_indices requires a canonical mask.")
        cached = self._automorphism_cache.get(canonical_mask)
        if cached is not None:
            return cached

        indices = tuple(
            index
            for index in range(self.group_size)
            if self.transform_mask(canonical_mask, index) == canonical_mask
        )
        if not indices:
            raise RuntimeError("Every graph must have the identity automorphism.")
        self._bounded_store(
            self._automorphism_cache,
            canonical_mask,
            indices,
        )
        return indices

    def canonical_parent(self, mask: int) -> int | None:
        """Return the canonical parent orbit under deterministic edge deletion.

        Among all edges whose deletion preserves root reachability, the largest
        allowed-edge index in the canonical representative is deleted.  The
        result is canonicalized again.  Root-reachable n-1-edge arborescences
        are roots of the construction forest and therefore have no parent.
        """

        canonical_mask = self.canonicalize_mask(mask)
        cached = self._parent_cache.get(canonical_mask)
        if cached is not None or canonical_mask in self._parent_cache:
            return cached

        if not self.is_root_reachable(canonical_mask):
            raise ValueError("canonical_parent requires a root-reachable graph.")

        if canonical_mask.bit_count() == self.minimum_edge_count:
            self._bounded_store(self._parent_cache, canonical_mask, None)
            return None

        if canonical_mask.bit_count() < self.minimum_edge_count:
            raise ValueError("A root-reachable graph cannot have fewer than n-1 edges.")

        removable_index: int | None = None
        for edge_index in range(self.allowed_edge_count - 1, -1, -1):
            edge_bit = 1 << edge_index
            if not canonical_mask & edge_bit:
                continue
            candidate = canonical_mask ^ edge_bit
            if self.is_root_reachable(candidate):
                removable_index = edge_index
                break

        if removable_index is None:
            raise RuntimeError(
                "A root-reachable graph with more than n-1 edges must contain "
                "a removable edge outside a rooted spanning arborescence."
            )

        parent = self.canonicalize_mask(
            canonical_mask ^ (1 << removable_index)
        )
        if not self.is_root_reachable(parent):
            raise RuntimeError("Canonical parent unexpectedly lost root reachability.")
        if parent.bit_count() != canonical_mask.bit_count() - 1:
            raise RuntimeError("Canonical parent must remove exactly one edge.")

        self._bounded_store(self._parent_cache, canonical_mask, parent)
        return parent

    def absent_edge_orbit_representatives(
        self,
        canonical_parent: int,
    ) -> tuple[int, ...]:
        """Return one absent edge from each automorphism orbit of the parent."""

        if not self.is_canonical(canonical_parent):
            raise ValueError("canonical_parent must be canonical.")
        if not self.is_root_reachable(canonical_parent):
            raise ValueError("canonical_parent must be root reachable.")

        automorphisms = self.automorphism_indices(canonical_parent)
        unseen = {
            index
            for index in range(self.allowed_edge_count)
            if not canonical_parent & (1 << index)
        }
        representatives: list[int] = []

        while unseen:
            seed = min(unseen)
            orbit = {
                self.edge_maps[permutation_index][seed]
                for permutation_index in automorphisms
            }
            if not orbit <= unseen | (set(range(self.allowed_edge_count)) - unseen):
                raise RuntimeError("Invalid edge orbit encountered.")
            representatives.append(min(orbit))
            unseen.difference_update(orbit)

        return tuple(representatives)

    def iter_base_arborescences(self) -> Iterator[int]:
        """Yield every canonical root-reachable n-1-edge representative once."""

        incoming_groups = self.incoming_by_follower

        def recurse(position: int, mask: int) -> Iterator[int]:
            if position == len(incoming_groups):
                if self.is_root_reachable(mask) and self.is_canonical(mask):
                    yield mask
                return

            for edge_index in incoming_groups[position]:
                yield from recurse(position + 1, mask | (1 << edge_index))

        yield from recurse(0, 0)

    def canonical_children(self, canonical_parent: int) -> tuple[int, ...]:
        """Return every accepted canonical child of one canonical parent once."""

        if not self.is_canonical(canonical_parent):
            raise ValueError("canonical_parent must be canonical.")
        if not self.is_root_reachable(canonical_parent):
            raise ValueError("canonical_parent must be root reachable.")

        children: set[int] = set()
        for edge_index in self.absent_edge_orbit_representatives(canonical_parent):
            raw_child = canonical_parent | (1 << edge_index)
            canonical_child = self.canonicalize_mask(raw_child)
            if self.canonical_parent(canonical_child) == canonical_parent:
                children.add(canonical_child)

        return tuple(sorted(children))

    def iter_canonical_root_reachable_masks(
        self,
        *,
        maximum_edge_count: int | None = None,
    ) -> Iterator[int]:
        """Stream one representative per root-reachable isomorphism orbit."""

        if maximum_edge_count is None:
            maximum_edge_count = self.allowed_edge_count
        if not (
            self.minimum_edge_count
            <= maximum_edge_count
            <= self.allowed_edge_count
        ):
            raise ValueError("maximum_edge_count lies outside the valid range.")

        def descend(parent: int) -> Iterator[int]:
            yield parent
            if parent.bit_count() >= maximum_edge_count:
                return
            for child in self.canonical_children(parent):
                yield from descend(child)

        for base in self.iter_base_arborescences():
            yield from descend(base)

    def count_profile(
        self,
        *,
        maximum_edge_count: int | None = None,
    ) -> CanonicalAugmentationProfile:
        """Count streamed representatives without materializing the topology set."""

        if maximum_edge_count is None:
            maximum_edge_count = self.allowed_edge_count

        started = perf_counter()
        counts: Counter[int] = Counter()
        generated = 0
        for mask in self.iter_canonical_root_reachable_masks(
            maximum_edge_count=maximum_edge_count
        ):
            counts[mask.bit_count()] += 1
            generated += 1
        elapsed = perf_counter() - started
        throughput = float(generated) / elapsed if elapsed > 0.0 else float("inf")

        return CanonicalAugmentationProfile(
            configuration_id=self.configuration_id,
            configuration_tuple=self.configuration.configuration_tuple,
            node_count=self.configuration.node_count,
            allowed_edge_count=self.allowed_edge_count,
            minimum_edge_count=self.minimum_edge_count,
            maximum_edge_count=maximum_edge_count,
            generated_count=generated,
            count_by_edge_count=tuple(sorted(counts.items())),
            elapsed_seconds=elapsed,
            generated_per_second=throughput,
        )
