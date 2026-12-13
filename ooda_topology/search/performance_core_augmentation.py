"""Exact direct augmentation of cross-configuration OODA performance cores.

A performance core contains only edges that can affect follower dynamics or
root reachability: root-to-follower edges and follower-to-follower edges.
Edges into the fixed root OBS1 are excluded and can be restored analytically
later as established in Step52 Phase C.

This module generates one representative per rooted-core isomorphism orbit
under all follower permutations.  It uses a canonical construction path:

* minimum-edge roots are unlabeled rooted spanning arborescences;
* every denser root-reachable core has a deterministic canonical parent made by
  deleting one root-reachability-noncritical edge;
* children are extended from one missing-edge representative per automorphism
  orbit and accepted only when their canonical parent is the current parent;
* the OODA-union condition follower-SCC-count >= 3 is downward closed under
  edge deletion and anti-monotone under edge addition, so inadmissible branches
  can be pruned exactly.

Canonicalization is exact.  A stable directed color refinement first fixes a
canonical ordering of invariant color cells, then only permutations inside
unresolved cells are enumerated.  Every graph automorphism preserves the stable
color partition, so this reduces work without changing isomorphism classes.

The module is validation/analysis infrastructure.  It does not start formal
8-node production and does not authorize a global 8-node Pareto claim.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Final, Iterator, Sequence

import networkx as nx

from ooda_topology.search.performance_core_factorization import (
    canonicalize_performance_core,
    core_code_to_edges,
    is_root_reachable_core,
    ooda_union_admissible_by_scc,
    universal_core_edges,
)

STEP52_PHASE_D_VERSION: Final[str] = "performance-core-augmentation-1.0.0"
DEFAULT_CACHE_LIMIT: Final[int] = 300_000


@dataclass(frozen=True, slots=True)
class PerformanceCoreProfile:
    """One exact direct-generation profile."""

    follower_count: int
    minimum_edge_count: int
    maximum_edge_count: int
    generated_count: int
    count_by_edge_count: tuple[tuple[int, int], ...]
    base_core_count: int
    elapsed_seconds: float
    generated_per_second: float


@dataclass(frozen=True, slots=True)
class ConfigurationReconstruction:
    """Exact OODA-label information reconstructed from one performance core."""

    admissible_configuration_tuples: tuple[tuple[int, int, int, int], ...]
    maximum_observe_follower_count: int
    possible_root_incoming_edge_counts: tuple[int, ...]


@lru_cache(maxsize=16)
def _edge_position(follower_count: int) -> dict[tuple[int, int], int]:
    return {
        edge: index
        for index, edge in enumerate(universal_core_edges(follower_count))
    }


def _validate_follower_count(follower_count: int) -> None:
    if type(follower_count) is not int or not 3 <= follower_count <= 7:
        raise ValueError("follower_count must be an integer in [3, 7].")


def _validate_code(code: int, follower_count: int) -> None:
    _validate_follower_count(follower_count)
    if type(code) is not int or code < 0:
        raise ValueError("code must be a non-negative integer.")
    if code >> (follower_count * follower_count):
        raise ValueError("code exceeds the universal performance-core catalogue.")


def _decode_follower_masks(
    code: int,
    follower_count: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return root inputs, follower incoming masks, and outgoing masks."""

    _validate_code(code, follower_count)
    root_inputs = [0] * follower_count
    incoming = [0] * follower_count
    outgoing = [0] * follower_count

    for edge_index, (source, target) in enumerate(
        universal_core_edges(follower_count)
    ):
        if not code & (1 << edge_index):
            continue
        target_index = target - 1
        if source == 0:
            root_inputs[target_index] = 1
            continue
        source_index = source - 1
        incoming[target_index] |= 1 << source_index
        outgoing[source_index] |= 1 << target_index

    return tuple(root_inputs), tuple(incoming), tuple(outgoing)


@lru_cache(maxsize=300_000)
def stable_color_cells(
    code: int,
    follower_count: int,
) -> tuple[tuple[int, ...], ...]:
    """Return an exact isomorphism-invariant stable directed color partition."""

    root_inputs, incoming, outgoing = _decode_follower_masks(code, follower_count)
    initial_signatures = tuple(
        (
            root_inputs[vertex],
            incoming[vertex].bit_count() + root_inputs[vertex],
            outgoing[vertex].bit_count(),
            (incoming[vertex] & outgoing[vertex]).bit_count(),
        )
        for vertex in range(follower_count)
    )
    unique_initial = {
        signature: color
        for color, signature in enumerate(sorted(set(initial_signatures)))
    }
    colors = tuple(unique_initial[signature] for signature in initial_signatures)

    while True:
        color_count = max(colors) + 1
        class_masks = [0] * color_count
        for vertex, color in enumerate(colors):
            class_masks[color] |= 1 << vertex

        refined_signatures = tuple(
            (
                colors[vertex],
                tuple(
                    (incoming[vertex] & class_mask).bit_count()
                    for class_mask in class_masks
                ),
                tuple(
                    (outgoing[vertex] & class_mask).bit_count()
                    for class_mask in class_masks
                ),
            )
            for vertex in range(follower_count)
        )
        unique_refined = {
            signature: color
            for color, signature in enumerate(sorted(set(refined_signatures)))
        }
        new_colors = tuple(
            unique_refined[signature] for signature in refined_signatures
        )
        if new_colors == colors:
            break
        colors = new_colors

    return tuple(
        tuple(
            vertex
            for vertex, vertex_color in enumerate(colors)
            if vertex_color == color
        )
        for color in range(max(colors) + 1)
    )


def _transform_by_new_to_old_order(
    code: int,
    follower_count: int,
    new_to_old: Sequence[int],
) -> int:
    """Relabel followers where ``new_to_old[new]`` gives the old vertex."""

    if tuple(sorted(new_to_old)) != tuple(range(follower_count)):
        raise ValueError("new_to_old must be a follower permutation.")

    old_to_new = [0] * follower_count
    for new_label, old_label in enumerate(new_to_old):
        old_to_new[old_label] = new_label

    position = _edge_position(follower_count)
    transformed = 0
    for edge_index, (source, target) in enumerate(
        universal_core_edges(follower_count)
    ):
        if not code & (1 << edge_index):
            continue
        new_source = 0 if source == 0 else old_to_new[source - 1] + 1
        new_target = old_to_new[target - 1] + 1
        transformed |= 1 << position[(new_source, new_target)]
    return transformed


@lru_cache(maxsize=300_000)
def canonicalize_performance_core_refined(
    code: int,
    follower_count: int,
) -> tuple[int, int]:
    """Return an exact canonical code and tested permutation count.

    The result is a deterministic canonical label, but it need not equal the
    absolute integer minimum used by Phase C.  Equality of returned codes is
    nevertheless equivalent to rooted-core isomorphism.
    """

    _validate_code(code, follower_count)
    cells = stable_color_cells(code, follower_count)
    best: int | None = None
    tested = 0

    for cell_permutations in itertools.product(
        *(itertools.permutations(cell) for cell in cells)
    ):
        order = tuple(
            vertex
            for cell_permutation in cell_permutations
            for vertex in cell_permutation
        )
        candidate = _transform_by_new_to_old_order(
            code,
            follower_count,
            order,
        )
        tested += 1
        if best is None or candidate < best:
            best = candidate

    if best is None:
        raise RuntimeError("Stable-color canonicalization produced no candidate.")
    return best, tested


def _old_to_new_transform(
    code: int,
    follower_count: int,
    old_to_new: Sequence[int],
) -> int:
    new_to_old = [0] * follower_count
    for old_label, new_label in enumerate(old_to_new):
        new_to_old[new_label] = old_label
    return _transform_by_new_to_old_order(
        code,
        follower_count,
        tuple(new_to_old),
    )


@lru_cache(maxsize=300_000)
def automorphism_maps_refined(
    canonical_code: int,
    follower_count: int,
) -> tuple[tuple[int, ...], ...]:
    """Return all exact follower automorphisms using stable-color cells."""

    canonical, _ = canonicalize_performance_core_refined(
        canonical_code,
        follower_count,
    )
    if canonical != canonical_code:
        raise ValueError("automorphism_maps_refined requires a canonical code.")

    cells = stable_color_cells(canonical_code, follower_count)
    automorphisms: list[tuple[int, ...]] = []

    for cell_permutations in itertools.product(
        *(itertools.permutations(cell) for cell in cells)
    ):
        old_to_new = list(range(follower_count))
        for cell, cell_permutation in zip(
            cells,
            cell_permutations,
            strict=True,
        ):
            for old_vertex, new_vertex in zip(
                cell,
                cell_permutation,
                strict=True,
            ):
                old_to_new[old_vertex] = new_vertex
        mapping = tuple(old_to_new)
        if _old_to_new_transform(
            canonical_code,
            follower_count,
            mapping,
        ) == canonical_code:
            automorphisms.append(mapping)

    if not automorphisms:
        raise RuntimeError("Every core must have the identity automorphism.")
    return tuple(automorphisms)


def _transform_edge_index(
    follower_count: int,
    old_to_new: Sequence[int],
    edge_index: int,
) -> int:
    source, target = universal_core_edges(follower_count)[edge_index]
    new_source = 0 if source == 0 else old_to_new[source - 1] + 1
    new_target = old_to_new[target - 1] + 1
    return _edge_position(follower_count)[(new_source, new_target)]


def follower_scc_components(
    code: int,
    follower_count: int,
) -> tuple[int, ...]:
    """Return follower SCCs as disjoint bit masks in deterministic order."""

    _, incoming, outgoing = _decode_follower_masks(code, follower_count)

    def closure(start: int, adjacency: Sequence[int]) -> int:
        reached = 1 << start
        frontier = reached
        while frontier:
            bit = frontier & -frontier
            vertex = bit.bit_length() - 1
            new_bits = adjacency[vertex] & ~reached
            reached |= new_bits
            frontier = (frontier ^ bit) | new_bits
        return reached

    unassigned = (1 << follower_count) - 1
    components: list[int] = []
    while unassigned:
        seed_bit = unassigned & -unassigned
        seed = seed_bit.bit_length() - 1
        component = closure(seed, outgoing) & closure(seed, incoming)
        if not component:
            raise RuntimeError("SCC computation returned an empty component.")
        components.append(component)
        unassigned &= ~component

    return tuple(sorted(components, key=lambda mask: (mask & -mask).bit_length()))


def condensation_predecessor_masks(
    code: int,
    follower_count: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return SCC vertex masks and condensation predecessor-component masks."""

    components = follower_scc_components(code, follower_count)
    component_of_vertex: dict[int, int] = {}
    for component_index, component_mask in enumerate(components):
        remaining = component_mask
        while remaining:
            bit = remaining & -remaining
            vertex = bit.bit_length() - 1
            component_of_vertex[vertex] = component_index
            remaining ^= bit

    predecessors = [0] * len(components)
    for source, target in core_code_to_edges(code, follower_count):
        if source == 0:
            continue
        source_component = component_of_vertex[source - 1]
        target_component = component_of_vertex[target - 1]
        if source_component != target_component:
            predecessors[target_component] |= 1 << source_component

    return components, tuple(predecessors)


def _ideal_masks(
    components: Sequence[int],
    predecessors: Sequence[int],
) -> tuple[int, ...]:
    """Return all down-set masks of the follower condensation DAG."""

    component_count = len(components)
    ideals: list[int] = []
    for mask in range(1 << component_count):
        valid = True
        for component in range(component_count):
            if mask & (1 << component) and predecessors[component] & ~mask:
                valid = False
                break
        if valid:
            ideals.append(mask)
    return tuple(ideals)


def reconstruct_configurations_exact(
    code: int,
    follower_count: int,
) -> ConfigurationReconstruction:
    """Reconstruct all positive OODA configurations from the condensation DAG.

    Each SCC must lie in one OODA layer.  A valid layering is equivalent to
    three nested condensation ideals I0 subset I1 subset I2, where their vertex
    weights are cumulative Observe-follower, Orient, and Decide counts.
    """

    _validate_code(code, follower_count)
    if not ooda_union_admissible_by_scc(code, follower_count):
        return ConfigurationReconstruction((), 0, ())

    components, predecessors = condensation_predecessor_masks(
        code,
        follower_count,
    )
    component_weights = tuple(mask.bit_count() for mask in components)
    ideals = _ideal_masks(components, predecessors)
    ideal_weights = {
        ideal: sum(
            component_weights[index]
            for index in range(len(components))
            if ideal & (1 << index)
        )
        for ideal in ideals
    }

    configurations: set[tuple[int, int, int, int]] = set()
    maximum_observe = 0
    full_component_mask = (1 << len(components)) - 1

    for first in ideals:
        first_weight = ideal_weights[first]
        remaining_component_count = (
            full_component_mask ^ first
        ).bit_count()
        if remaining_component_count < 3:
            continue
        maximum_observe = max(maximum_observe, first_weight)

        for second in ideals:
            if first & ~second:
                continue
            second_weight = ideal_weights[second]
            orient = second_weight - first_weight
            if orient <= 0:
                continue

            for third in ideals:
                if second & ~third:
                    continue
                third_weight = ideal_weights[third]
                decide = third_weight - second_weight
                act = follower_count - third_weight
                if decide <= 0 or act <= 0:
                    continue
                configurations.add(
                    (
                        1 + first_weight,
                        orient,
                        decide,
                        act,
                    )
                )

    if not configurations:
        raise RuntimeError("An SCC-admissible core produced no OODA configuration.")

    possible_root_incoming = tuple(range(maximum_observe + 1))
    return ConfigurationReconstruction(
        admissible_configuration_tuples=tuple(sorted(configurations)),
        maximum_observe_follower_count=maximum_observe,
        possible_root_incoming_edge_counts=possible_root_incoming,
    )


class ExactPerformanceCoreAugmentor:
    """Direct exact canonical augmentation under all follower permutations."""

    def __init__(
        self,
        follower_count: int,
        *,
        cache_limit: int = DEFAULT_CACHE_LIMIT,
    ) -> None:
        _validate_follower_count(follower_count)
        if type(cache_limit) is not int or cache_limit <= 0:
            raise ValueError("cache_limit must be a positive integer.")
        self.follower_count = follower_count
        self.edge_count = follower_count * follower_count
        self.minimum_edge_count = follower_count
        self.cache_limit = cache_limit
        self._canonical_cache: dict[int, int] = {}
        self._parent_cache: dict[int, int | None] = {}
        self._automorphism_cache: dict[int, tuple[tuple[int, ...], ...]] = {}

    def _bounded_store(self, cache: dict, key: object, value: object) -> None:
        if len(cache) >= self.cache_limit:
            cache.clear()
        cache[key] = value

    def canonicalize(self, code: int) -> int:
        cached = self._canonical_cache.get(code)
        if cached is not None:
            return cached
        canonical, _ = canonicalize_performance_core_refined(
            code,
            self.follower_count,
        )
        self._bounded_store(self._canonical_cache, code, canonical)
        self._bounded_store(self._canonical_cache, canonical, canonical)
        return canonical

    def automorphisms(self, canonical_code: int) -> tuple[tuple[int, ...], ...]:
        cached = self._automorphism_cache.get(canonical_code)
        if cached is not None:
            return cached
        if self.canonicalize(canonical_code) != canonical_code:
            raise ValueError("automorphisms requires a canonical code.")
        result = automorphism_maps_refined(
            canonical_code,
            self.follower_count,
        )
        self._bounded_store(
            self._automorphism_cache,
            canonical_code,
            result,
        )
        return result

    def canonical_parent(self, code: int) -> int | None:
        canonical = self.canonicalize(code)
        cached = self._parent_cache.get(canonical)
        if cached is not None or canonical in self._parent_cache:
            return cached
        if not ooda_union_admissible_by_scc(canonical, self.follower_count):
            raise ValueError("canonical_parent requires an admissible core.")
        if canonical.bit_count() == self.minimum_edge_count:
            self._bounded_store(self._parent_cache, canonical, None)
            return None

        for edge_index in range(self.edge_count - 1, -1, -1):
            edge_bit = 1 << edge_index
            if not canonical & edge_bit:
                continue
            candidate = canonical ^ edge_bit
            if not is_root_reachable_core(candidate, self.follower_count):
                continue
            parent = self.canonicalize(candidate)
            if not ooda_union_admissible_by_scc(parent, self.follower_count):
                raise RuntimeError(
                    "Deleting an edge from an admissible core cannot reduce "
                    "the follower SCC count below three."
                )
            self._bounded_store(self._parent_cache, canonical, parent)
            return parent

        raise RuntimeError("No root-reachability-preserving parent edge was found.")

    def absent_edge_orbit_representatives(
        self,
        canonical_parent: int,
    ) -> tuple[int, ...]:
        if self.canonicalize(canonical_parent) != canonical_parent:
            raise ValueError("canonical_parent must be canonical.")
        automorphisms = self.automorphisms(canonical_parent)
        unseen = {
            index
            for index in range(self.edge_count)
            if not canonical_parent & (1 << index)
        }
        representatives: list[int] = []

        while unseen:
            seed = min(unseen)
            orbit = {
                _transform_edge_index(
                    self.follower_count,
                    automorphism,
                    seed,
                )
                for automorphism in automorphisms
            }
            representatives.append(min(orbit))
            unseen.difference_update(orbit)

        return tuple(representatives)

    def iter_base_arborescences(self) -> Iterator[int]:
        """Yield each unlabeled rooted spanning arborescence exactly once."""

        node_count = self.follower_count + 1
        position = _edge_position(self.follower_count)
        bases: set[int] = set()

        for tree in nx.generators.nonisomorphic_trees(node_count):
            for root in tree.nodes:
                distances = nx.single_source_shortest_path_length(tree, root)
                follower_vertices = tuple(vertex for vertex in tree.nodes if vertex != root)
                label = {root: 0}
                label.update(
                    {
                        vertex: index + 1
                        for index, vertex in enumerate(follower_vertices)
                    }
                )
                code = 0
                for left, right in tree.edges:
                    if distances[left] < distances[right]:
                        source, target = left, right
                    else:
                        source, target = right, left
                    code |= 1 << position[(label[source], label[target])]
                canonical = self.canonicalize(code)
                if not ooda_union_admissible_by_scc(
                    canonical,
                    self.follower_count,
                ):
                    raise RuntimeError("A rooted arborescence must be OODA-union admissible.")
                bases.add(canonical)

        yield from sorted(bases)

    def canonical_children(self, canonical_parent: int) -> tuple[int, ...]:
        if self.canonicalize(canonical_parent) != canonical_parent:
            raise ValueError("canonical_parent must be canonical.")
        if not ooda_union_admissible_by_scc(
            canonical_parent,
            self.follower_count,
        ):
            raise ValueError("canonical_parent must be OODA-union admissible.")

        children: set[int] = set()
        for edge_index in self.absent_edge_orbit_representatives(canonical_parent):
            raw_child = canonical_parent | (1 << edge_index)
            canonical_child = self.canonicalize(raw_child)
            if not ooda_union_admissible_by_scc(
                canonical_child,
                self.follower_count,
            ):
                # Adding edges can only merge SCCs, so this branch can never
                # become admissible again and is pruned exactly.
                continue
            if self.canonical_parent(canonical_child) == canonical_parent:
                children.add(canonical_child)
        return tuple(sorted(children))

    def iter_canonical_cores(
        self,
        *,
        maximum_edge_count: int | None = None,
    ) -> Iterator[int]:
        """Stream every admissible canonical performance core once."""

        if maximum_edge_count is None:
            maximum_edge_count = self.edge_count
        if not self.minimum_edge_count <= maximum_edge_count <= self.edge_count:
            raise ValueError("maximum_edge_count is outside the valid range.")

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
    ) -> PerformanceCoreProfile:
        if maximum_edge_count is None:
            maximum_edge_count = self.edge_count
        started = perf_counter()
        counts: Counter[int] = Counter()
        generated = 0
        bases = 0
        for code in self.iter_canonical_cores(
            maximum_edge_count=maximum_edge_count
        ):
            edge_count = code.bit_count()
            counts[edge_count] += 1
            generated += 1
            if edge_count == self.minimum_edge_count:
                bases += 1
        elapsed = perf_counter() - started
        rate = generated / elapsed if elapsed > 0.0 else float("inf")
        return PerformanceCoreProfile(
            follower_count=self.follower_count,
            minimum_edge_count=self.minimum_edge_count,
            maximum_edge_count=maximum_edge_count,
            generated_count=generated,
            count_by_edge_count=tuple(sorted(counts.items())),
            base_core_count=bases,
            elapsed_seconds=elapsed,
            generated_per_second=rate,
        )


def phase_c_absolute_codes(
    codes: Iterator[int],
    follower_count: int,
) -> set[int]:
    """Convert refined Phase-D representatives to Phase-C absolute codes."""

    return {
        canonicalize_performance_core(code, follower_count)
        for code in codes
    }
