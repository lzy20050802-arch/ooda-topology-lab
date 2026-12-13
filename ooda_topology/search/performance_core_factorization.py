"""Exact cross-configuration performance-core factorization for OODA topologies.

This module factors two sources of metric-equivalent duplication before any
formal eight-node production search:

1. edges directed into the fixed root OBS1 are separated from the follower
   dynamics core; and
2. the remaining rooted core is canonicalized under *all* follower
   permutations, not only layer-preserving permutations.

For a root-incoming-free core, OODA admissibility across the union of all
positive four-layer configurations has an exact graph-theoretic criterion:
provided the root reaches every follower, the core admits at least one legal
OODA layering iff the follower-induced digraph has at least three strongly
connected components.  Necessity follows because each SCC must occupy one OODA
layer and Orient/Decide/Act must all be nonempty.  Sufficiency follows by taking
a topological ordering of the follower condensation DAG and partitioning its
SCCs into three nonempty consecutive blocks assigned to Orient, Decide, Act.

The factorization is exact for the project metrics.  Simultaneous follower
permutation is a rooted graph isomorphism and therefore preserves edge count,
single-edge root-reachability outcomes, and the grounded-Laplacian dynamics up
to permutation similarity.  Root-incoming edges do not affect the grounded
Laplacian or root reachability; for k such edges, their objective contribution
can be restored analytically.

This module is analysis-only.  It does not authorize or start the eight-node
formal search.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Iterable, Iterator, Sequence

from ooda_topology.core import Edge, OODAConfiguration

STEP52_PHASE_C_VERSION: Final[str] = "performance-core-factorization-1.0.0"
ROOT_NODE: Final[str] = "OBS1"


@dataclass(frozen=True, slots=True)
class RootIncomingExpansion:
    """Exact objective restoration after adding root-incoming edges."""

    core_edge_count: int
    core_noncritical_edge_count: int
    root_incoming_edge_count: int
    total_edge_count: int
    total_noncritical_edge_count: int
    single_edge_fault_retention: float


def universal_core_edges(follower_count: int) -> tuple[tuple[int, int], ...]:
    """Return the configuration-independent rooted-core edge catalogue.

    Vertex 0 is the fixed root and vertices 1..q are followers.  The catalogue
    contains root->follower edges and all directed follower->follower edges
    except self-loops.  Edges into the root are deliberately excluded.
    """

    if type(follower_count) is not int or follower_count < 3:
        raise ValueError("follower_count must be an integer >= 3.")

    edges: list[tuple[int, int]] = []
    for target in range(1, follower_count + 1):
        edges.append((0, target))
    for source in range(1, follower_count + 1):
        for target in range(1, follower_count + 1):
            if source != target:
                edges.append((source, target))
    return tuple(edges)


@lru_cache(maxsize=16)
def _core_edge_position(follower_count: int) -> dict[tuple[int, int], int]:
    return {edge: index for index, edge in enumerate(universal_core_edges(follower_count))}


def _validate_core_code(code: int, follower_count: int) -> None:
    if type(code) is not int or code < 0:
        raise ValueError("core code must be a non-negative integer.")
    edge_count = follower_count * follower_count
    if code >> edge_count:
        raise ValueError("core code exceeds the universal rooted-core catalogue.")


def edges_to_performance_core(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> tuple[int, int]:
    """Return ``(root_incoming_count, universal_core_code)`` for one topology."""

    nodes = configuration.canonical_nodes
    if ROOT_NODE not in nodes:
        raise ValueError("configuration does not contain OBS1.")

    followers = tuple(node for node in nodes if node != ROOT_NODE)
    follower_position = {node: index + 1 for index, node in enumerate(followers)}
    position = _core_edge_position(len(followers))

    root_incoming_count = 0
    code = 0
    seen: set[Edge] = set()
    for edge in edges:
        if edge in seen:
            raise ValueError("duplicate topology edge encountered.")
        seen.add(edge)
        source, target = edge
        if source not in nodes or target not in nodes:
            raise ValueError("topology edge contains an unknown node.")
        if source == target:
            raise ValueError("self-loops are not permitted.")

        if target == ROOT_NODE:
            if source == ROOT_NODE:
                raise ValueError("root self-loop is not permitted.")
            root_incoming_count += 1
            continue

        source_index = 0 if source == ROOT_NODE else follower_position[source]
        target_index = follower_position[target]
        universal_edge = (source_index, target_index)
        try:
            edge_index = position[universal_edge]
        except KeyError as exc:
            raise ValueError(f"edge {edge!r} is outside the rooted-core catalogue.") from exc
        code |= 1 << edge_index

    return root_incoming_count, code


def core_code_to_edges(code: int, follower_count: int) -> tuple[tuple[int, int], ...]:
    """Decode one universal rooted-core code."""

    _validate_core_code(code, follower_count)
    catalogue = universal_core_edges(follower_count)
    return tuple(
        edge for index, edge in enumerate(catalogue) if code & (1 << index)
    )


def is_root_reachable_core(code: int, follower_count: int) -> bool:
    """Return whether vertex 0 reaches every follower in the rooted core."""

    _validate_core_code(code, follower_count)
    outgoing = [0] * (follower_count + 1)
    for edge_index, (source, target) in enumerate(universal_core_edges(follower_count)):
        if code & (1 << edge_index):
            outgoing[source] |= 1 << target

    full_mask = (1 << (follower_count + 1)) - 1
    visited = 1
    while True:
        expanded = visited
        frontier = visited
        while frontier:
            bit = frontier & -frontier
            vertex = bit.bit_length() - 1
            expanded |= outgoing[vertex]
            frontier ^= bit
        if expanded == visited:
            return visited == full_mask
        visited = expanded


def follower_scc_count(code: int, follower_count: int) -> int:
    """Return the exact SCC count of the follower-induced digraph."""

    _validate_core_code(code, follower_count)
    outgoing = [0] * follower_count
    incoming = [0] * follower_count
    for edge_index, (source, target) in enumerate(universal_core_edges(follower_count)):
        if not code & (1 << edge_index):
            continue
        if source == 0:
            continue
        source_index = source - 1
        target_index = target - 1
        outgoing[source_index] |= 1 << target_index
        incoming[target_index] |= 1 << source_index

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
    count = 0
    while unassigned:
        seed_bit = unassigned & -unassigned
        seed = seed_bit.bit_length() - 1
        forward = closure(seed, outgoing)
        backward = closure(seed, incoming)
        component = forward & backward
        if not component:
            raise RuntimeError("SCC computation produced an empty component.")
        unassigned &= ~component
        count += 1
    return count


def ooda_union_admissible_by_scc(code: int, follower_count: int) -> bool:
    """Exact union-over-configurations OODA admissibility criterion."""

    return is_root_reachable_core(code, follower_count) and follower_scc_count(
        code, follower_count
    ) >= 3


@lru_cache(maxsize=16)
def _valid_layerings(follower_count: int) -> tuple[tuple[int, ...], ...]:
    """Return all positive R/D/A follower layer assignments for diagnostics."""

    assignments = []
    for layers in itertools.product(range(4), repeat=follower_count):
        if not all(layer in layers for layer in (1, 2, 3)):
            continue
        assignments.append(tuple(int(layer) for layer in layers))
    return tuple(assignments)


@lru_cache(maxsize=32_768)
def _allowed_core_mask_for_layers(layers: tuple[int, ...]) -> int:
    follower_count = len(layers)
    code = 0
    for edge_index, (source, target) in enumerate(universal_core_edges(follower_count)):
        if source == 0 or layers[source - 1] <= layers[target - 1]:
            code |= 1 << edge_index
    return code


def ooda_union_admissible_by_layering(code: int, follower_count: int) -> bool:
    """Brute-force exact OODA-layering existence check used as an oracle."""

    _validate_core_code(code, follower_count)
    if not is_root_reachable_core(code, follower_count):
        return False
    return any(
        code & ~_allowed_core_mask_for_layers(layers) == 0
        for layers in _valid_layerings(follower_count)
    )


def admissible_configuration_tuples(
    code: int,
    follower_count: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return every positive OODA configuration admitting the rooted core."""

    _validate_core_code(code, follower_count)
    if not is_root_reachable_core(code, follower_count):
        return ()

    configurations: set[tuple[int, int, int, int]] = set()
    for layers in _valid_layerings(follower_count):
        if code & ~_allowed_core_mask_for_layers(layers):
            continue
        configurations.add(
            (
                1 + layers.count(0),
                layers.count(1),
                layers.count(2),
                layers.count(3),
            )
        )
    return tuple(sorted(configurations))


@lru_cache(maxsize=16)
def _permutation_edge_maps(follower_count: int) -> tuple[tuple[int, ...], ...]:
    """Return universal-core edge maps for every follower permutation."""

    catalogue = universal_core_edges(follower_count)
    position = _core_edge_position(follower_count)
    maps: list[tuple[int, ...]] = []
    for permutation in itertools.permutations(range(1, follower_count + 1)):
        image = {0: 0}
        for new_label, old_label in enumerate(permutation, start=1):
            # ``permutation[new_label-1]`` is the old vertex occupying new label.
            image[old_label] = new_label
        maps.append(
            tuple(position[(image[source], image[target])] for source, target in catalogue)
        )
    return tuple(maps)


def transform_core_code(
    code: int,
    follower_count: int,
    permutation_index: int,
) -> int:
    """Apply one simultaneous follower relabeling to a universal core code."""

    _validate_core_code(code, follower_count)
    maps = _permutation_edge_maps(follower_count)
    if not 0 <= permutation_index < len(maps):
        raise ValueError("permutation_index lies outside the follower group.")
    edge_map = maps[permutation_index]
    transformed = 0
    remaining = code
    while remaining:
        bit = remaining & -remaining
        edge_index = bit.bit_length() - 1
        transformed |= 1 << edge_map[edge_index]
        remaining ^= bit
    return transformed


@lru_cache(maxsize=200_000)
def canonicalize_performance_core(code: int, follower_count: int) -> int:
    """Return the absolute minimum rooted-core code under all follower labels."""

    _validate_core_code(code, follower_count)
    best: int | None = None
    for permutation_index in range(len(_permutation_edge_maps(follower_count))):
        candidate = transform_core_code(code, follower_count, permutation_index)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise RuntimeError("Follower permutation group unexpectedly empty.")
    return best


def core_noncritical_edge_count(code: int, follower_count: int) -> int:
    """Count core edges whose deletion preserves root reachability."""

    _validate_core_code(code, follower_count)
    if not is_root_reachable_core(code, follower_count):
        raise ValueError("single-edge retention requires a root-reachable core.")
    noncritical = 0
    remaining = code
    while remaining:
        bit = remaining & -remaining
        if is_root_reachable_core(code ^ bit, follower_count):
            noncritical += 1
        remaining ^= bit
    return noncritical


def expand_root_incoming_objectives(
    *,
    core_edge_count: int,
    core_noncritical_edge_count: int,
    root_incoming_edge_count: int,
) -> RootIncomingExpansion:
    """Restore exact cost and structural R1 after adding root-incoming edges.

    A root-incoming edge can never help root reachability from OBS1, and deleting
    it cannot destroy root reachability.  Consequently each added root-incoming
    edge increases both the total edge count and the noncritical-edge count by
    exactly one while leaving the grounded dynamics unchanged.
    """

    for name, value in (
        ("core_edge_count", core_edge_count),
        ("core_noncritical_edge_count", core_noncritical_edge_count),
        ("root_incoming_edge_count", root_incoming_edge_count),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
    if core_noncritical_edge_count > core_edge_count:
        raise ValueError("core_noncritical_edge_count cannot exceed core_edge_count.")

    total_edge_count = core_edge_count + root_incoming_edge_count
    total_noncritical = core_noncritical_edge_count + root_incoming_edge_count
    if total_edge_count == 0:
        retention = 1.0
    else:
        retention = total_noncritical / total_edge_count
    return RootIncomingExpansion(
        core_edge_count=core_edge_count,
        core_noncritical_edge_count=core_noncritical_edge_count,
        root_incoming_edge_count=root_incoming_edge_count,
        total_edge_count=total_edge_count,
        total_noncritical_edge_count=total_noncritical,
        single_edge_fault_retention=retention,
    )


def iter_universal_admissible_canonical_cores(
    follower_count: int,
) -> Iterator[int]:
    """Exhaustively stream universal canonical cores for small validation sizes.

    This routine is intentionally limited to q<=4 and is used only as an
    independent exhaustive oracle in Phase C tests/validation.  It is not the
    eight-node production generator.
    """

    if follower_count > 4:
        raise ValueError("exhaustive universal-core oracle is limited to q<=4.")
    for code in range(1 << (follower_count * follower_count)):
        if not ooda_union_admissible_by_scc(code, follower_count):
            continue
        if canonicalize_performance_core(code, follower_count) == code:
            yield code
