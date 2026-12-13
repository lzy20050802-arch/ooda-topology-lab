"""Stable identities and canonical representatives for OODA topologies."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations, product
from typing import Final

from ooda_topology.core.ooda import (
    Edge,
    LAYER_ORDER,
    OODAConfiguration,
    generate_allowed_edges,
    iter_ooda_configurations,
)


TOPOLOGY_IDENTITY_VERSION: Final[str] = "1.0.0"


@dataclass(frozen=True, slots=True)
class CanonicalTopology:
    """Canonical representative of one layer-preserving isomorphism class."""

    configuration: OODAConfiguration
    canonical_edges: tuple[Edge, ...]
    canonical_bitstring: str
    equivalent_labeled_count: int


@dataclass(frozen=True, slots=True)
class TopologyIdentity:
    """Stable identity record for one canonical OODA topology."""

    topology_id: str
    configuration_id: str
    canonical_edges: tuple[Edge, ...]
    canonical_bitstring: str
    equivalent_labeled_count: int
    canonical_json: str
    topology_identity_version: str = TOPOLOGY_IDENTITY_VERSION


def build_configuration_id(configuration: OODAConfiguration) -> str:
    """Return the stable readable identifier for an OODA configuration."""

    configurations = tuple(
        iter_ooda_configurations(configuration.node_count)
    )

    try:
        configuration_index = configurations.index(configuration) + 1
    except ValueError as error:
        raise ValueError(
            "The configuration is not a valid positive four-layer allocation."
        ) from error

    return (
        f"N{configuration.node_count}"
        f"_C{configuration_index:03d}"
    )


def format_readable_topology_id(
    configuration: OODAConfiguration,
    topology_ordinal: int,
) -> str:
    """Format a readable topology ID after a stable ordinal is assigned."""

    if type(topology_ordinal) is not int or topology_ordinal <= 0:
        raise ValueError(
            "topology_ordinal must be a positive integer."
        )

    configuration_id = build_configuration_id(configuration)

    return f"{configuration_id}_T{topology_ordinal:06d}"


def normalize_edges(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> tuple[Edge, ...]:
    """Validate and sort an edge collection in canonical allowed-edge order.

    This function checks OODA edge legality but deliberately does not check
    root reachability. Reachability belongs to the later search module.
    """

    allowed_edges = generate_allowed_edges(configuration)
    allowed_edge_set = set(allowed_edges)
    edge_position = {
        edge: index
        for index, edge in enumerate(allowed_edges)
    }

    validated_edges: list[Edge] = []
    seen_edges: set[Edge] = set()

    for raw_edge in edges:
        if isinstance(raw_edge, (str, bytes)):
            raise ValueError(
                f"Each edge must contain a source and target, got {raw_edge!r}."
            )

        try:
            source, target = raw_edge
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Each edge must contain exactly two node names, got {raw_edge!r}."
            ) from error

        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError(
                f"Edge endpoints must be strings, got {raw_edge!r}."
            )

        edge = (source, target)

        if edge not in allowed_edge_set:
            raise ValueError(
                f"Edge {edge!r} is not allowed for configuration "
                f"{configuration.configuration_tuple}."
            )

        if edge in seen_edges:
            raise ValueError(
                f"Duplicate edge {edge!r} is not allowed."
            )

        seen_edges.add(edge)
        validated_edges.append(edge)

    return tuple(
        sorted(
            validated_edges,
            key=edge_position.__getitem__,
        )
    )


def iter_layer_preserving_node_maps(
    configuration: OODAConfiguration,
) -> Iterator[dict[str, str]]:
    """Yield all node relabelings that preserve layers and fix OBS1."""

    permutation_groups: list[
        tuple[dict[str, str], ...]
    ] = []

    for layer in LAYER_ORDER:
        layer_nodes = configuration.nodes_by_layer[layer]

        if layer == "OBS":
            fixed_nodes = layer_nodes[:1]
            movable_nodes = layer_nodes[1:]
        else:
            fixed_nodes = ()
            movable_nodes = layer_nodes

        layer_maps: list[dict[str, str]] = []

        for permuted_nodes in permutations(movable_nodes):
            layer_map = {
                source: target
                for source, target in zip(
                    movable_nodes,
                    permuted_nodes,
                    strict=True,
                )
            }

            for fixed_node in fixed_nodes:
                layer_map[fixed_node] = fixed_node

            layer_maps.append(layer_map)

        permutation_groups.append(tuple(layer_maps))

    for selected_maps in product(*permutation_groups):
        complete_map: dict[str, str] = {}

        for selected_map in selected_maps:
            complete_map.update(selected_map)

        yield complete_map


def _build_edge_bitstring(
    allowed_edges: tuple[Edge, ...],
    edge_set: set[Edge],
) -> str:
    """Return a deterministic zero-one string for an edge set."""

    return "".join(
        "1" if edge in edge_set else "0"
        for edge in allowed_edges
    )


def canonicalize_topology(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> CanonicalTopology:
    """Return the unique canonical representative under layer permutations."""

    normalized_edges = normalize_edges(configuration, edges)
    allowed_edges = generate_allowed_edges(configuration)
    edge_position = {
        edge: index
        for index, edge in enumerate(allowed_edges)
    }

    orbit_by_bitstring: dict[str, tuple[Edge, ...]] = {}

    for node_map in iter_layer_preserving_node_maps(configuration):
        transformed_edge_set = {
            (
                node_map[source],
                node_map[target],
            )
            for source, target in normalized_edges
        }

        transformed_edges = tuple(
            sorted(
                transformed_edge_set,
                key=edge_position.__getitem__,
            )
        )

        bitstring = _build_edge_bitstring(
            allowed_edges,
            transformed_edge_set,
        )

        orbit_by_bitstring[bitstring] = transformed_edges

    canonical_bitstring = min(orbit_by_bitstring)
    canonical_edges = orbit_by_bitstring[canonical_bitstring]

    return CanonicalTopology(
        configuration=configuration,
        canonical_edges=canonical_edges,
        canonical_bitstring=canonical_bitstring,
        equivalent_labeled_count=len(orbit_by_bitstring),
    )


def serialize_canonical_topology(
    canonical_topology: CanonicalTopology,
) -> str:
    """Serialize a canonical topology using the fixed compact JSON contract."""

    configuration = canonical_topology.configuration

    payload = {
        "ooda_configuration": {
            "observe": configuration.observe,
            "orient": configuration.orient,
            "decide": configuration.decide,
            "act": configuration.act,
        },
        "canonical_nodes": list(configuration.canonical_nodes),
        "canonical_edges": [
            [source, target]
            for source, target in canonical_topology.canonical_edges
        ],
    }

    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_topology_identity(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> TopologyIdentity:
    """Canonicalize a topology and return its complete SHA-256 identity."""

    canonical_topology = canonicalize_topology(
        configuration,
        edges,
    )

    canonical_json = serialize_canonical_topology(
        canonical_topology
    )

    topology_id = sha256(
        canonical_json.encode("utf-8")
    ).hexdigest()

    return TopologyIdentity(
        topology_id=topology_id,
        configuration_id=build_configuration_id(configuration),
        canonical_edges=canonical_topology.canonical_edges,
        canonical_bitstring=canonical_topology.canonical_bitstring,
        equivalent_labeled_count=(
            canonical_topology.equivalent_labeled_count
        ),
        canonical_json=canonical_json,
    )