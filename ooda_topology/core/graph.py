"""Directed graph validation and consensus matrices for OODA topologies."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from ooda_topology.core.identity import normalize_edges
from ooda_topology.core.ooda import Edge, OODAConfiguration


FloatMatrix: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TopologyValidationResult:
    """Root-reachability result for one normalized OODA topology."""

    normalized_edges: tuple[Edge, ...]
    reachable_nodes: tuple[str, ...]
    unreachable_followers: tuple[str, ...]

    @property
    def is_root_reachable(self) -> bool:
        """Return whether the root reaches every follower."""

        return not self.unreachable_followers


@dataclass(frozen=True, slots=True)
class TopologyMatrices:
    """Consensus matrices associated with one legal OODA topology."""

    node_order: tuple[str, ...]
    follower_nodes: tuple[str, ...]
    root_node: str
    root_index: int
    normalized_edges: tuple[Edge, ...]
    adjacency_matrix: FloatMatrix
    in_degree_matrix: FloatMatrix
    laplacian_matrix: FloatMatrix
    grounded_laplacian: FloatMatrix


def _make_read_only(matrix: FloatMatrix) -> FloatMatrix:
    """Prevent accidental mutation of a formal matrix result."""

    matrix.setflags(write=False)
    return matrix


def _reachable_nodes_from_normalized_edges(
    configuration: OODAConfiguration,
    normalized_edges: tuple[Edge, ...],
) -> tuple[str, ...]:
    """Return root-reachable nodes in canonical node order."""

    outgoing_neighbors: dict[str, list[str]] = {
        node: []
        for node in configuration.canonical_nodes
    }

    for source, target in normalized_edges:
        outgoing_neighbors[source].append(target)

    root_node = configuration.root_node
    visited = {root_node}
    search_queue = [root_node]
    queue_position = 0

    while queue_position < len(search_queue):
        source = search_queue[queue_position]
        queue_position += 1

        for target in outgoing_neighbors[source]:
            if target not in visited:
                visited.add(target)
                search_queue.append(target)

    return tuple(
        node
        for node in configuration.canonical_nodes
        if node in visited
    )


def reachable_nodes_from_root(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> tuple[str, ...]:
    """Return all nodes reachable from OBS1 along source-to-receiver edges."""

    normalized_edges = normalize_edges(configuration, edges)

    return _reachable_nodes_from_normalized_edges(
        configuration,
        normalized_edges,
    )


def validate_topology(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> TopologyValidationResult:
    """Validate edge legality and determine root reachability."""

    normalized_edges = normalize_edges(configuration, edges)

    reachable_nodes = _reachable_nodes_from_normalized_edges(
        configuration,
        normalized_edges,
    )

    reachable_node_set = set(reachable_nodes)

    follower_nodes = tuple(
        node
        for node in configuration.canonical_nodes
        if node != configuration.root_node
    )

    unreachable_followers = tuple(
        node
        for node in follower_nodes
        if node not in reachable_node_set
    )

    return TopologyValidationResult(
        normalized_edges=normalized_edges,
        reachable_nodes=reachable_nodes,
        unreachable_followers=unreachable_followers,
    )


def is_root_reachable(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> bool:
    """Return whether OBS1 reaches every follower."""

    return validate_topology(
        configuration,
        edges,
    ).is_root_reachable


def _build_adjacency_from_normalized_edges(
    configuration: OODAConfiguration,
    normalized_edges: tuple[Edge, ...],
) -> FloatMatrix:
    """Build A with receiver as row and sender as column."""

    node_order = configuration.canonical_nodes
    node_position = {
        node: index
        for index, node in enumerate(node_order)
    }

    adjacency_matrix = np.zeros(
        (configuration.node_count, configuration.node_count),
        dtype=np.float64,
    )

    for source, target in normalized_edges:
        source_index = node_position[source]
        target_index = node_position[target]

        adjacency_matrix[target_index, source_index] = 1.0

    return _make_read_only(adjacency_matrix)


def build_adjacency_matrix(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> FloatMatrix:
    """Build the receiver-row, sender-column adjacency matrix."""

    normalized_edges = normalize_edges(configuration, edges)

    return _build_adjacency_from_normalized_edges(
        configuration,
        normalized_edges,
    )


def build_in_degree_matrix(
    adjacency_matrix: FloatMatrix,
) -> FloatMatrix:
    """Build the diagonal in-degree matrix from an adjacency matrix."""

    adjacency_array = np.asarray(
        adjacency_matrix,
        dtype=np.float64,
    )

    if (
        adjacency_array.ndim != 2
        or adjacency_array.shape[0] != adjacency_array.shape[1]
    ):
        raise ValueError(
            "adjacency_matrix must be a square two-dimensional matrix."
        )

    in_degrees = np.sum(
        adjacency_array,
        axis=1,
        dtype=np.float64,
    )

    in_degree_matrix = np.diag(in_degrees).astype(
        np.float64,
        copy=False,
    )

    return _make_read_only(in_degree_matrix)


def build_laplacian_matrix(
    adjacency_matrix: FloatMatrix,
) -> FloatMatrix:
    """Build L = D_in - A."""

    adjacency_array = np.asarray(
        adjacency_matrix,
        dtype=np.float64,
    )

    in_degree_matrix = build_in_degree_matrix(
        adjacency_array
    )

    laplacian_matrix = (
        np.asarray(in_degree_matrix)
        - adjacency_array
    )

    return _make_read_only(
        np.asarray(
            laplacian_matrix,
            dtype=np.float64,
        )
    )


def build_grounded_laplacian(
    laplacian_matrix: FloatMatrix,
    root_index: int,
) -> FloatMatrix:
    """Delete the root row and column from the full Laplacian."""

    laplacian_array = np.asarray(
        laplacian_matrix,
        dtype=np.float64,
    )

    if (
        laplacian_array.ndim != 2
        or laplacian_array.shape[0] != laplacian_array.shape[1]
    ):
        raise ValueError(
            "laplacian_matrix must be a square two-dimensional matrix."
        )

    matrix_size = laplacian_array.shape[0]

    if (
        type(root_index) is not int
        or root_index < 0
        or root_index >= matrix_size
    ):
        raise ValueError(
            "root_index must identify a valid matrix row and column."
        )

    grounded_laplacian = np.delete(
        np.delete(
            laplacian_array,
            root_index,
            axis=0,
        ),
        root_index,
        axis=1,
    )

    return _make_read_only(
        np.asarray(
            grounded_laplacian,
            dtype=np.float64,
        )
    )


def build_topology_matrices(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
    *,
    require_root_reachable: bool = True,
) -> TopologyMatrices:
    """Build all consensus matrices for an OODA topology.

    By default, root-unreachable topologies are rejected because they are not
    legal members of the formal topology library.
    """

    validation = validate_topology(
        configuration,
        edges,
    )

    if (
        require_root_reachable
        and not validation.is_root_reachable
    ):
        unreachable_text = ", ".join(
            validation.unreachable_followers
        )

        raise ValueError(
            "Topology is not root-reachable from OBS1; "
            f"unreachable followers: {unreachable_text}."
        )

    node_order = configuration.canonical_nodes
    root_node = configuration.root_node
    root_index = node_order.index(root_node)

    follower_nodes = tuple(
        node
        for node in node_order
        if node != root_node
    )

    adjacency_matrix = _build_adjacency_from_normalized_edges(
        configuration,
        validation.normalized_edges,
    )

    in_degree_matrix = build_in_degree_matrix(
        adjacency_matrix
    )

    laplacian_matrix = build_laplacian_matrix(
        adjacency_matrix
    )

    grounded_laplacian = build_grounded_laplacian(
        laplacian_matrix,
        root_index,
    )

    return TopologyMatrices(
        node_order=node_order,
        follower_nodes=follower_nodes,
        root_node=root_node,
        root_index=root_index,
        normalized_edges=validation.normalized_edges,
        adjacency_matrix=adjacency_matrix,
        in_degree_matrix=in_degree_matrix,
        laplacian_matrix=laplacian_matrix,
        grounded_laplacian=grounded_laplacian,
    )