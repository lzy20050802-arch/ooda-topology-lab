"""Deterministic graph, matrix, path, and colored-motif property candidates."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import networkx as nx
import numpy as np

from ooda_topology.core import (
    LAYER_ORDER,
    OODAConfiguration,
    build_topology_matrices,
    generate_allowed_edges,
    layer_of_node,
)
from ooda_topology.core.ooda import Edge
from ooda_topology.property_discovery.feature_registry import (
    build_scalar_feature_registry,
)


COLORED_MOTIF_VERSION: Final[str] = "ooda-colored-induced-motif-1.0.0"
MOTIF_SIZES: Final[tuple[int, ...]] = (3, 4)
_LAYER_INDEX: Final[dict[str, int]] = {
    layer: index for index, layer in enumerate(LAYER_ORDER)
}
_TRIAD_NAMES: Final[tuple[str, ...]] = (
    "003",
    "012",
    "102",
    "021D",
    "021U",
    "021C",
    "111D",
    "111U",
    "030T",
    "030C",
    "201",
    "120D",
    "120U",
    "120C",
    "210",
    "300",
)


@dataclass(frozen=True, slots=True)
class ColoredMotifDefinition:
    """Canonical definition of one induced OODA-colored directed motif."""

    motif_id: str
    motif_size: int
    canonical_signature: str
    node_labels_json: str
    edge_count: int
    has_root: bool
    weakly_connected: bool
    motif_version: str = COLORED_MOTIF_VERSION

    def to_payload(self) -> dict[str, object]:
        return {
            "motif_id": self.motif_id,
            "motif_size": self.motif_size,
            "canonical_signature": self.canonical_signature,
            "node_labels_json": self.node_labels_json,
            "edge_count": self.edge_count,
            "has_root": self.has_root,
            "weakly_connected": self.weakly_connected,
            "motif_version": self.motif_version,
        }


def _safe_fraction(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def _gini(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or np.allclose(array, 0.0):
        return 0.0
    sorted_values = np.sort(array)
    index = np.arange(1, sorted_values.size + 1, dtype=np.float64)
    numerator = np.sum((2.0 * index - sorted_values.size - 1.0) * sorted_values)
    denominator = sorted_values.size * np.sum(sorted_values)
    return float(numerator / denominator)


def _summary(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0:
        return {"mean": 0.0, "std": 0.0, "cv": 0.0, "min": 0.0, "max": 0.0, "gini": 0.0}
    mean = float(array.mean())
    return {
        "mean": mean,
        "std": float(array.std(ddof=0)),
        "cv": 0.0 if mean == 0.0 else float(array.std(ddof=0) / mean),
        "min": float(array.min()),
        "max": float(array.max()),
        "gini": _gini(array),
    }


def _node_role(configuration: OODAConfiguration, node: str) -> str:
    if node == configuration.root_node:
        return "ROOT"
    layer = layer_of_node(configuration, node)
    return "OBS_FOLLOWER" if layer == "OBS" else layer


def _edge_category(configuration: OODAConfiguration, edge: Edge) -> str:
    source_layer = layer_of_node(configuration, edge[0]).lower()
    target_layer = layer_of_node(configuration, edge[1]).lower()
    return f"{source_layer}_{target_layer}"


def _directed_graph(configuration: OODAConfiguration, edges: tuple[Edge, ...]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(configuration.canonical_nodes)
    graph.add_edges_from(edges)
    return graph


def _degree_and_root_features(
    configuration: OODAConfiguration,
    graph: nx.DiGraph,
    edge_count: int,
) -> dict[str, object]:
    root = configuration.root_node
    followers = tuple(node for node in configuration.canonical_nodes if node != root)
    indegrees = np.asarray([graph.in_degree(node) for node in followers], dtype=np.float64)
    outdegrees = np.asarray([graph.out_degree(node) for node in followers], dtype=np.float64)
    features: dict[str, object] = {}
    for direction, values in (("in", indegrees), ("out", outdegrees)):
        for statistic, value in _summary(values).items():
            features[f"follower_{direction}_degree_{statistic}"] = value
    features["follower_indegree_at_least_2_fraction"] = float(np.mean(indegrees >= 2))
    features["follower_indegree_at_least_3_fraction"] = float(np.mean(indegrees >= 3))
    features["follower_zero_outdegree_fraction"] = float(np.mean(outdegrees == 0))
    root_out = int(graph.out_degree(root))
    root_in = int(graph.in_degree(root))
    observe_followers = max(configuration.observe - 1, 0)
    features.update(
        {
            "root_out_degree": root_out,
            "root_out_degree_fraction": _safe_fraction(root_out, len(followers)),
            "root_in_degree": root_in,
            "root_in_degree_fraction": _safe_fraction(root_in, observe_followers),
            "root_direct_follower_fraction": _safe_fraction(root_out, len(followers)),
            "root_outgoing_edge_share": _safe_fraction(root_out, edge_count),
        }
    )
    for layer in LAYER_ORDER:
        layer_nodes = [
            node
            for node in configuration.nodes_by_layer[layer]
            if node != root
        ]
        directly_reached = sum(graph.has_edge(root, node) for node in layer_nodes)
        features[f"root_direct_{layer.lower()}_coverage"] = _safe_fraction(
            directly_reached, len(layer_nodes)
        )
    return features


def _path_features(configuration: OODAConfiguration, graph: nx.DiGraph) -> dict[str, object]:
    root = configuration.root_node
    followers = tuple(node for node in configuration.canonical_nodes if node != root)
    distances_map = nx.single_source_shortest_path_length(graph, root)
    distances = np.asarray([distances_map[node] for node in followers], dtype=np.float64)
    simple_path_counts: list[int] = []
    edge_disjoint_counts: list[int] = []
    for node in followers:
        simple_path_counts.append(
            sum(1 for _ in nx.all_simple_paths(graph, root, node, cutoff=len(followers)))
        )
        edge_disjoint_counts.append(int(nx.edge_connectivity(graph, root, node)))
    simple = np.asarray(simple_path_counts, dtype=np.float64)
    disjoint = np.asarray(edge_disjoint_counts, dtype=np.float64)
    follower_count = len(followers)
    features: dict[str, object] = {
        "root_distance_mean": float(distances.mean()),
        "root_distance_std": float(distances.std(ddof=0)),
        "root_distance_max": int(distances.max()),
        "root_distance_mean_normalized": _safe_fraction(float(distances.mean()), follower_count),
        "root_distance_max_normalized": _safe_fraction(float(distances.max()), follower_count),
        "root_distance_1_fraction": float(np.mean(distances == 1)),
        "root_distance_2_fraction": float(np.mean(distances == 2)),
        "root_distance_3plus_fraction": float(np.mean(distances >= 3)),
        "edge_disjoint_root_path_at_least_2_fraction": float(np.mean(disjoint >= 2)),
    }
    for prefix, values in (
        ("simple_root_path", simple),
        ("edge_disjoint_root_path", disjoint),
    ):
        features[f"{prefix}_min"] = float(values.min())
        features[f"{prefix}_mean"] = float(values.mean())
        features[f"{prefix}_max"] = float(values.max())
        features[f"{prefix}_log1p_mean"] = float(np.log1p(values).mean())
    return features


def _dominator_features(configuration: OODAConfiguration, graph: nx.DiGraph) -> dict[str, object]:
    root = configuration.root_node
    followers = tuple(node for node in configuration.canonical_nodes if node != root)
    immediate = nx.immediate_dominators(graph, root)
    tree = nx.DiGraph()
    tree.add_nodes_from(configuration.canonical_nodes)
    tree.add_edges_from((parent, node) for node, parent in immediate.items() if node != root)
    loads: dict[str, int] = {}
    dominated_by_nonroot = 0
    for node in followers:
        ancestors = nx.ancestors(tree, node)
        if any(ancestor != root for ancestor in ancestors):
            dominated_by_nonroot += 1
    for candidate in followers:
        descendant_count = len(nx.descendants(tree, candidate))
        if descendant_count:
            loads[candidate] = descendant_count
    max_load = max(loads.values(), default=0)
    return {
        "nonroot_dominator_count": len(loads),
        "dominated_by_nonroot_fraction": _safe_fraction(dominated_by_nonroot, len(followers)),
        "max_nonroot_dominator_load_fraction": _safe_fraction(max_load, len(followers)),
        "root_immediate_dominator_fraction": _safe_fraction(
            sum(immediate[node] == root for node in followers), len(followers)
        ),
    }


def _matrix_features(
    configuration: OODAConfiguration,
    edges: tuple[Edge, ...],
) -> dict[str, object]:
    matrices = build_topology_matrices(configuration, edges)
    grounded = np.asarray(matrices.grounded_laplacian, dtype=np.float64)
    follower_count = grounded.shape[0]
    eigenvalues = np.linalg.eigvals(grounded)
    singular_values = np.linalg.svd(grounded, compute_uv=False)
    symmetric = 0.5 * (grounded + grounded.T)
    symmetric_eigenvalues = np.linalg.eigvalsh(symmetric)
    frobenius = float(np.linalg.norm(grounded, ord="fro"))
    offdiagonal = grounded - np.diag(np.diag(grounded))
    commutator = grounded.T @ grounded - grounded @ grounded.T
    eigen_energy = float(np.sum(np.abs(eigenvalues) ** 2))
    henrici = math.sqrt(max(frobenius**2 - eigen_energy, 0.0))
    inverse = np.linalg.inv(grounded)
    diagonal_margins = np.diag(grounded) - (
        np.sum(np.abs(grounded), axis=1) - np.abs(np.diag(grounded))
    )
    sign, log_abs_det = np.linalg.slogdet(grounded)
    if sign <= 0:
        raise ValueError(
            "A sealed root-reachable grounded Laplacian must have positive determinant."
        )
    return {
        "grounded_trace_per_follower": float(np.trace(grounded) / follower_count),
        "grounded_log_abs_determinant": float(log_abs_det),
        "grounded_eigen_real_min": float(np.min(eigenvalues.real)),
        "grounded_eigen_real_max": float(np.max(eigenvalues.real)),
        "grounded_eigen_imag_abs_max": float(np.max(np.abs(eigenvalues.imag))),
        "grounded_singular_min": float(singular_values[-1]),
        "grounded_singular_max": float(singular_values[0]),
        "grounded_condition_number_2": float(singular_values[0] / singular_values[-1]),
        "grounded_symmetric_part_eigen_min": float(symmetric_eigenvalues[0]),
        "grounded_symmetric_part_eigen_max": float(symmetric_eigenvalues[-1]),
        "grounded_frobenius_per_sqrt_follower": float(frobenius / math.sqrt(follower_count)),
        "grounded_offdiagonal_frobenius_per_sqrt_follower": float(
            np.linalg.norm(offdiagonal, ord="fro") / math.sqrt(follower_count)
        ),
        "grounded_henrici_departure_normalized": _safe_fraction(henrici, frobenius),
        "grounded_commutator_frobenius_normalized": _safe_fraction(
            float(np.linalg.norm(commutator, ord="fro")), frobenius**2
        ),
        "grounded_inverse_norm_2": float(np.linalg.norm(inverse, ord=2)),
        "grounded_inverse_frobenius_per_sqrt_follower": float(
            np.linalg.norm(inverse, ord="fro") / math.sqrt(follower_count)
        ),
        "grounded_row_diagonal_dominance_min": float(np.min(diagonal_margins)),
        "grounded_row_diagonal_dominance_mean": float(np.mean(diagonal_margins)),
        "grounded_symmetric_part_positive": bool(symmetric_eigenvalues[0] > 1e-12),
    }


def _global_graph_features(
    configuration: OODAConfiguration,
    graph: nx.DiGraph,
    determinant: float,
) -> dict[str, object]:
    followers = tuple(
        node for node in configuration.canonical_nodes if node != configuration.root_node
    )
    follower_graph = graph.subgraph(followers).copy()
    components = list(nx.strongly_connected_components(follower_graph))
    undirected = graph.to_undirected()
    return {
        "follower_scc_count": len(components),
        "largest_follower_scc_fraction": _safe_fraction(
            max((len(component) for component in components), default=0), len(followers)
        ),
        "is_directed_acyclic": nx.is_directed_acyclic_graph(graph),
        "directed_average_clustering": float(
            np.mean(tuple(nx.clustering(graph).values()))
        ),
        "weak_undirected_diameter": int(nx.diameter(undirected)),
        "rooted_arborescence_log1p": float(math.log1p(round(determinant))),
    }


def compute_scalar_topology_features(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> dict[str, object]:
    """Compute the complete fixed-width, target-free feature vector."""

    matrices = build_topology_matrices(configuration, edges)
    normalized_edges = matrices.normalized_edges
    graph = _directed_graph(configuration, normalized_edges)
    edge_count = len(normalized_edges)
    allowed_edges = generate_allowed_edges(configuration)
    allowed_edge_count = len(allowed_edges)
    follower_count = configuration.node_count - 1
    features: dict[str, object] = {
        "follower_count": follower_count,
        "structural_edge_count": edge_count,
        "allowed_edge_count_reconstructed": allowed_edge_count,
        "structural_edge_density": _safe_fraction(edge_count, allowed_edge_count),
        "obs_node_fraction": configuration.observe / configuration.node_count,
        "ori_node_fraction": configuration.orient / configuration.node_count,
        "dec_node_fraction": configuration.decide / configuration.node_count,
        "act_node_fraction": configuration.act / configuration.node_count,
    }

    present_categories = Counter(_edge_category(configuration, edge) for edge in normalized_edges)
    legal_categories = Counter(_edge_category(configuration, edge) for edge in allowed_edges)
    for category in (
        "obs_obs",
        "obs_ori",
        "obs_dec",
        "obs_act",
        "ori_ori",
        "ori_dec",
        "ori_act",
        "dec_dec",
        "dec_act",
        "act_act",
    ):
        count = int(present_categories[category])
        features[f"edge_{category}_count"] = count
        features[f"edge_{category}_share"] = _safe_fraction(count, edge_count)
        features[f"edge_{category}_fill_ratio"] = _safe_fraction(
            count, legal_categories[category]
        )

    same_layer_count = 0
    adjacent_forward_count = 0
    skip_forward_count = 0
    forward_jumps: list[int] = []
    root_incoming = 0
    grounded_edges = 0
    reciprocal_directed_edges = 0
    edge_set = set(normalized_edges)
    for source, target in normalized_edges:
        source_layer = layer_of_node(configuration, source)
        target_layer = layer_of_node(configuration, target)
        jump = _LAYER_INDEX[target_layer] - _LAYER_INDEX[source_layer]
        if jump == 0:
            same_layer_count += 1
        elif jump == 1:
            adjacent_forward_count += 1
            forward_jumps.append(jump)
        elif jump > 1:
            skip_forward_count += 1
            forward_jumps.append(jump)
        if target == configuration.root_node:
            root_incoming += 1
        else:
            grounded_edges += 1
        if (target, source) in edge_set:
            reciprocal_directed_edges += 1
    features.update(
        {
            "same_layer_edge_share": _safe_fraction(same_layer_count, edge_count),
            "adjacent_forward_edge_share": _safe_fraction(adjacent_forward_count, edge_count),
            "skip_forward_edge_share": _safe_fraction(skip_forward_count, edge_count),
            "mean_forward_layer_jump": float(np.mean(forward_jumps)) if forward_jumps else 0.0,
            "max_forward_layer_jump": max(forward_jumps, default=0),
            "grounded_dynamics_edge_share": _safe_fraction(grounded_edges, edge_count),
            "root_incoming_edge_share": _safe_fraction(root_incoming, edge_count),
            "mutual_dyad_count": reciprocal_directed_edges // 2,
            "reciprocated_edge_share": _safe_fraction(reciprocal_directed_edges, edge_count),
        }
    )
    features.update(_degree_and_root_features(configuration, graph, edge_count))
    features.update(_path_features(configuration, graph))
    features.update(_dominator_features(configuration, graph))
    matrix_features = _matrix_features(configuration, normalized_edges)
    features.update(matrix_features)
    determinant = math.exp(float(matrix_features["grounded_log_abs_determinant"]))
    features.update(_global_graph_features(configuration, graph, determinant))

    triads = nx.triadic_census(graph)
    triad_denominator = math.comb(configuration.node_count, 3)
    for triad in _TRIAD_NAMES:
        count = int(triads[triad])
        features[f"triad_{triad}_count"] = count
        features[f"triad_{triad}_density"] = _safe_fraction(count, triad_denominator)

    registered = {definition.feature_name for definition in build_scalar_feature_registry()}
    if set(features) != registered:
        missing = sorted(registered - set(features))
        unexpected = sorted(set(features) - registered)
        raise RuntimeError(
            f"Scalar feature registry mismatch; missing={missing}, unexpected={unexpected}."
        )
    return features


def canonical_colored_motif_signature(
    configuration: OODAConfiguration,
    graph: nx.DiGraph,
    nodes: Iterable[str],
) -> tuple[str, tuple[str, ...], int, bool, bool]:
    """Canonicalize an induced directed motif while preserving OODA node roles."""

    selected = tuple(nodes)
    if len(selected) not in MOTIF_SIZES or len(set(selected)) != len(selected):
        raise ValueError("Colored motifs must contain three or four distinct nodes.")
    candidates: list[tuple[str, tuple[str, ...], int]] = []
    for permutation in itertools.permutations(selected):
        labels = tuple(_node_role(configuration, node) for node in permutation)
        bits = "".join(
            "1" if graph.has_edge(permutation[i], permutation[j]) else "0"
            for i in range(len(permutation))
            for j in range(len(permutation))
            if i != j
        )
        signature = f"k={len(permutation)}|labels={','.join(labels)}|adj={bits}"
        candidates.append((signature, labels, bits.count("1")))
    signature, labels, edge_count = min(candidates, key=lambda item: item[0])
    subgraph = graph.subgraph(selected).copy()
    return (
        signature,
        labels,
        edge_count,
        configuration.root_node in selected,
        nx.is_weakly_connected(subgraph),
    )


def enumerate_colored_motif_counts(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> tuple[list[dict[str, object]], dict[str, ColoredMotifDefinition]]:
    """Enumerate induced three- and four-node colored motifs for one topology."""

    matrices = build_topology_matrices(configuration, edges)
    graph = _directed_graph(configuration, matrices.normalized_edges)
    role_counts = Counter(_node_role(configuration, node) for node in graph.nodes)
    counts: Counter[str] = Counter()
    definitions: dict[str, ColoredMotifDefinition] = {}
    opportunity_by_motif: dict[str, int] = {}

    for motif_size in MOTIF_SIZES:
        for subset in itertools.combinations(configuration.canonical_nodes, motif_size):
            signature, labels, edge_count, has_root, weakly_connected = (
                canonical_colored_motif_signature(configuration, graph, subset)
            )
            digest = hashlib.sha256(
                f"{COLORED_MOTIF_VERSION}\x1f{signature}".encode("utf-8")
            ).hexdigest()
            motif_id = f"M{motif_size}_{digest}"
            counts[motif_id] += 1
            if motif_id not in definitions:
                definitions[motif_id] = ColoredMotifDefinition(
                    motif_id=motif_id,
                    motif_size=motif_size,
                    canonical_signature=signature,
                    node_labels_json=json.dumps(list(labels), separators=(",", ":")),
                    edge_count=edge_count,
                    has_root=has_root,
                    weakly_connected=weakly_connected,
                )
                label_multiplicities = Counter(labels)
                opportunity = 1
                for label, multiplicity in label_multiplicities.items():
                    opportunity *= math.comb(role_counts[label], multiplicity)
                opportunity_by_motif[motif_id] = opportunity

    rows = [
        {
            "motif_id": motif_id,
            "motif_size": definitions[motif_id].motif_size,
            "motif_count": count,
            "motif_opportunity_count": opportunity_by_motif[motif_id],
            "motif_opportunity_density": _safe_fraction(
                count, opportunity_by_motif[motif_id]
            ),
            "motif_version": COLORED_MOTIF_VERSION,
        }
        for motif_id, count in sorted(counts.items())
    ]
    return rows, definitions


__all__ = [
    "COLORED_MOTIF_VERSION",
    "MOTIF_SIZES",
    "ColoredMotifDefinition",
    "canonical_colored_motif_signature",
    "compute_scalar_topology_features",
    "enumerate_colored_motif_counts",
]
