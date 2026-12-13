"""Feature definitions for leakage-safe cross-scale topology-property discovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final, Iterable


PROPERTY_CANDIDATE_FEATURE_VERSION: Final[str] = (
    "property-candidate-features-1.0.0"
)

IDENTIFIER_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "readable_id",
    "node_count",
    "configuration_id",
)

FORBIDDEN_DISCOVERY_OUTPUT_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "case_category",
        "dataset_role",
        "is_discovery_case",
        "is_ordinary_control_eligible",
        "global_pareto_layer",
        "is_config_pareto",
        "is_node_size_global_pareto",
        "is_configuration_fastest",
        "is_node_size_main",
        "single_edge_survive_count",
        "single_edge_survival_total",
        "single_edge_survival_rate",
        "effective_single_edge_survive_count",
        "effective_single_edge_survival_total",
        "effective_single_edge_survival_rate",
        "settling_time_math_eps_0_01",
        "settling_time_math_eps_0_02",
        "settling_time_math_eps_0_05",
        "settling_time_basis_eps_0_02",
        "worst_case_error_energy",
    }
)


@dataclass(frozen=True, slots=True)
class FeatureDefinition:
    """Stable metadata for one automatically generated property candidate."""

    feature_name: str
    family: str
    value_type: str
    description: str
    normalization: str
    transfer_role: str
    analysis_access: str
    objective_equivalence_risk: bool = False

    def to_payload(self) -> dict[str, object]:
        return asdict(self)


def _definition(
    feature_name: str,
    family: str,
    description: str,
    *,
    normalization: str = "none",
    transfer_role: str = "raw_and_interpretable",
    analysis_access: str = "general_property_discovery",
    value_type: str = "float64",
    objective_equivalence_risk: bool = False,
) -> FeatureDefinition:
    return FeatureDefinition(
        feature_name=feature_name,
        family=family,
        value_type=value_type,
        description=description,
        normalization=normalization,
        transfer_role=transfer_role,
        analysis_access=analysis_access,
        objective_equivalence_risk=objective_equivalence_risk,
    )


def build_scalar_feature_registry() -> tuple[FeatureDefinition, ...]:
    """Return the frozen fixed-width property language for Step 42."""

    definitions: list[FeatureDefinition] = []

    definitions.extend(
        [
            _definition(
                "follower_count",
                "scale_and_composition",
                "Number of non-root follower nodes.",
                value_type="int64",
                analysis_access="matching_descriptor_only",
            ),
            _definition(
                "structural_edge_count",
                "scale_and_composition",
                "Communication-edge count reconstructed from the sealed edge table.",
                value_type="int64",
                analysis_access="matching_descriptor_only",
                objective_equivalence_risk=True,
            ),
            _definition(
                "allowed_edge_count_reconstructed",
                "scale_and_composition",
                "Number of OODA-legal edges for the configuration.",
                value_type="int64",
                analysis_access="matching_descriptor_only",
            ),
            _definition(
                "structural_edge_density",
                "scale_and_composition",
                "Edge count divided by the OODA-legal edge count.",
                normalization="allowed-edge count",
                transfer_role="scale_normalized",
                analysis_access="matching_descriptor_only",
                objective_equivalence_risk=True,
            ),
        ]
    )
    for layer in ("obs", "ori", "dec", "act"):
        definitions.append(
            _definition(
                f"{layer}_node_fraction",
                "scale_and_composition",
                f"Fraction of all nodes assigned to the {layer.upper()} layer.",
                normalization="node count",
                transfer_role="scale_normalized",
            )
        )

    layer_pairs = (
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
    )
    for pair in layer_pairs:
        definitions.extend(
            [
                _definition(
                    f"edge_{pair}_count",
                    "ooda_edge_flow",
                    f"Number of directed {pair.upper().replace('_', '->')} edges.",
                    value_type="int64",
                ),
                _definition(
                    f"edge_{pair}_share",
                    "ooda_edge_flow",
                    (
                        "Share of all present edges in the "
                        f"{pair.upper().replace('_', '->')} category."
                    ),
                    normalization="present-edge count",
                    transfer_role="scale_normalized",
                ),
                _definition(
                    f"edge_{pair}_fill_ratio",
                    "ooda_edge_flow",
                    (
                        f"Present {pair.upper().replace('_', '->')} edges divided by "
                        "all legal edges in that category."
                    ),
                    normalization="category-specific legal-edge count",
                    transfer_role="scale_normalized",
                ),
            ]
        )

    definitions.extend(
        [
            _definition(
                "same_layer_edge_share",
                "ooda_edge_flow",
                "Share of present edges whose endpoints are in the same OODA layer.",
                normalization="present-edge count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "adjacent_forward_edge_share",
                "ooda_edge_flow",
                "Share of present edges that advance exactly one OODA layer.",
                normalization="present-edge count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "skip_forward_edge_share",
                "ooda_edge_flow",
                "Share of present edges that skip at least one intermediate OODA layer.",
                normalization="present-edge count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "mean_forward_layer_jump",
                "ooda_edge_flow",
                "Mean positive OODA-layer jump over cross-layer edges.",
                normalization="cross-layer edge count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "max_forward_layer_jump",
                "ooda_edge_flow",
                "Maximum positive OODA-layer jump among present edges.",
                value_type="int64",
            ),
            _definition(
                "grounded_dynamics_edge_share",
                "ooda_edge_flow",
                "Share of present edges that participate in follower grounded dynamics.",
                normalization="present-edge count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_incoming_edge_share",
                "root_structure",
                "Share of present edges directed into the fixed root OBS1.",
                normalization="present-edge count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "mutual_dyad_count",
                "local_reciprocity",
                "Number of unordered node pairs carrying both directed edges.",
                value_type="int64",
            ),
            _definition(
                "reciprocated_edge_share",
                "local_reciprocity",
                "Share of directed edges that belong to a mutual dyad.",
                normalization="present-edge count",
                transfer_role="scale_normalized",
            ),
        ]
    )

    definitions.extend(
        [
            _definition(
                "root_out_degree",
                "root_structure",
                "Out-degree of the fixed root OBS1.",
                value_type="int64",
            ),
            _definition(
                "root_out_degree_fraction",
                "root_structure",
                "Root out-degree divided by follower count.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_in_degree",
                "root_structure",
                "In-degree of the fixed root OBS1 from Observe followers.",
                value_type="int64",
            ),
            _definition(
                "root_in_degree_fraction",
                "root_structure",
                "Root in-degree divided by the number of non-root Observe nodes.",
                normalization="non-root Observe count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_direct_follower_fraction",
                "root_structure",
                "Fraction of followers directly receiving information from OBS1.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_outgoing_edge_share",
                "root_structure",
                "Share of all present edges whose sender is OBS1.",
                normalization="present-edge count",
                transfer_role="scale_normalized",
            ),
        ]
    )
    for layer in ("obs", "ori", "dec", "act"):
        definitions.append(
            _definition(
                f"root_direct_{layer}_coverage",
                "root_structure",
                f"Fraction of non-root {layer.upper()} nodes directly reached by OBS1.",
                normalization=f"non-root {layer.upper()} count",
                transfer_role="scale_normalized",
            )
        )

    for direction in ("in", "out"):
        for statistic in ("mean", "std", "cv", "min", "max", "gini"):
            definitions.append(
                _definition(
                    f"follower_{direction}_degree_{statistic}",
                    "degree_distribution",
                    f"{statistic.upper()} of follower {direction}-degrees.",
                    normalization=(
                        "coefficient of variation"
                        if statistic == "cv"
                        else "none"
                    ),
                    transfer_role=(
                        "scale_normalized"
                        if statistic in {"cv", "gini"}
                        else "raw_and_interpretable"
                    ),
                )
            )
    definitions.extend(
        [
            _definition(
                "follower_indegree_at_least_2_fraction",
                "degree_distribution",
                "Fraction of followers with at least two incoming edges.",
                normalization="follower count",
                transfer_role="scale_normalized",
                objective_equivalence_risk=True,
            ),
            _definition(
                "follower_indegree_at_least_3_fraction",
                "degree_distribution",
                "Fraction of followers with at least three incoming edges.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "follower_zero_outdegree_fraction",
                "degree_distribution",
                "Fraction of followers with zero outgoing edges.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
        ]
    )

    definitions.extend(
        [
            _definition(
                "root_distance_mean",
                "root_path_geometry",
                "Mean directed shortest-path distance from OBS1 to followers.",
            ),
            _definition(
                "root_distance_std",
                "root_path_geometry",
                "Standard deviation of directed root-to-follower distances.",
            ),
            _definition(
                "root_distance_max",
                "root_path_geometry",
                "Maximum directed shortest-path distance from OBS1.",
                value_type="int64",
            ),
            _definition(
                "root_distance_mean_normalized",
                "root_path_geometry",
                "Mean root distance divided by follower count.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_distance_max_normalized",
                "root_path_geometry",
                "Maximum root distance divided by follower count.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_distance_1_fraction",
                "root_path_geometry",
                "Fraction of followers one hop from the root.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_distance_2_fraction",
                "root_path_geometry",
                "Fraction of followers two hops from the root.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_distance_3plus_fraction",
                "root_path_geometry",
                "Fraction of followers at least three hops from the root.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
        ]
    )
    for prefix, description in (
        ("simple_root_path", "simple directed root-path count"),
        ("edge_disjoint_root_path", "edge-disjoint directed root-path count"),
    ):
        for statistic in ("min", "mean", "max"):
            definitions.append(
                _definition(
                    f"{prefix}_{statistic}",
                    "root_path_redundancy",
                    f"{statistic.upper()} {description} over followers.",
                    objective_equivalence_risk=prefix.startswith("edge_disjoint"),
                )
            )
        definitions.append(
            _definition(
                f"{prefix}_log1p_mean",
                "root_path_redundancy",
                f"Mean log(1 + {description}) over followers.",
                normalization="log1p",
                transfer_role="scale_stabilized",
                objective_equivalence_risk=prefix.startswith("edge_disjoint"),
            )
        )
    definitions.append(
        _definition(
            "edge_disjoint_root_path_at_least_2_fraction",
            "root_path_redundancy",
            "Fraction of followers with at least two edge-disjoint root paths.",
            normalization="follower count",
            transfer_role="scale_normalized",
            objective_equivalence_risk=True,
        )
    )

    definitions.extend(
        [
            _definition(
                "nonroot_dominator_count",
                "dominator_structure",
                "Number of followers that dominate at least one other follower.",
                value_type="int64",
            ),
            _definition(
                "dominated_by_nonroot_fraction",
                "dominator_structure",
                "Fraction of followers having a strict non-root dominator.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "max_nonroot_dominator_load_fraction",
                "dominator_structure",
                "Largest fraction of followers dominated by one non-root follower.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "root_immediate_dominator_fraction",
                "dominator_structure",
                "Fraction of followers whose immediate dominator is OBS1.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
        ]
    )

    definitions.extend(
        [
            _definition(
                "follower_scc_count",
                "global_graph_structure",
                "Strongly connected component count in the follower-induced subgraph.",
                value_type="int64",
            ),
            _definition(
                "largest_follower_scc_fraction",
                "global_graph_structure",
                "Largest follower SCC size divided by follower count.",
                normalization="follower count",
                transfer_role="scale_normalized",
            ),
            _definition(
                "is_directed_acyclic",
                "global_graph_structure",
                "Whether the complete directed topology is acyclic.",
                value_type="bool",
            ),
            _definition(
                "directed_average_clustering",
                "global_graph_structure",
                "Average directed clustering coefficient.",
                transfer_role="scale_normalized",
            ),
            _definition(
                "weak_undirected_diameter",
                "global_graph_structure",
                "Diameter of the underlying undirected graph.",
                value_type="int64",
            ),
            _definition(
                "rooted_arborescence_log1p",
                "global_graph_structure",
                "Log(1 + rooted directed spanning-arborescence count).",
                normalization="log1p",
                transfer_role="scale_stabilized",
            ),
        ]
    )

    matrix_features = (
        ("grounded_trace_per_follower", "Grounded-Laplacian trace per follower."),
        ("grounded_log_abs_determinant", "Log absolute grounded-Laplacian determinant."),
        ("grounded_eigen_real_min", "Minimum real part of grounded-Laplacian eigenvalues."),
        ("grounded_eigen_real_max", "Maximum real part of grounded-Laplacian eigenvalues."),
        ("grounded_eigen_imag_abs_max", "Maximum absolute imaginary eigenvalue part."),
        ("grounded_singular_min", "Minimum singular value of the grounded Laplacian."),
        ("grounded_singular_max", "Maximum singular value of the grounded Laplacian."),
        ("grounded_condition_number_2", "Two-norm condition number of the grounded Laplacian."),
        ("grounded_symmetric_part_eigen_min", "Minimum eigenvalue of the symmetric part."),
        ("grounded_symmetric_part_eigen_max", "Maximum eigenvalue of the symmetric part."),
        ("grounded_frobenius_per_sqrt_follower", "Frobenius norm divided by sqrt(follower count)."),
        (
            "grounded_offdiagonal_frobenius_per_sqrt_follower",
            "Off-diagonal Frobenius norm divided by sqrt(follower count).",
        ),
        (
            "grounded_henrici_departure_normalized",
            "Henrici departure from normality divided by Frobenius norm.",
        ),
        (
            "grounded_commutator_frobenius_normalized",
            "Normalized Frobenius norm of Lg^T Lg - Lg Lg^T.",
        ),
        ("grounded_inverse_norm_2", "Two-norm of the grounded-Laplacian inverse."),
        (
            "grounded_inverse_frobenius_per_sqrt_follower",
            "Inverse Frobenius norm divided by sqrt(follower count).",
        ),
        ("grounded_row_diagonal_dominance_min", "Minimum row diagonal-dominance margin."),
        ("grounded_row_diagonal_dominance_mean", "Mean row diagonal-dominance margin."),
        (
            "grounded_symmetric_part_positive",
            "Whether the symmetric part is numerically positive definite.",
        ),
    )
    for name, description in matrix_features:
        definitions.append(
            _definition(
                name,
                "grounded_laplacian",
                description,
                normalization=(
                    "dimension-normalized"
                    if "per_" in name or "normalized" in name
                    else "none"
                ),
                transfer_role=(
                    "scale_normalized"
                    if "per_" in name or "normalized" in name
                    else "mechanistic_matrix_invariant"
                ),
                value_type="bool" if name.endswith("_positive") else "float64",
            )
        )

    triad_names = (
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
    for triad in triad_names:
        definitions.extend(
            [
                _definition(
                    f"triad_{triad}_count",
                    "uncolored_directed_triads",
                    f"Induced directed triad-census count for class {triad}.",
                    value_type="int64",
                ),
                _definition(
                    f"triad_{triad}_density",
                    "uncolored_directed_triads",
                    f"Triad {triad} count divided by all three-node subsets.",
                    normalization="three-node subset count",
                    transfer_role="scale_normalized",
                ),
            ]
        )

    names = [definition.feature_name for definition in definitions]
    if len(names) != len(set(names)):
        raise RuntimeError("Duplicate feature names exist in the frozen registry.")
    return tuple(definitions)


def feature_registry_payload(
    definitions: Iterable[FeatureDefinition] | None = None,
) -> list[dict[str, object]]:
    resolved = tuple(definitions or build_scalar_feature_registry())
    return [definition.to_payload() for definition in resolved]


__all__ = [
    "FORBIDDEN_DISCOVERY_OUTPUT_COLUMNS",
    "IDENTIFIER_COLUMNS",
    "PROPERTY_CANDIDATE_FEATURE_VERSION",
    "FeatureDefinition",
    "build_scalar_feature_registry",
    "feature_registry_payload",
]
