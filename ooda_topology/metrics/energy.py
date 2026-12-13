"""Worst-case error-energy metrics for grounded consensus dynamics."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from scipy.linalg import eigvals, solve_continuous_lyapunov

from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    build_topology_matrices,
)
from ooda_topology.storage import (
    TopologyLibraryTables,
    validate_topology_library_tables,
)


ENERGY_POLICY_VERSION: Final[str] = "energy-1.0.0"
LOGICAL_METRIC_POLICY_VERSION: Final[str] = (
    "logical-metrics-0.3.0"
)


@dataclass(frozen=True, slots=True)
class WorstCaseEnergyMetrics:
    """Numerically certified Lyapunov energy result."""

    follower_count: int
    stability_margin: float
    grounded_laplacian_condition_number: float
    lyapunov_min_eigenvalue: float
    worst_case_error_energy: float
    lyapunov_residual_relative: float

    def __post_init__(self) -> None:
        """Reject invalid or uncertified numerical results."""

        if (
            type(self.follower_count) is not int
            or self.follower_count <= 0
        ):
            raise ValueError(
                "follower_count must be a positive integer."
            )

        numeric_fields = {
            "stability_margin": self.stability_margin,
            "grounded_laplacian_condition_number": (
                self.grounded_laplacian_condition_number
            ),
            "lyapunov_min_eigenvalue": (
                self.lyapunov_min_eigenvalue
            ),
            "worst_case_error_energy": (
                self.worst_case_error_energy
            ),
            "lyapunov_residual_relative": (
                self.lyapunov_residual_relative
            ),
        }

        for field_name, value in numeric_fields.items():
            if not np.isfinite(value):
                raise ValueError(
                    f"{field_name} must be finite."
                )

        if self.stability_margin <= 0.0:
            raise ValueError(
                "stability_margin must be positive."
            )

        if self.grounded_laplacian_condition_number <= 0.0:
            raise ValueError(
                "The grounded Laplacian condition number must be positive."
            )

        if self.lyapunov_min_eigenvalue <= 0.0:
            raise ValueError(
                "The Lyapunov solution must be positive definite."
            )

        if (
            self.worst_case_error_energy
            < self.lyapunov_min_eigenvalue
        ):
            raise ValueError(
                "The largest Lyapunov eigenvalue cannot be smaller than "
                "the smallest Lyapunov eigenvalue."
            )

        if self.lyapunov_residual_relative < 0.0:
            raise ValueError(
                "The relative Lyapunov residual cannot be negative."
            )


def evaluate_worst_case_error_energy(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
) -> WorstCaseEnergyMetrics:
    """Compute the exact-model worst-case integrated squared error."""

    matrices = build_topology_matrices(
        configuration,
        edges,
        require_root_reachable=True,
    )

    grounded_laplacian = np.asarray(
        matrices.grounded_laplacian,
        dtype=np.float64,
    )

    follower_count = grounded_laplacian.shape[0]
    eigenvalues = eigvals(grounded_laplacian)

    if not np.isfinite(eigenvalues).all():
        raise ValueError(
            "The grounded Laplacian produced non-finite eigenvalues."
        )

    stability_margin = float(
        np.min(np.real(eigenvalues))
    )

    matrix_norm = float(
        np.linalg.norm(
            grounded_laplacian,
            ord=2,
        )
    )

    machine_epsilon = np.finfo(np.float64).eps

    stability_tolerance = (
        512.0
        * machine_epsilon
        * follower_count
        * max(1.0, matrix_norm)
    )

    if stability_margin <= stability_tolerance:
        raise ValueError(
            "The grounded Laplacian is not numerically certified as "
            "positive stable."
        )

    condition_number = float(
        np.linalg.cond(
            grounded_laplacian,
            p=2,
        )
    )

    if not np.isfinite(condition_number):
        raise ValueError(
            "The grounded Laplacian condition number is not finite."
        )

    identity_matrix = np.eye(
        follower_count,
        dtype=np.float64,
    )

    lyapunov_solution_raw = solve_continuous_lyapunov(
        grounded_laplacian.T,
        identity_matrix,
    )

    if not np.isfinite(lyapunov_solution_raw).all():
        raise ValueError(
            "The Lyapunov solver produced non-finite values."
        )

    lyapunov_solution = 0.5 * (
        lyapunov_solution_raw
        + lyapunov_solution_raw.T
    )

    lyapunov_eigenvalues = np.linalg.eigvalsh(
        lyapunov_solution
    )

    lyapunov_min_eigenvalue = float(
        lyapunov_eigenvalues[0]
    )

    worst_case_error_energy = float(
        lyapunov_eigenvalues[-1]
    )

    lyapunov_norm = float(
        np.linalg.norm(
            lyapunov_solution,
            ord=2,
        )
    )

    positive_definite_tolerance = (
        4096.0
        * machine_epsilon
        * follower_count
        * max(1.0, lyapunov_norm)
    )

    if lyapunov_min_eigenvalue <= positive_definite_tolerance:
        raise ValueError(
            "The Lyapunov solution is not numerically certified as "
            "positive definite."
        )

    left_term = grounded_laplacian.T @ lyapunov_solution
    right_term = lyapunov_solution @ grounded_laplacian

    residual = (
        left_term
        + right_term
        - identity_matrix
    )

    residual_norm = float(
        np.linalg.norm(
            residual,
            ord="fro",
        )
    )

    residual_scale = max(
        float(
            np.linalg.norm(
                identity_matrix,
                ord="fro",
            )
        ),
        float(
            np.linalg.norm(
                left_term,
                ord="fro",
            )
            + np.linalg.norm(
                right_term,
                ord="fro",
            )
        ),
    )

    lyapunov_residual_relative = residual_norm / residual_scale

    residual_tolerance = (
        4096.0
        * machine_epsilon
        * follower_count
        * max(1.0, condition_number)
    )

    if lyapunov_residual_relative > residual_tolerance:
        raise ValueError(
            "The Lyapunov equation residual exceeds the adaptive "
            "numerical tolerance."
        )

    return WorstCaseEnergyMetrics(
        follower_count=follower_count,
        stability_margin=stability_margin,
        grounded_laplacian_condition_number=condition_number,
        lyapunov_min_eigenvalue=lyapunov_min_eigenvalue,
        worst_case_error_energy=worst_case_error_energy,
        lyapunov_residual_relative=lyapunov_residual_relative,
    )


def enrich_topology_library_energy(
    tables: TopologyLibraryTables,
) -> TopologyLibraryTables:
    """Populate stability, Lyapunov, and worst-case energy fields."""

    validate_topology_library_tables(tables)

    topology_master = tables.topology_master.copy(deep=True)
    topology_edges = tables.topology_edges.copy(deep=True)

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
        WorstCaseEnergyMetrics,
    ] = {}

    for _, row in topology_master.iterrows():
        topology_id = str(row["topology_id"])

        configuration = OODAConfiguration(
            observe=int(row["observe_count"]),
            orient=int(row["orient_count"]),
            decide=int(row["decide_count"]),
            act=int(row["act_count"]),
        )

        try:
            edges = edges_by_topology_id[topology_id]
        except KeyError as error:
            raise ValueError(
                f"Missing edge records for topology {topology_id}."
            ) from error

        metrics_by_topology_id[
            topology_id
        ] = evaluate_worst_case_error_energy(
            configuration,
            edges,
        )

    topology_ids = topology_master[
        "topology_id"
    ].astype(str)

    topology_master[
        "grounded_laplacian_stability_margin"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].stability_margin
    ).astype("Float64")

    topology_master[
        "grounded_laplacian_condition_number"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].grounded_laplacian_condition_number
    ).astype("Float64")

    topology_master[
        "lyapunov_min_eigenvalue"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].lyapunov_min_eigenvalue
    ).astype("Float64")

    topology_master[
        "lyapunov_residual_relative"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].lyapunov_residual_relative
    ).astype("Float64")

    topology_master[
        "worst_case_error_energy"
    ] = topology_ids.map(
        lambda topology_id: metrics_by_topology_id[
            topology_id
        ].worst_case_error_energy
    ).astype("Float64")

    topology_master["energy_metric_complete"] = True

    topology_master["metric_policy_version"] = pd.Series(
        [LOGICAL_METRIC_POLICY_VERSION] * len(topology_master),
        index=topology_master.index,
        dtype="string",
    )

    robustness_columns = [
        "single_edge_survive_count",
        "single_edge_survival_total",
        "single_edge_survival_rate",
        "effective_single_edge_survive_count",
        "effective_single_edge_survival_total",
        "effective_single_edge_survival_rate",
    ]

    robustness_complete = topology_master[
        robustness_columns
    ].notna().all(axis=1)

    topology_master["metrics_complete"] = (
        robustness_complete
        & topology_master["energy_metric_complete"]
        & topology_master["settling_metric_complete"]
    )

    enriched_tables = TopologyLibraryTables(
        topology_master=topology_master,
        topology_edges=topology_edges,
    )

    validate_topology_library_tables(enriched_tables)

    return enriched_tables
