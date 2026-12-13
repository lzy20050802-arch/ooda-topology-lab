"""Numerical calibration for continuous topology-performance metrics."""

import json
import os
import platform
import sys
import tempfile
from dataclasses import asdict, dataclass
from math import ceil, log10
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import solve_continuous_lyapunov

from ooda_topology.core import (
    OODAConfiguration,
    build_topology_matrices,
)
from ooda_topology.metrics import (
    evaluate_basis_settling_time,
    evaluate_math_settling_time,
    evaluate_worst_case_error_energy,
    strict_worst_case_settling_time,
)
from ooda_topology.storage import (
    TopologyLibraryTables,
    validate_topology_library_tables,
)


NUMERICAL_CALIBRATION_VERSION: Final[str] = (
    "numerical-calibration-1.0.1"
)
DEFAULT_HIGH_PRECISION_TIME_TOLERANCE: Final[float] = 1e-9
PERTURBATION_EPSILON_MULTIPLIER: Final[float] = 64.0


@dataclass(frozen=True, slots=True)
class TopologyCalibrationRecord:
    """Calibration evidence for one topology."""

    topology_id: str
    readable_id: str
    edge_count: int
    grounded_laplacian_condition_number: float
    stored_settling_time_eps_0_02: float
    stored_settling_uncertainty_eps_0_02: float
    refined_settling_time_eps_0_02: float
    refined_settling_uncertainty_eps_0_02: float
    repeat_settling_time_eps_0_02: float
    reversed_edge_settling_time_eps_0_02: float
    basis_settling_time_eps_0_02: float
    refined_settling_time_eps_0_01: float
    refined_settling_time_eps_0_05: float
    stored_refined_settling_abs_error: float
    repeat_settling_abs_error: float
    edge_order_settling_abs_error: float
    perturbation_settling_abs_error: float
    repeat_settling_relative_error: float
    edge_order_settling_relative_error: float
    perturbation_settling_relative_error: float
    stored_worst_case_error_energy: float
    recomputed_worst_case_error_energy: float
    repeat_worst_case_error_energy: float
    reversed_edge_worst_case_error_energy: float
    stored_recomputed_energy_abs_error: float
    repeat_energy_abs_error: float
    edge_order_energy_abs_error: float
    perturbation_energy_abs_error: float
    repeat_energy_relative_error: float
    edge_order_energy_relative_error: float
    perturbation_energy_relative_error: float
    perturbation_absolute_scale: float
    threshold_order_valid: bool
    basis_bound_valid: bool

    def __post_init__(self) -> None:
        """Reject inconsistent calibration records."""

        if len(self.topology_id) != 64:
            raise ValueError(
                "topology_id must be a complete SHA-256 digest."
            )

        if not self.readable_id:
            raise ValueError(
                "readable_id must be non-empty."
            )

        if type(self.edge_count) is not int or self.edge_count <= 0:
            raise ValueError(
                "edge_count must be a positive integer."
            )

        numeric_values = tuple(
            value
            for field_name, value in asdict(self).items()
            if field_name not in {
                "topology_id",
                "readable_id",
                "edge_count",
                "threshold_order_valid",
                "basis_bound_valid",
            }
        )

        if any(
            not np.isfinite(float(value))
            for value in numeric_values
        ):
            raise ValueError(
                "All numerical calibration fields must be finite."
            )

        non_negative_field_names = (
            "stored_settling_uncertainty_eps_0_02",
            "refined_settling_uncertainty_eps_0_02",
            "stored_refined_settling_abs_error",
            "repeat_settling_abs_error",
            "edge_order_settling_abs_error",
            "perturbation_settling_abs_error",
            "repeat_settling_relative_error",
            "edge_order_settling_relative_error",
            "perturbation_settling_relative_error",
            "stored_recomputed_energy_abs_error",
            "repeat_energy_abs_error",
            "edge_order_energy_abs_error",
            "perturbation_energy_abs_error",
            "repeat_energy_relative_error",
            "edge_order_energy_relative_error",
            "perturbation_energy_relative_error",
            "perturbation_absolute_scale",
        )

        record_dict = asdict(self)

        if any(
            float(record_dict[field_name]) < 0.0
            for field_name in non_negative_field_names
        ):
            raise ValueError(
                "Calibration errors and uncertainty widths cannot be negative."
            )

        if not self.threshold_order_valid:
            raise ValueError(
                "The sensitivity thresholds violate the required ordering."
            )

        if not self.basis_bound_valid:
            raise ValueError(
                "The basis metric exceeds the mathematical worst-case metric."
            )


@dataclass(frozen=True, slots=True)
class NumericalToleranceCandidates:
    """Evidence-based candidate tolerances before formal freezing."""

    settling_time_atol: float
    settling_time_rtol: float
    worst_case_error_energy_atol: float
    worst_case_error_energy_rtol: float

    def __post_init__(self) -> None:
        """Reject invalid candidate tolerances."""

        for field_name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{field_name} must be finite and positive."
                )


@dataclass(frozen=True, slots=True)
class NumericalCalibrationSummary:
    """Aggregate calibration evidence for one complete library."""

    calibration_version: str
    topology_count: int
    high_precision_time_tolerance: float
    perturbation_relative_scale: float
    maximum_stored_settling_uncertainty: float
    maximum_refined_settling_uncertainty: float
    maximum_stored_refined_settling_abs_error: float
    maximum_repeat_settling_abs_error: float
    maximum_edge_order_settling_abs_error: float
    maximum_perturbation_settling_abs_error: float
    maximum_repeat_settling_relative_error: float
    maximum_edge_order_settling_relative_error: float
    maximum_perturbation_settling_relative_error: float
    maximum_stored_recomputed_energy_abs_error: float
    maximum_repeat_energy_abs_error: float
    maximum_edge_order_energy_abs_error: float
    maximum_perturbation_energy_abs_error: float
    maximum_repeat_energy_relative_error: float
    maximum_edge_order_energy_relative_error: float
    maximum_perturbation_energy_relative_error: float
    all_threshold_orders_valid: bool
    all_basis_bounds_valid: bool
    candidates: NumericalToleranceCandidates
    policy_status: str
    python_version: str
    numpy_version: str
    scipy_version: str
    pandas_version: str
    platform_description: str

    def __post_init__(self) -> None:
        """Reject incomplete or logically inconsistent summaries."""

        if (
            type(self.topology_count) is not int
            or self.topology_count <= 0
        ):
            raise ValueError(
                "topology_count must be a positive integer."
            )

        if self.policy_status != "candidate_not_frozen":
            raise ValueError(
                "This calibration stage must not claim a frozen policy."
            )

        if not self.all_threshold_orders_valid:
            raise ValueError(
                "At least one threshold ordering failed."
            )

        if not self.all_basis_bounds_valid:
            raise ValueError(
                "At least one basis bound failed."
            )

    def to_dict(self) -> dict[str, object]:
        """Convert the summary to JSON-compatible data."""

        result = asdict(self)
        return result


@dataclass(frozen=True, slots=True)
class NumericalCalibrationResult:
    """Per-topology evidence and aggregate tolerance candidates."""

    records: tuple[TopologyCalibrationRecord, ...]
    summary: NumericalCalibrationSummary

    def __post_init__(self) -> None:
        """Check record and summary conservation."""

        if len(self.records) != self.summary.topology_count:
            raise ValueError(
                "The summary topology count does not match the records."
            )

        topology_ids = tuple(
            record.topology_id
            for record in self.records
        )

        if len(topology_ids) != len(set(topology_ids)):
            raise ValueError(
                "Calibration records contain duplicate topology IDs."
            )

    def records_dataframe(self) -> pd.DataFrame:
        """Return a stable calibration-record table."""

        return pd.DataFrame(
            [
                asdict(record)
                for record in self.records
            ]
        )


@dataclass(frozen=True, slots=True)
class NumericalCalibrationExport:
    """Files produced by one calibration run."""

    records_csv: Path
    summary_json: Path
    topology_count: int


def _relative_error(
    absolute_error: float,
    reference_value: float,
) -> float:
    """Return a safe relative error."""

    return float(
        absolute_error
        / max(
            abs(reference_value),
            np.finfo(np.float64).tiny,
        )
    )


def _power_of_ten_ceiling(
    value: float,
    *,
    minimum: float,
) -> float:
    """Round a positive magnitude upward to a decimal power of ten."""

    if (
        not np.isfinite(value)
        or value < 0.0
        or not np.isfinite(minimum)
        or minimum <= 0.0
    ):
        raise ValueError(
            "value must be non-negative and minimum must be positive."
        )

    protected_value = max(
        float(value),
        float(minimum),
    )

    return float(
        10.0 ** ceil(
            log10(protected_value)
        )
    )


def _deterministic_perturbation(
    grounded_laplacian: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct symmetric-size deterministic plus/minus perturbations."""

    matrix = np.asarray(
        grounded_laplacian,
        dtype=np.float64,
    )

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
    ):
        raise ValueError(
            "grounded_laplacian must be a non-empty square matrix."
        )

    row_indices, column_indices = np.indices(
        matrix.shape
    )

    pattern = (
        (
            3 * row_indices
            + 5 * column_indices
            + 1
        )
        % 7
    ).astype(np.float64) - 3.0

    pattern_norm = float(
        np.linalg.norm(
            pattern,
            ord=2,
        )
    )

    if pattern_norm == 0.0:
        raise RuntimeError(
            "The deterministic perturbation pattern is degenerate."
        )

    normalized_pattern = (
        pattern
        / pattern_norm
    )

    matrix_scale = max(
        1.0,
        float(
            np.linalg.norm(
                matrix,
                ord=2,
            )
        ),
    )

    perturbation_absolute_scale = (
        PERTURBATION_EPSILON_MULTIPLIER
        * np.finfo(np.float64).eps
        * matrix_scale
    )

    perturbation = (
        perturbation_absolute_scale
        * normalized_pattern
    )

    plus_matrix = np.asarray(
        matrix + perturbation,
        dtype=np.float64,
    )

    minus_matrix = np.asarray(
        matrix - perturbation,
        dtype=np.float64,
    )

    return (
        plus_matrix,
        minus_matrix,
        float(perturbation_absolute_scale),
    )


def _energy_from_grounded_laplacian(
    grounded_laplacian: np.ndarray,
) -> float:
    """Compute lambda_max(P) directly from a grounded Laplacian."""

    matrix = np.asarray(
        grounded_laplacian,
        dtype=np.float64,
    )

    identity_matrix = np.eye(
        matrix.shape[0],
        dtype=np.float64,
    )

    solution_raw = solve_continuous_lyapunov(
        matrix.T,
        identity_matrix,
    )

    solution = 0.5 * (
        solution_raw
        + solution_raw.T
    )

    eigenvalues = np.linalg.eigvalsh(
        solution
    )

    if (
        not np.isfinite(eigenvalues).all()
        or float(eigenvalues[0]) <= 0.0
    ):
        raise ValueError(
            "The perturbed Lyapunov solution is not positive definite."
        )

    return float(
        eigenvalues[-1]
    )


def _extract_edges(
    topology_edges: pd.DataFrame,
) -> dict[str, tuple[tuple[str, str], ...]]:
    """Build stable edge tuples indexed by topology ID."""

    return {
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


def calibrate_topology_library(
    tables: TopologyLibraryTables,
    *,
    high_precision_time_tolerance: float = (
        DEFAULT_HIGH_PRECISION_TIME_TOLERANCE
    ),
) -> NumericalCalibrationResult:
    """Calibrate continuous comparison tolerances from a complete library."""

    validate_topology_library_tables(
        tables
    )

    if (
        isinstance(high_precision_time_tolerance, bool)
        or not np.isfinite(high_precision_time_tolerance)
        or high_precision_time_tolerance <= 0.0
    ):
        raise ValueError(
            "high_precision_time_tolerance must be finite and positive."
        )

    topology_master = tables.topology_master
    topology_edges = tables.topology_edges

    required_columns = (
        "worst_case_error_energy",
        "settling_time_math_eps_0_02",
        "settling_time_math_uncertainty_eps_0_02",
        "grounded_laplacian_condition_number",
        "metrics_complete",
    )

    missing_columns = tuple(
        column
        for column in required_columns
        if column not in topology_master.columns
    )

    if missing_columns:
        raise ValueError(
            "The topology master is missing calibration fields: "
            + ", ".join(missing_columns)
        )

    if not topology_master["metrics_complete"].all():
        raise ValueError(
            "Numerical calibration requires a complete metric library."
        )

    required_numeric_columns = list(
        required_columns[:-1]
    )

    if topology_master[
        required_numeric_columns
    ].isna().any().any():
        raise ValueError(
            "Numerical calibration fields cannot contain missing values."
        )

    edges_by_topology_id = _extract_edges(
        topology_edges
    )

    records: list[TopologyCalibrationRecord] = []

    for _, row in topology_master.sort_values(
        [
            "node_count",
            "configuration_id",
            "readable_id",
        ]
    ).iterrows():
        topology_id = str(row["topology_id"])
        readable_id = str(row["readable_id"])

        configuration = OODAConfiguration(
            observe=int(row["observe_count"]),
            orient=int(row["orient_count"]),
            decide=int(row["decide_count"]),
            act=int(row["act_count"]),
        )

        try:
            edges = edges_by_topology_id[
                topology_id
            ]
        except KeyError as error:
            raise ValueError(
                f"Missing edges for topology {topology_id}."
            ) from error

        reversed_edges = tuple(
            reversed(edges)
        )

        matrices = build_topology_matrices(
            configuration,
            edges,
            require_root_reachable=True,
        )

        grounded_laplacian = np.asarray(
            matrices.grounded_laplacian,
            dtype=np.float64,
        )

        (
            plus_matrix,
            minus_matrix,
            perturbation_absolute_scale,
        ) = _deterministic_perturbation(
            grounded_laplacian
        )

        refined_t002 = evaluate_math_settling_time(
            configuration,
            edges,
            threshold=0.02,
            time_tolerance=high_precision_time_tolerance,
        )

        repeat_t002 = evaluate_math_settling_time(
            configuration,
            edges,
            threshold=0.02,
            time_tolerance=high_precision_time_tolerance,
        )

        reversed_t002 = evaluate_math_settling_time(
            configuration,
            reversed_edges,
            threshold=0.02,
            time_tolerance=high_precision_time_tolerance,
        )

        refined_t001 = evaluate_math_settling_time(
            configuration,
            edges,
            threshold=0.01,
            time_tolerance=high_precision_time_tolerance,
        )

        refined_t005 = evaluate_math_settling_time(
            configuration,
            edges,
            threshold=0.05,
            time_tolerance=high_precision_time_tolerance,
        )

        refined_basis_t002 = evaluate_basis_settling_time(
            configuration,
            edges,
            threshold=0.02,
            time_tolerance=high_precision_time_tolerance,
        )

        plus_t002 = strict_worst_case_settling_time(
            plus_matrix,
            threshold=0.02,
            time_tolerance=high_precision_time_tolerance,
        )

        minus_t002 = strict_worst_case_settling_time(
            minus_matrix,
            threshold=0.02,
            time_tolerance=high_precision_time_tolerance,
        )

        stored_t002 = float(
            row["settling_time_math_eps_0_02"]
        )

        stored_t002_uncertainty = float(
            row[
                "settling_time_math_uncertainty_eps_0_02"
            ]
        )

        refined_t002_value = (
            refined_t002.settling_time
        )

        repeat_t002_value = (
            repeat_t002.settling_time
        )

        reversed_t002_value = (
            reversed_t002.settling_time
        )

        stored_refined_settling_abs_error = abs(
            stored_t002
            - refined_t002_value
        )

        repeat_settling_abs_error = abs(
            repeat_t002_value
            - refined_t002_value
        )

        edge_order_settling_abs_error = abs(
            reversed_t002_value
            - refined_t002_value
        )

        perturbation_settling_abs_error = max(
            abs(
                plus_t002.settling_time
                - refined_t002_value
            ),
            abs(
                minus_t002.settling_time
                - refined_t002_value
            ),
        )

        recomputed_energy = evaluate_worst_case_error_energy(
            configuration,
            edges,
        ).worst_case_error_energy

        repeat_energy = evaluate_worst_case_error_energy(
            configuration,
            edges,
        ).worst_case_error_energy

        reversed_energy = evaluate_worst_case_error_energy(
            configuration,
            reversed_edges,
        ).worst_case_error_energy

        plus_energy = _energy_from_grounded_laplacian(
            plus_matrix
        )

        minus_energy = _energy_from_grounded_laplacian(
            minus_matrix
        )

        stored_energy = float(
            row["worst_case_error_energy"]
        )

        stored_recomputed_energy_abs_error = abs(
            stored_energy
            - recomputed_energy
        )

        repeat_energy_abs_error = abs(
            repeat_energy
            - recomputed_energy
        )

        edge_order_energy_abs_error = abs(
            reversed_energy
            - recomputed_energy
        )

        perturbation_energy_abs_error = max(
            abs(
                plus_energy
                - recomputed_energy
            ),
            abs(
                minus_energy
                - recomputed_energy
            ),
        )

        threshold_order_valid = (
            refined_t001.settling_time
            >= refined_t002.settling_time
            >= refined_t005.settling_time
        )

        basis_bound_valid = (
            refined_basis_t002.worst_basis_settling_time
            <= refined_t002.settling_time
            + 2.0 * high_precision_time_tolerance
        )

        records.append(
            TopologyCalibrationRecord(
                topology_id=topology_id,
                readable_id=readable_id,
                edge_count=int(row["edge_count"]),
                grounded_laplacian_condition_number=float(
                    row[
                        "grounded_laplacian_condition_number"
                    ]
                ),
                stored_settling_time_eps_0_02=stored_t002,
                stored_settling_uncertainty_eps_0_02=(
                    stored_t002_uncertainty
                ),
                refined_settling_time_eps_0_02=(
                    refined_t002_value
                ),
                refined_settling_uncertainty_eps_0_02=(
                    refined_t002.uncertainty_width
                ),
                repeat_settling_time_eps_0_02=(
                    repeat_t002_value
                ),
                reversed_edge_settling_time_eps_0_02=(
                    reversed_t002_value
                ),
                basis_settling_time_eps_0_02=(
                    refined_basis_t002.worst_basis_settling_time
                ),
                refined_settling_time_eps_0_01=(
                    refined_t001.settling_time
                ),
                refined_settling_time_eps_0_05=(
                    refined_t005.settling_time
                ),
                stored_refined_settling_abs_error=(
                    stored_refined_settling_abs_error
                ),
                repeat_settling_abs_error=(
                    repeat_settling_abs_error
                ),
                edge_order_settling_abs_error=(
                    edge_order_settling_abs_error
                ),
                perturbation_settling_abs_error=(
                    perturbation_settling_abs_error
                ),
                repeat_settling_relative_error=_relative_error(
                    repeat_settling_abs_error,
                    refined_t002_value,
                ),
                edge_order_settling_relative_error=(
                    _relative_error(
                        edge_order_settling_abs_error,
                        refined_t002_value,
                    )
                ),
                perturbation_settling_relative_error=(
                    _relative_error(
                        perturbation_settling_abs_error,
                        refined_t002_value,
                    )
                ),
                stored_worst_case_error_energy=stored_energy,
                recomputed_worst_case_error_energy=(
                    recomputed_energy
                ),
                repeat_worst_case_error_energy=repeat_energy,
                reversed_edge_worst_case_error_energy=(
                    reversed_energy
                ),
                stored_recomputed_energy_abs_error=(
                    stored_recomputed_energy_abs_error
                ),
                repeat_energy_abs_error=repeat_energy_abs_error,
                edge_order_energy_abs_error=(
                    edge_order_energy_abs_error
                ),
                perturbation_energy_abs_error=(
                    perturbation_energy_abs_error
                ),
                repeat_energy_relative_error=(
                    _relative_error(
                        repeat_energy_abs_error,
                        recomputed_energy,
                    )
                ),
                edge_order_energy_relative_error=(
                    _relative_error(
                        edge_order_energy_abs_error,
                        recomputed_energy,
                    )
                ),
                perturbation_energy_relative_error=(
                    _relative_error(
                        perturbation_energy_abs_error,
                        recomputed_energy,
                    )
                ),
                perturbation_absolute_scale=(
                    perturbation_absolute_scale
                ),
                threshold_order_valid=threshold_order_valid,
                basis_bound_valid=basis_bound_valid,
            )
        )

    record_tuple = tuple(records)

    def maximum(
        field_name: str,
    ) -> float:
        return max(
            float(
                getattr(record, field_name)
            )
            for record in record_tuple
        )

    settling_atol_evidence = max(
        4.0
        * maximum(
            "stored_settling_uncertainty_eps_0_02"
        ),
        4.0
        * maximum(
            "stored_refined_settling_abs_error"
        ),
        20.0
        * maximum(
            "repeat_settling_abs_error"
        ),
        20.0
        * maximum(
            "edge_order_settling_abs_error"
        ),
        20.0
        * maximum(
            "perturbation_settling_abs_error"
        ),
    )

    settling_rtol_evidence = max(
        20.0
        * maximum(
            "repeat_settling_relative_error"
        ),
        20.0
        * maximum(
            "edge_order_settling_relative_error"
        ),
        20.0
        * maximum(
            "perturbation_settling_relative_error"
        ),
    )

    energy_atol_evidence = max(
        20.0
        * maximum(
            "stored_recomputed_energy_abs_error"
        ),
        20.0
        * maximum(
            "repeat_energy_abs_error"
        ),
        20.0
        * maximum(
            "edge_order_energy_abs_error"
        ),
        20.0
        * maximum(
            "perturbation_energy_abs_error"
        ),
    )

    energy_rtol_evidence = max(
        20.0
        * maximum(
            "repeat_energy_relative_error"
        ),
        20.0
        * maximum(
            "edge_order_energy_relative_error"
        ),
        20.0
        * maximum(
            "perturbation_energy_relative_error"
        ),
    )

    candidates = NumericalToleranceCandidates(
        settling_time_atol=_power_of_ten_ceiling(
            settling_atol_evidence,
            minimum=1e-9,
        ),
        settling_time_rtol=_power_of_ten_ceiling(
            settling_rtol_evidence,
            minimum=1e-12,
        ),
        worst_case_error_energy_atol=(
            _power_of_ten_ceiling(
                energy_atol_evidence,
                minimum=1e-13,
            )
        ),
        worst_case_error_energy_rtol=(
            _power_of_ten_ceiling(
                energy_rtol_evidence,
                minimum=1e-12,
            )
        ),
    )

    summary = NumericalCalibrationSummary(
        calibration_version=NUMERICAL_CALIBRATION_VERSION,
        topology_count=len(record_tuple),
        high_precision_time_tolerance=float(
            high_precision_time_tolerance
        ),
        perturbation_relative_scale=float(
            PERTURBATION_EPSILON_MULTIPLIER
            * np.finfo(np.float64).eps
        ),
        maximum_stored_settling_uncertainty=maximum(
            "stored_settling_uncertainty_eps_0_02"
        ),
        maximum_refined_settling_uncertainty=maximum(
            "refined_settling_uncertainty_eps_0_02"
        ),
        maximum_stored_refined_settling_abs_error=maximum(
            "stored_refined_settling_abs_error"
        ),
        maximum_repeat_settling_abs_error=maximum(
            "repeat_settling_abs_error"
        ),
        maximum_edge_order_settling_abs_error=maximum(
            "edge_order_settling_abs_error"
        ),
        maximum_perturbation_settling_abs_error=maximum(
            "perturbation_settling_abs_error"
        ),
        maximum_repeat_settling_relative_error=maximum(
            "repeat_settling_relative_error"
        ),
        maximum_edge_order_settling_relative_error=maximum(
            "edge_order_settling_relative_error"
        ),
        maximum_perturbation_settling_relative_error=maximum(
            "perturbation_settling_relative_error"
        ),
        maximum_stored_recomputed_energy_abs_error=maximum(
            "stored_recomputed_energy_abs_error"
        ),
        maximum_repeat_energy_abs_error=maximum(
            "repeat_energy_abs_error"
        ),
        maximum_edge_order_energy_abs_error=maximum(
            "edge_order_energy_abs_error"
        ),
        maximum_perturbation_energy_abs_error=maximum(
            "perturbation_energy_abs_error"
        ),
        maximum_repeat_energy_relative_error=maximum(
            "repeat_energy_relative_error"
        ),
        maximum_edge_order_energy_relative_error=maximum(
            "edge_order_energy_relative_error"
        ),
        maximum_perturbation_energy_relative_error=maximum(
            "perturbation_energy_relative_error"
        ),
        all_threshold_orders_valid=all(
            record.threshold_order_valid
            for record in record_tuple
        ),
        all_basis_bounds_valid=all(
            record.basis_bound_valid
            for record in record_tuple
        ),
        candidates=candidates,
        policy_status="candidate_not_frozen",
        python_version=sys.version.split()[0],
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        pandas_version=pd.__version__,
        platform_description=platform.platform(),
    )

    return NumericalCalibrationResult(
        records=record_tuple,
        summary=summary,
    )


def _write_csv_atomic(
    dataframe: pd.DataFrame,
    destination: Path,
) -> Path:
    """Atomically write one UTF-8 CSV file."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )

    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        dataframe.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
            lineterminator="\n",
        )

        os.replace(
            temporary_path,
            destination,
        )

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise

    return destination


def _write_json_atomic(
    payload: dict[str, object],
    destination: Path,
) -> Path:
    """Atomically write stable human-readable JSON."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )

    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        temporary_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        os.replace(
            temporary_path,
            destination,
        )

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise

    return destination


def export_numerical_calibration(
    result: NumericalCalibrationResult,
    output_directory: str | Path,
    *,
    filename_prefix: str = "numerical_calibration_4_node",
) -> NumericalCalibrationExport:
    """Export per-topology evidence and aggregate candidate tolerances."""

    if not filename_prefix:
        raise ValueError(
            "filename_prefix must be non-empty."
        )

    output_path = Path(output_directory)

    records_csv = _write_csv_atomic(
        result.records_dataframe(),
        output_path
        / f"{filename_prefix}_records.csv",
    )

    summary_json = _write_json_atomic(
        result.summary.to_dict(),
        output_path
        / f"{filename_prefix}_summary.json",
    )

    return NumericalCalibrationExport(
        records_csv=records_csv,
        summary_json=summary_json,
        topology_count=len(result.records),
    )
