"""Exact positive-definite symmetric-part contraction certification.

For the follower error system

    e_dot = -L_g e,

the squared Euclidean norm satisfies

    d/dt ||e||_2^2 = -e.T (L_g + L_g.T) e.

Consequently, exact positive definiteness of the integer symmetric part proves
strict Euclidean contraction and makes the first threshold crossing the strict
settling time.  Sylvester's criterion is evaluated with exact integer
determinants, so no floating-point eigenvalue decision enters the certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Final, Sequence

import numpy as np
from scipy.optimize import brentq

from ooda_topology.metrics.settling import StrictSettlingTimeResult
from ooda_topology.metrics.transition import (
    build_lyapunov_tail_bound,
    state_transition_worst_case_norm,
)

EXACT_PD_CONTRACTION_VERSION: Final[str] = (
    "exact-pd-contraction-1.0.0"
)
_RAW_CODE_BITS: Final[int] = 42
_FOLLOWER_COUNT: Final[int] = 6
_ROW_BLOCK_WIDTH: Final[int] = 7
_FOLLOWER_MASK: Final[int] = (1 << _FOLLOWER_COUNT) - 1


@dataclass(frozen=True, slots=True)
class ExactPositiveDefiniteCertificate:
    """Exact Sylvester certificate for ``L_g + L_g.T``."""

    certified: bool
    leading_principal_minors: tuple[int, ...]
    matrix_size: int
    certificate_version: str = EXACT_PD_CONTRACTION_VERSION

    def __post_init__(self) -> None:
        """Validate one exact certificate."""

        if type(self.certified) is not bool:
            raise ValueError("certified must be boolean.")
        if (
            type(self.matrix_size) is not int
            or self.matrix_size <= 0
        ):
            raise ValueError("matrix_size must be a positive integer.")
        if len(self.leading_principal_minors) > self.matrix_size:
            raise ValueError("Too many leading principal minors were stored.")
        if any(
            type(value) is not int
            for value in self.leading_principal_minors
        ):
            raise ValueError("Leading principal minors must be integers.")
        if self.certified and (
            len(self.leading_principal_minors) != self.matrix_size
            or any(value <= 0 for value in self.leading_principal_minors)
        ):
            raise ValueError("A certified result must contain positive minors.")


def _validated_integer_grounded_laplacian(
    grounded_laplacian: np.ndarray,
) -> np.ndarray:
    """Return an exact integer grounded-Laplacian representation."""

    matrix = np.asarray(grounded_laplacian, dtype=np.float64)

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
    ):
        raise ValueError(
            "grounded_laplacian must be a nonempty square matrix."
        )
    if not np.isfinite(matrix).all():
        raise ValueError(
            "grounded_laplacian must contain finite values."
        )

    rounded = np.rint(matrix)

    if not np.array_equal(matrix, rounded):
        raise ValueError(
            "The exact certificate requires an integer matrix."
        )

    integer_matrix = np.asarray(rounded, dtype=np.int64)

    if np.any(np.diag(integer_matrix) <= 0):
        raise ValueError(
            "Grounded-Laplacian diagonal entries must be positive."
        )

    off_diagonal = integer_matrix.copy()
    np.fill_diagonal(off_diagonal, 0)

    if np.any(off_diagonal > 0):
        raise ValueError(
            "Grounded-Laplacian off-diagonal entries must be nonpositive."
        )

    return integer_matrix


def _bareiss_determinant(matrix: Sequence[Sequence[int]]) -> int:
    """Return one exact integer determinant by fraction-free elimination."""

    order = len(matrix)

    if order == 0:
        return 1
    if any(len(row) != order for row in matrix):
        raise ValueError("matrix must be square.")

    work = [
        [int(value) for value in row]
        for row in matrix
    ]

    if order == 1:
        return work[0][0]

    sign = 1
    previous_pivot = 1

    for pivot_index in range(order - 1):
        if work[pivot_index][pivot_index] == 0:
            swap_index = next(
                (
                    row_index
                    for row_index in range(pivot_index + 1, order)
                    if work[row_index][pivot_index] != 0
                ),
                None,
            )

            if swap_index is None:
                return 0

            work[pivot_index], work[swap_index] = (
                work[swap_index],
                work[pivot_index],
            )
            sign = -sign

        pivot = work[pivot_index][pivot_index]

        for row_index in range(pivot_index + 1, order):
            for column_index in range(pivot_index + 1, order):
                numerator = (
                    work[row_index][column_index] * pivot
                    - work[row_index][pivot_index]
                    * work[pivot_index][column_index]
                )

                if numerator % previous_pivot != 0:
                    raise RuntimeError(
                        "Bareiss elimination lost exact divisibility."
                    )

                work[row_index][column_index] = (
                    numerator // previous_pivot
                )

        previous_pivot = pivot

        for row_index in range(pivot_index + 1, order):
            work[row_index][pivot_index] = 0

    return sign * work[-1][-1]


def _certificate_from_symmetric_integer_matrix(
    symmetric_part: Sequence[Sequence[int]],
) -> ExactPositiveDefiniteCertificate:
    """Apply exact Sylvester's criterion to one symmetric integer matrix."""

    size = len(symmetric_part)

    if size == 0 or any(len(row) != size for row in symmetric_part):
        raise ValueError(
            "symmetric_part must be a nonempty square matrix."
        )

    for row_index in range(size):
        for column_index in range(size):
            if (
                int(symmetric_part[row_index][column_index])
                != int(symmetric_part[column_index][row_index])
            ):
                raise ValueError("symmetric_part must be symmetric.")

    minors: list[int] = []

    for order in range(1, size + 1):
        leading_block = [
            [
                int(symmetric_part[row_index][column_index])
                for column_index in range(order)
            ]
            for row_index in range(order)
        ]
        determinant = _bareiss_determinant(leading_block)
        minors.append(determinant)

        if determinant <= 0:
            return ExactPositiveDefiniteCertificate(
                certified=False,
                leading_principal_minors=tuple(minors),
                matrix_size=size,
            )

    return ExactPositiveDefiniteCertificate(
        certified=True,
        leading_principal_minors=tuple(minors),
        matrix_size=size,
    )


def exact_symmetric_part_positive_definite_certificate(
    grounded_laplacian: np.ndarray,
) -> ExactPositiveDefiniteCertificate:
    """Certify ``L_g + L_g.T`` positive definite with exact arithmetic."""

    matrix = _validated_integer_grounded_laplacian(
        grounded_laplacian
    )
    symmetric_part = matrix + matrix.T
    return _certificate_from_symmetric_integer_matrix(
        symmetric_part.tolist()
    )


def _raw_code_symmetric_part(raw_code: int) -> list[list[int]]:
    """Decode only the exact symmetric part from one 42-bit dynamics code."""

    if type(raw_code) is not int or not 0 <= raw_code < (1 << _RAW_CODE_BITS):
        raise ValueError(
            "raw_code must be an integer in the 42-bit range."
        )

    follower_masks: list[int] = []
    root_inputs: list[int] = []
    symmetric_part = [
        [0 for _ in range(_FOLLOWER_COUNT)]
        for _ in range(_FOLLOWER_COUNT)
    ]

    for row_index in range(_FOLLOWER_COUNT):
        block = (
            raw_code >> (_ROW_BLOCK_WIDTH * row_index)
        ) & 0x7F
        follower_mask = block & _FOLLOWER_MASK
        root_input = (block >> _FOLLOWER_COUNT) & 1
        follower_masks.append(follower_mask)
        root_inputs.append(root_input)
        indegree = follower_mask.bit_count() + root_input

        if indegree <= 0:
            raise ValueError(
                "Every follower must have a positive total indegree."
            )

        symmetric_part[row_index][row_index] = 2 * indegree

    for first_index in range(_FOLLOWER_COUNT):
        for second_index in range(first_index + 1, _FOLLOWER_COUNT):
            coupling = -(
                (
                    follower_masks[first_index]
                    >> second_index
                )
                & 1
            ) - (
                (
                    follower_masks[second_index]
                    >> first_index
                )
                & 1
            )
            symmetric_part[first_index][second_index] = coupling
            symmetric_part[second_index][first_index] = coupling

    return symmetric_part


def raw_code_positive_definite_certificate(
    raw_code: int,
) -> ExactPositiveDefiniteCertificate:
    """Return the exact positive-definite certificate for one raw code."""

    return _certificate_from_symmetric_integer_matrix(
        _raw_code_symmetric_part(raw_code)
    )


def raw_code_positive_definite_certified(raw_code: int) -> bool:
    """Return only the exact certification flag for one raw code."""

    return raw_code_positive_definite_certificate(raw_code).certified


def _trace_settling_lower_bound(
    matrix: np.ndarray,
    threshold: float,
) -> float:
    """Return the project trace-based rigorous settling lower bound."""

    average_real_eigenvalue = float(
        np.trace(matrix) / matrix.shape[0]
    )

    if average_real_eigenvalue <= 0.0:
        raise ValueError(
            "The average grounded-Laplacian eigenvalue is nonpositive."
        )

    return float(
        log(1.0 / threshold) / average_real_eigenvalue
    )


def strict_worst_case_settling_time_exact_pd(
    grounded_laplacian: np.ndarray,
    threshold: float,
    *,
    time_tolerance: float = 1e-7,
) -> StrictSettlingTimeResult:
    """Compute strict settling time under an exact positive-definite proof."""

    if isinstance(threshold, bool):
        raise ValueError(
            "threshold must lie strictly between zero and one."
        )

    validated_threshold = float(threshold)

    if not 0.0 < validated_threshold < 1.0:
        raise ValueError(
            "threshold must lie strictly between zero and one."
        )
    if isinstance(time_tolerance, bool):
        raise ValueError("time_tolerance must be positive.")

    validated_tolerance = float(time_tolerance)

    if (
        not np.isfinite(validated_tolerance)
        or validated_tolerance <= 0.0
    ):
        raise ValueError("time_tolerance must be positive.")

    matrix_integer = _validated_integer_grounded_laplacian(
        grounded_laplacian
    )
    certificate = (
        exact_symmetric_part_positive_definite_certificate(
            matrix_integer
        )
    )

    if not certificate.certified:
        raise ValueError(
            "The grounded Laplacian lacks an exact positive-definite "
            "symmetric-part certificate."
        )

    matrix = np.asarray(matrix_integer, dtype=np.float64)
    tail_bound = build_lyapunov_tail_bound(matrix)
    tail_time = float(
        np.nextafter(
            tail_bound.threshold_time(validated_threshold),
            np.inf,
        )
    )
    tail_value = float(tail_bound.evaluate(tail_time))

    if tail_value > validated_threshold:
        raise RuntimeError("Lyapunov tail certification failed.")

    norm_cache: dict[float, float] = {}

    def evaluate_norm(time: float) -> float:
        key = float(time)
        cached = norm_cache.get(key)

        if cached is not None:
            return cached

        value = state_transition_worst_case_norm(matrix, key)
        norm_cache[key] = value
        return value

    machine_epsilon = np.finfo(np.float64).eps

    def numerical_margin(value: float) -> float:
        return float(
            4096.0
            * machine_epsilon
            * max(
                1.0,
                validated_threshold,
                abs(value),
            )
        )

    lower_time = max(
        0.0,
        _trace_settling_lower_bound(
            matrix,
            validated_threshold,
        ),
    )
    lower_norm = evaluate_norm(lower_time)

    if lower_norm <= validated_threshold:
        lower_time = 0.0
        lower_norm = evaluate_norm(lower_time)

    upper_time = tail_time
    upper_norm = evaluate_norm(upper_time)

    if lower_norm <= validated_threshold:
        raise RuntimeError(
            "The lower root bracket is not above the threshold."
        )
    if (
        upper_norm
        > validated_threshold + numerical_margin(upper_norm)
    ):
        raise RuntimeError(
            "The upper root bracket is not below the threshold."
        )

    root_xtol = max(
        np.finfo(np.float64).tiny,
        validated_tolerance / 32.0,
    )
    crossing_estimate = float(
        brentq(
            lambda time: (
                evaluate_norm(time) - validated_threshold
            ),
            lower_time,
            upper_time,
            xtol=root_xtol,
            rtol=8.0 * machine_epsilon,
            maxiter=100,
        )
    )
    certified_lower = max(
        lower_time,
        crossing_estimate - validated_tolerance,
    )
    certified_upper = min(
        upper_time,
        crossing_estimate + validated_tolerance,
    )
    subdivision_count = 0

    while (
        certified_upper - certified_lower
        > validated_tolerance
    ):
        midpoint = 0.5 * (
            certified_lower + certified_upper
        )
        midpoint_norm = evaluate_norm(midpoint)
        margin = numerical_margin(midpoint_norm)

        if (
            midpoint_norm + margin
            <= validated_threshold
        ):
            certified_upper = midpoint
        else:
            certified_lower = midpoint

        subdivision_count += 1

        if subdivision_count > 256:
            raise RuntimeError(
                "Monotone settling certification did not converge."
            )

    upper_norm = evaluate_norm(certified_upper)
    upper_margin = numerical_margin(upper_norm)

    while (
        upper_norm + upper_margin
        > validated_threshold
    ):
        certified_upper = float(
            np.nextafter(
                certified_upper
                + validated_tolerance / 8.0,
                np.inf,
            )
        )

        if certified_upper > tail_time:
            certified_upper = tail_time

        certified_lower = max(
            lower_time,
            certified_upper - validated_tolerance,
        )
        upper_norm = evaluate_norm(certified_upper)
        upper_margin = numerical_margin(upper_norm)

        if certified_upper == tail_time:
            break

    if (
        upper_norm
        > validated_threshold + upper_margin
    ):
        raise RuntimeError(
            "The certified upper endpoint remains above threshold."
        )

    crossing_residual = abs(
        evaluate_norm(crossing_estimate)
        - validated_threshold
    )

    return StrictSettlingTimeResult(
        threshold=validated_threshold,
        crossing_estimate=crossing_estimate,
        settling_time_upper_bound=certified_upper,
        last_uncertified_interval_start=certified_lower,
        latest_observed_above_time=certified_lower,
        tail_certification_time=tail_time,
        norm_at_certified_upper=upper_norm,
        tail_bound_at_certification=tail_value,
        crossing_residual=crossing_residual,
        time_tolerance=validated_tolerance,
        function_evaluation_count=len(norm_cache),
        interval_subdivision_count=subdivision_count,
        certified_interval_count=1,
    )
