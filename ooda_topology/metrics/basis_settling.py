"""Certified strict settling times for standard-basis initial errors."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.optimize import brentq

from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    build_topology_matrices,
)
from ooda_topology.metrics.transition import (
    build_lyapunov_tail_bound,
    state_transition_basis_norms,
)


BASIS_SETTLING_POLICY_VERSION: Final[str] = (
    "basis-settling-1.0.0"
)


@dataclass(frozen=True, slots=True)
class BasisSettlingTimeResult:
    """Strict settling-time results for every standard basis vector."""

    threshold: float
    basis_crossing_estimates: tuple[float, ...]
    basis_settling_times: tuple[float, ...]
    basis_uncertainty_widths: tuple[float, ...]
    worst_basis_index: int
    worst_basis_settling_time: float
    maximum_uncertainty_width: float
    tail_certification_time: float
    total_function_evaluation_count: int
    total_interval_subdivision_count: int
    time_tolerance: float
    policy_version: str = BASIS_SETTLING_POLICY_VERSION

    def __post_init__(self) -> None:
        """Validate the strict standard-basis result."""

        result_count = len(self.basis_settling_times)

        if result_count == 0:
            raise ValueError(
                "At least one standard-basis response is required."
            )

        if (
            len(self.basis_crossing_estimates) != result_count
            or len(self.basis_uncertainty_widths) != result_count
        ):
            raise ValueError(
                "All basis-result collections must have equal length."
            )

        if not 0.0 < self.threshold < 1.0:
            raise ValueError(
                "threshold must lie strictly between zero and one."
            )

        if self.time_tolerance <= 0.0:
            raise ValueError(
                "time_tolerance must be positive."
            )

        if not 0 <= self.worst_basis_index < result_count:
            raise ValueError(
                "worst_basis_index lies outside the basis range."
            )

        if (
            not np.isfinite(self.tail_certification_time)
            or self.tail_certification_time < 0.0
        ):
            raise ValueError(
                "tail_certification_time must be finite and non-negative."
            )

        if any(
            not np.isfinite(value) or value < 0.0
            for value in (
                *self.basis_crossing_estimates,
                *self.basis_settling_times,
                *self.basis_uncertainty_widths,
            )
        ):
            raise ValueError(
                "All basis settling values must be finite and non-negative."
            )

        numerical_slack = (
            256.0
            * np.finfo(np.float64).eps
            * max(1.0, self.time_tolerance)
        )

        if any(
            width > self.time_tolerance + numerical_slack
            for width in self.basis_uncertainty_widths
        ):
            raise ValueError(
                "A basis uncertainty width exceeds time_tolerance."
            )

        if self.worst_basis_settling_time != max(
            self.basis_settling_times
        ):
            raise ValueError(
                "worst_basis_settling_time is inconsistent."
            )

        if self.maximum_uncertainty_width != max(
            self.basis_uncertainty_widths
        ):
            raise ValueError(
                "maximum_uncertainty_width is inconsistent."
            )

        if self.worst_basis_settling_time > self.tail_certification_time:
            raise ValueError(
                "The worst basis settling time exceeds the tail certificate."
            )

        for field_name, value in {
            "total_function_evaluation_count": (
                self.total_function_evaluation_count
            ),
            "total_interval_subdivision_count": (
                self.total_interval_subdivision_count
            ),
        }.items():
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )


@dataclass(frozen=True, slots=True)
class _SingleBasisCertification:
    crossing_estimate: float
    settling_time_upper_bound: float
    uncertainty_width: float
    interval_subdivision_count: int


def _validate_threshold(threshold: float) -> float:
    """Validate one basis-response threshold."""

    if isinstance(threshold, bool):
        raise ValueError(
            "threshold must be a real number between zero and one."
        )

    try:
        value = float(threshold)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "threshold must be a real number between zero and one."
        ) from error

    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(
            "threshold must lie strictly between zero and one."
        )

    return value


def _validate_time_tolerance(time_tolerance: float) -> float:
    """Validate one positive time-certification tolerance."""

    if isinstance(time_tolerance, bool):
        raise ValueError(
            "time_tolerance must be positive."
        )

    try:
        value = float(time_tolerance)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "time_tolerance must be positive."
        ) from error

    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(
            "time_tolerance must be positive."
        )

    return value


def strict_basis_settling_time(
    grounded_laplacian: np.ndarray,
    threshold: float,
    *,
    time_tolerance: float = 1e-7,
    maximum_subdivisions: int = 200_000,
) -> BasisSettlingTimeResult:
    """Compute strict settling times for every standard basis response."""

    validated_threshold = _validate_threshold(threshold)
    validated_tolerance = _validate_time_tolerance(
        time_tolerance
    )

    if (
        type(maximum_subdivisions) is not int
        or maximum_subdivisions <= 0
    ):
        raise ValueError(
            "maximum_subdivisions must be a positive integer."
        )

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

    if not np.isfinite(matrix).all():
        raise ValueError(
            "grounded_laplacian must contain only finite values."
        )

    matrix_norm = float(
        np.linalg.norm(
            matrix,
            ord=2,
        )
    )

    if not np.isfinite(matrix_norm) or matrix_norm <= 0.0:
        raise ValueError(
            "grounded_laplacian must have a positive finite norm."
        )

    tail_bound = build_lyapunov_tail_bound(matrix)

    tail_time = float(
        np.nextafter(
            tail_bound.threshold_time(
                validated_threshold
            ),
            np.inf,
        )
    )

    machine_epsilon = np.finfo(np.float64).eps

    all_basis_cache: dict[
        float,
        tuple[float, ...],
    ] = {}

    def evaluate_all_basis_norms(
        time: float,
    ) -> tuple[float, ...]:
        cached = all_basis_cache.get(time)

        if cached is not None:
            return cached

        values = state_transition_basis_norms(
            matrix,
            time,
        )

        all_basis_cache[time] = values
        return values

    def certify_one_basis(
        basis_index: int,
    ) -> _SingleBasisCertification:
        local_sample_times: set[float] = set()
        subdivision_count = 0

        def evaluate_norm(time: float) -> float:
            local_sample_times.add(time)
            return evaluate_all_basis_norms(time)[basis_index]

        def interval_is_below(
            left_time: float,
            right_time: float,
        ) -> bool:
            midpoint = 0.5 * (
                left_time + right_time
            )

            midpoint_norm = evaluate_norm(midpoint)

            half_width = 0.5 * (
                right_time - left_time
            )

            derivative_bound = (
                matrix_norm
                * tail_bound.evaluate(
                    left_time
                )
            )

            upper_bound = (
                midpoint_norm
                + derivative_bound
                * half_width
            )

            numerical_margin = (
                4096.0
                * machine_epsilon
                * max(
                    1.0,
                    validated_threshold,
                    midpoint_norm,
                    upper_bound,
                    derivative_bound * half_width,
                )
            )

            return (
                np.nextafter(
                    upper_bound + numerical_margin,
                    np.inf,
                )
                <= validated_threshold
            )

        def find_last_uncertified_interval(
            left_time: float,
            right_time: float,
        ) -> tuple[float, float] | None:
            nonlocal subdivision_count

            if interval_is_below(
                left_time,
                right_time,
            ):
                return None

            if (
                right_time - left_time
                <= validated_tolerance
            ):
                return (
                    left_time,
                    right_time,
                )

            subdivision_count += 1

            if subdivision_count > maximum_subdivisions:
                raise RuntimeError(
                    "The basis settling search exceeded "
                    "maximum_subdivisions."
                )

            midpoint = 0.5 * (
                left_time + right_time
            )

            evaluate_norm(midpoint)

            right_result = find_last_uncertified_interval(
                midpoint,
                right_time,
            )

            if right_result is not None:
                return right_result

            return find_last_uncertified_interval(
                left_time,
                midpoint,
            )

        if evaluate_norm(0.0) <= validated_threshold:
            raise RuntimeError(
                "A unit basis response must have norm one at time zero."
            )

        tail_norm = evaluate_norm(tail_time)

        threshold_slack = (
            4096.0
            * machine_epsilon
            * max(
                1.0,
                validated_threshold,
                tail_norm,
            )
        )

        if tail_norm > validated_threshold + threshold_slack:
            raise RuntimeError(
                "The certified tail time does not bound the basis response."
            )

        last_interval = find_last_uncertified_interval(
            0.0,
            tail_time,
        )

        if last_interval is None:
            raise RuntimeError(
                "No basis threshold-crossing interval was found."
            )

        interval_start, interval_end = last_interval

        if (
            evaluate_norm(interval_end)
            > validated_threshold
            + threshold_slack
        ):
            raise RuntimeError(
                "The certified basis upper endpoint exceeds the threshold."
            )

        ordered_samples = tuple(
            sorted(local_sample_times)
        )

        latest_bracket: tuple[
            float,
            float,
        ] | None = None

        for left_time, right_time in zip(
            ordered_samples,
            ordered_samples[1:],
        ):
            if (
                evaluate_norm(left_time)
                > validated_threshold
                and evaluate_norm(right_time)
                <= validated_threshold
            ):
                latest_bracket = (
                    left_time,
                    right_time,
                )

        crossing_estimate = interval_end

        if latest_bracket is not None:
            bracket_left, bracket_right = latest_bracket

            crossing_estimate = float(
                brentq(
                    lambda time: (
                        evaluate_norm(time)
                        - validated_threshold
                    ),
                    bracket_left,
                    bracket_right,
                    xtol=max(
                        np.finfo(np.float64).tiny,
                        validated_tolerance / 16.0,
                    ),
                    rtol=8.0 * machine_epsilon,
                    maxiter=200,
                )
            )

        return _SingleBasisCertification(
            crossing_estimate=crossing_estimate,
            settling_time_upper_bound=interval_end,
            uncertainty_width=(
                interval_end - interval_start
            ),
            interval_subdivision_count=subdivision_count,
        )

    certifications = tuple(
        certify_one_basis(basis_index)
        for basis_index in range(matrix.shape[0])
    )

    basis_settling_times = tuple(
        result.settling_time_upper_bound
        for result in certifications
    )

    worst_basis_index = max(
        range(len(basis_settling_times)),
        key=basis_settling_times.__getitem__,
    )

    basis_uncertainty_widths = tuple(
        result.uncertainty_width
        for result in certifications
    )

    return BasisSettlingTimeResult(
        threshold=validated_threshold,
        basis_crossing_estimates=tuple(
            result.crossing_estimate
            for result in certifications
        ),
        basis_settling_times=basis_settling_times,
        basis_uncertainty_widths=basis_uncertainty_widths,
        worst_basis_index=worst_basis_index,
        worst_basis_settling_time=(
            basis_settling_times[worst_basis_index]
        ),
        maximum_uncertainty_width=max(
            basis_uncertainty_widths
        ),
        tail_certification_time=tail_time,
        total_function_evaluation_count=len(
            all_basis_cache
        ),
        total_interval_subdivision_count=sum(
            result.interval_subdivision_count
            for result in certifications
        ),
        time_tolerance=validated_tolerance,
    )


def evaluate_basis_settling_time(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
    threshold: float,
    *,
    time_tolerance: float = 1e-7,
    maximum_subdivisions: int = 200_000,
) -> BasisSettlingTimeResult:
    """Evaluate strict basis-response settling times for one topology."""

    matrices = build_topology_matrices(
        configuration,
        edges,
        require_root_reachable=True,
    )

    return strict_basis_settling_time(
        matrices.grounded_laplacian,
        threshold,
        time_tolerance=time_tolerance,
        maximum_subdivisions=maximum_subdivisions,
    )
