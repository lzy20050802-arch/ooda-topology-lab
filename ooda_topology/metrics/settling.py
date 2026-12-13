"""Certified strict settling times without a monotonicity assumption."""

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
    state_transition_worst_case_norm,
)


SETTLING_TIME_POLICY_VERSION: Final[str] = "settling-time-1.0.0"


@dataclass(frozen=True, slots=True)
class StrictSettlingTimeResult:
    """Certified numerical result for the strict worst-case settling time."""

    threshold: float
    crossing_estimate: float
    settling_time_upper_bound: float
    last_uncertified_interval_start: float
    latest_observed_above_time: float
    tail_certification_time: float
    norm_at_certified_upper: float
    tail_bound_at_certification: float
    crossing_residual: float
    time_tolerance: float
    function_evaluation_count: int
    interval_subdivision_count: int
    certified_interval_count: int
    policy_version: str = SETTLING_TIME_POLICY_VERSION

    def __post_init__(self) -> None:
        """Reject internally inconsistent certification results."""

        finite_fields = {
            "threshold": self.threshold,
            "crossing_estimate": self.crossing_estimate,
            "settling_time_upper_bound": (
                self.settling_time_upper_bound
            ),
            "last_uncertified_interval_start": (
                self.last_uncertified_interval_start
            ),
            "latest_observed_above_time": (
                self.latest_observed_above_time
            ),
            "tail_certification_time": (
                self.tail_certification_time
            ),
            "norm_at_certified_upper": (
                self.norm_at_certified_upper
            ),
            "tail_bound_at_certification": (
                self.tail_bound_at_certification
            ),
            "crossing_residual": self.crossing_residual,
            "time_tolerance": self.time_tolerance,
        }

        for field_name, value in finite_fields.items():
            if not np.isfinite(value):
                raise ValueError(
                    f"{field_name} must be finite."
                )

        if not 0.0 < self.threshold < 1.0:
            raise ValueError(
                "threshold must lie strictly between zero and one."
            )

        if self.time_tolerance <= 0.0:
            raise ValueError(
                "time_tolerance must be positive."
            )

        if self.last_uncertified_interval_start < 0.0:
            raise ValueError(
                "The last uncertified interval cannot start before zero."
            )

        if (
            self.last_uncertified_interval_start
            > self.settling_time_upper_bound
        ):
            raise ValueError(
                "The uncertified interval bounds are reversed."
            )

        interval_width = (
            self.settling_time_upper_bound
            - self.last_uncertified_interval_start
        )

        numerical_slack = (
            128.0
            * np.finfo(np.float64).eps
            * max(
                1.0,
                self.settling_time_upper_bound,
                self.time_tolerance,
            )
        )

        if interval_width > self.time_tolerance + numerical_slack:
            raise ValueError(
                "The final uncertified interval exceeds time_tolerance."
            )

        if not (
            0.0
            <= self.latest_observed_above_time
            <= self.settling_time_upper_bound
            <= self.tail_certification_time
        ):
            raise ValueError(
                "The settling-time ordering is inconsistent."
            )

        if not (
            0.0
            <= self.crossing_estimate
            <= self.settling_time_upper_bound
        ):
            raise ValueError(
                "crossing_estimate must not exceed the certified upper "
                "bound."
            )

        if self.norm_at_certified_upper < 0.0:
            raise ValueError(
                "norm_at_certified_upper cannot be negative."
            )

        if self.tail_bound_at_certification < 0.0:
            raise ValueError(
                "tail_bound_at_certification cannot be negative."
            )

        if self.crossing_residual < 0.0:
            raise ValueError(
                "crossing_residual cannot be negative."
            )

        for field_name, value in {
            "function_evaluation_count": (
                self.function_evaluation_count
            ),
            "interval_subdivision_count": (
                self.interval_subdivision_count
            ),
            "certified_interval_count": (
                self.certified_interval_count
            ),
        }.items():
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )

    @property
    def uncertainty_width(self) -> float:
        """Return the width of the final possible crossing interval."""

        return (
            self.settling_time_upper_bound
            - self.last_uncertified_interval_start
        )

    @property
    def settling_time(self) -> float:
        """Return the conservative certified numerical settling time."""

        return self.settling_time_upper_bound


def _validate_threshold(threshold: float) -> float:
    """Validate one strict settling threshold."""

    if isinstance(threshold, bool):
        raise ValueError(
            "threshold must be a real number strictly between zero and one."
        )

    try:
        validated_threshold = float(threshold)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "threshold must be a real number strictly between zero and one."
        ) from error

    if (
        not np.isfinite(validated_threshold)
        or not 0.0 < validated_threshold < 1.0
    ):
        raise ValueError(
            "threshold must lie strictly between zero and one."
        )

    return validated_threshold


def _validate_time_tolerance(time_tolerance: float) -> float:
    """Validate the requested time-certification tolerance."""

    if isinstance(time_tolerance, bool):
        raise ValueError(
            "time_tolerance must be a finite positive real number."
        )

    try:
        validated_tolerance = float(time_tolerance)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "time_tolerance must be a finite positive real number."
        ) from error

    if (
        not np.isfinite(validated_tolerance)
        or validated_tolerance <= 0.0
    ):
        raise ValueError(
            "time_tolerance must be a finite positive real number."
        )

    return validated_tolerance


def strict_worst_case_settling_time(
    grounded_laplacian: np.ndarray,
    threshold: float,
    *,
    time_tolerance: float = 1e-7,
    maximum_subdivisions: int = 200_000,
) -> StrictSettlingTimeResult:
    """Compute a certified strict worst-case settling time.

    The algorithm does not assume that the transition-matrix operator norm
    is monotone. Every discarded interval is certified below the threshold
    by a Lipschitz bound derived from the Lyapunov tail estimate.
    """

    validated_threshold = _validate_threshold(
        threshold
    )

    validated_time_tolerance = _validate_time_tolerance(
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
            "grounded_laplacian must have a finite positive norm."
        )

    tail_bound = build_lyapunov_tail_bound(
        matrix
    )

    tail_certification_time = float(
        np.nextafter(
            tail_bound.threshold_time(
                validated_threshold
            ),
            np.inf,
        )
    )

    tail_bound_at_certification = tail_bound.evaluate(
        tail_certification_time
    )

    if (
        tail_bound_at_certification
        > validated_threshold
    ):
        raise RuntimeError(
            "The computed tail time does not certify the threshold."
        )

    norm_cache: dict[float, float] = {}

    def evaluate_norm(time: float) -> float:
        cached_value = norm_cache.get(
            time
        )

        if cached_value is not None:
            return cached_value

        value = state_transition_worst_case_norm(
            matrix,
            time,
        )

        norm_cache[time] = value

        return value

    subdivision_count = 0
    certified_interval_count = 0

    machine_epsilon = np.finfo(
        np.float64
    ).eps

    def interval_is_certified_below(
        left_time: float,
        right_time: float,
    ) -> bool:
        """Certify an entire interval below the threshold."""

        nonlocal certified_interval_count

        midpoint = 0.5 * (
            left_time
            + right_time
        )

        midpoint_norm = evaluate_norm(
            midpoint
        )

        half_width = 0.5 * (
            right_time
            - left_time
        )

        derivative_bound = (
            matrix_norm
            * tail_bound.evaluate(
                left_time
            )
        )

        interval_upper_bound = (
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
                interval_upper_bound,
                derivative_bound * half_width,
            )
        )

        safe_upper_bound = float(
            np.nextafter(
                interval_upper_bound
                + numerical_margin,
                np.inf,
            )
        )

        if safe_upper_bound <= validated_threshold:
            certified_interval_count += 1
            return True

        return False

    def find_last_uncertified_interval(
        left_time: float,
        right_time: float,
    ) -> tuple[float, float] | None:
        """Search right-to-left for the latest possible violation."""

        nonlocal subdivision_count

        if interval_is_certified_below(
            left_time,
            right_time,
        ):
            return None

        interval_width = (
            right_time
            - left_time
        )

        if interval_width <= validated_time_tolerance:
            return (
                left_time,
                right_time,
            )

        subdivision_count += 1

        if subdivision_count > maximum_subdivisions:
            raise RuntimeError(
                "The strict settling-time search exceeded "
                "maximum_subdivisions."
            )

        midpoint = 0.5 * (
            left_time
            + right_time
        )

        evaluate_norm(
            midpoint
        )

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

    norm_at_zero = evaluate_norm(
        0.0
    )

    if norm_at_zero <= validated_threshold:
        raise RuntimeError(
            "The state-transition norm at time zero should equal one."
        )

    norm_at_tail = evaluate_norm(
        tail_certification_time
    )

    numerical_threshold_slack = (
        4096.0
        * machine_epsilon
        * max(
            1.0,
            validated_threshold,
            norm_at_tail,
        )
    )

    if (
        norm_at_tail
        > validated_threshold
        + numerical_threshold_slack
    ):
        raise RuntimeError(
            "The exact transition norm exceeds the certified tail "
            "threshold."
        )

    last_interval = find_last_uncertified_interval(
        0.0,
        tail_certification_time,
    )

    if last_interval is None:
        raise RuntimeError(
            "No threshold-crossing interval was found."
        )

    (
        last_interval_start,
        settling_time_upper_bound,
    ) = last_interval

    norm_at_certified_upper = evaluate_norm(
        settling_time_upper_bound
    )

    if (
        norm_at_certified_upper
        > validated_threshold
        + numerical_threshold_slack
    ):
        raise RuntimeError(
            "The final interval upper endpoint is still above the "
            "threshold."
        )

    sorted_samples = tuple(
        sorted(
            norm_cache.items()
        )
    )

    latest_observed_above_time = max(
        time
        for time, value in sorted_samples
        if value > validated_threshold
    )

    crossing_estimate = (
        settling_time_upper_bound
    )

    latest_crossing_bracket: tuple[
        float,
        float,
    ] | None = None

    for (
        left_sample,
        right_sample,
    ) in zip(
        sorted_samples,
        sorted_samples[1:],
    ):
        left_time, left_value = left_sample
        right_time, right_value = right_sample

        if (
            left_value > validated_threshold
            and right_value <= validated_threshold
        ):
            latest_crossing_bracket = (
                left_time,
                right_time,
            )

    if latest_crossing_bracket is not None:
        bracket_left, bracket_right = (
            latest_crossing_bracket
        )

        root_xtol = max(
            np.finfo(np.float64).tiny,
            validated_time_tolerance / 16.0,
        )

        crossing_estimate = float(
            brentq(
                lambda time: (
                    evaluate_norm(time)
                    - validated_threshold
                ),
                bracket_left,
                bracket_right,
                xtol=root_xtol,
                rtol=8.0 * machine_epsilon,
                maxiter=200,
            )
        )

    crossing_residual = abs(
        evaluate_norm(
            crossing_estimate
        )
        - validated_threshold
    )

    return StrictSettlingTimeResult(
        threshold=validated_threshold,
        crossing_estimate=crossing_estimate,
        settling_time_upper_bound=(
            settling_time_upper_bound
        ),
        last_uncertified_interval_start=(
            last_interval_start
        ),
        latest_observed_above_time=(
            latest_observed_above_time
        ),
        tail_certification_time=(
            tail_certification_time
        ),
        norm_at_certified_upper=(
            norm_at_certified_upper
        ),
        tail_bound_at_certification=(
            tail_bound_at_certification
        ),
        crossing_residual=crossing_residual,
        time_tolerance=validated_time_tolerance,
        function_evaluation_count=len(
            norm_cache
        ),
        interval_subdivision_count=(
            subdivision_count
        ),
        certified_interval_count=(
            certified_interval_count
        ),
    )


def evaluate_math_settling_time(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
    threshold: float,
    *,
    time_tolerance: float = 1e-7,
    maximum_subdivisions: int = 200_000,
) -> StrictSettlingTimeResult:
    """Evaluate the strict mathematical settling time of one topology."""

    matrices = build_topology_matrices(
        configuration,
        edges,
        require_root_reachable=True,
    )

    return strict_worst_case_settling_time(
        matrices.grounded_laplacian,
        threshold,
        time_tolerance=time_tolerance,
        maximum_subdivisions=maximum_subdivisions,
    )