"""State-transition norms and certified Lyapunov tail bounds."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov, svdvals

from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    build_topology_matrices,
)


TRANSITION_POLICY_VERSION: Final[str] = "transition-1.0.1"
_TAIL_TIME_SAFETY_ITERATIONS: Final[int] = 32


@dataclass(frozen=True, slots=True)
class LyapunovTailBound:
    """Certified Euclidean-norm bound for exp(-L_g t)."""

    lyapunov_min_eigenvalue: float
    lyapunov_max_eigenvalue: float
    prefactor: float
    exponential_rate: float
    lyapunov_residual_relative: float

    def __post_init__(self) -> None:
        """Reject invalid bound parameters."""

        numeric_fields = {
            "lyapunov_min_eigenvalue": (
                self.lyapunov_min_eigenvalue
            ),
            "lyapunov_max_eigenvalue": (
                self.lyapunov_max_eigenvalue
            ),
            "prefactor": self.prefactor,
            "exponential_rate": self.exponential_rate,
            "lyapunov_residual_relative": (
                self.lyapunov_residual_relative
            ),
        }

        for field_name, value in numeric_fields.items():
            if not np.isfinite(value):
                raise ValueError(
                    f"{field_name} must be finite."
                )

        if self.lyapunov_min_eigenvalue <= 0.0:
            raise ValueError(
                "lyapunov_min_eigenvalue must be positive."
            )

        if (
            self.lyapunov_max_eigenvalue
            < self.lyapunov_min_eigenvalue
        ):
            raise ValueError(
                "lyapunov_max_eigenvalue cannot be smaller than "
                "lyapunov_min_eigenvalue."
            )

        if self.prefactor < 1.0:
            raise ValueError(
                "The Lyapunov tail-bound prefactor must be at least one."
            )

        if self.exponential_rate <= 0.0:
            raise ValueError(
                "The exponential decay rate must be positive."
            )

        if self.lyapunov_residual_relative < 0.0:
            raise ValueError(
                "The Lyapunov residual cannot be negative."
            )

    def evaluate(self, time: float) -> float:
        """Evaluate the certified upper bound at one non-negative time."""

        validated_time = _validate_time(time)

        return float(
            self.prefactor
            * np.exp(
                -self.exponential_rate
                * validated_time
            )
        )

    def threshold_time(self, threshold: float) -> float:
        """Return a numerically safe certified tail time.

        The mathematically exact crossing time is computed in logarithmic
        form. A small adaptive safety margin is then added and checked against
        ``evaluate``. This avoids a round-off failure where the returned bound
        can be a few floating-point units above the requested threshold.
        """

        validated_threshold = _validate_threshold(
            threshold
        )

        if self.prefactor <= validated_threshold:
            return 0.0

        log_prefactor = float(
            np.log(self.prefactor)
        )
        log_threshold = float(
            np.log(validated_threshold)
        )

        logarithmic_gap = (
            log_prefactor
            - log_threshold
        )

        raw_time = float(
            logarithmic_gap
            / self.exponential_rate
        )

        machine_epsilon = np.finfo(
            np.float64
        ).eps

        safety_log_margin = (
            64.0
            * machine_epsilon
            * max(
                1.0,
                abs(log_prefactor),
                abs(log_threshold),
                abs(logarithmic_gap),
                abs(
                    self.exponential_rate
                    * raw_time
                ),
            )
        )

        for _ in range(
            _TAIL_TIME_SAFETY_ITERATIONS
        ):
            candidate_time = float(
                np.nextafter(
                    max(
                        0.0,
                        (
                            logarithmic_gap
                            + safety_log_margin
                        )
                        / self.exponential_rate,
                    ),
                    np.inf,
                )
            )

            if (
                self.evaluate(candidate_time)
                <= validated_threshold
            ):
                return candidate_time

            safety_log_margin *= 2.0

        raise RuntimeError(
            "Unable to construct a numerically certified tail time."
        )


@dataclass(frozen=True, slots=True)
class TransitionNormResult:
    """State-transition norm information at one time."""

    time: float
    worst_case_norm: float
    basis_response_norms: tuple[float, ...]
    tail_upper_bound: float

    def __post_init__(self) -> None:
        """Reject inconsistent transition results."""

        if not np.isfinite(self.time) or self.time < 0.0:
            raise ValueError(
                "time must be finite and non-negative."
            )

        if (
            not np.isfinite(self.worst_case_norm)
            or self.worst_case_norm < 0.0
        ):
            raise ValueError(
                "worst_case_norm must be finite and non-negative."
            )

        if not self.basis_response_norms:
            raise ValueError(
                "basis_response_norms cannot be empty."
            )

        if any(
            not np.isfinite(value) or value < 0.0
            for value in self.basis_response_norms
        ):
            raise ValueError(
                "Every basis-response norm must be finite and "
                "non-negative."
            )

        if (
            not np.isfinite(self.tail_upper_bound)
            or self.tail_upper_bound < 0.0
        ):
            raise ValueError(
                "tail_upper_bound must be finite and non-negative."
            )

        numerical_slack = (
            256.0
            * np.finfo(np.float64).eps
            * max(
                1.0,
                self.worst_case_norm,
                self.tail_upper_bound,
            )
        )

        if (
            self.worst_case_norm
            > self.tail_upper_bound
            + numerical_slack
        ):
            raise ValueError(
                "The certified tail bound is smaller than the computed "
                "state-transition norm."
            )

        if (
            max(self.basis_response_norms)
            > self.worst_case_norm
            + numerical_slack
        ):
            raise ValueError(
                "A basis response cannot exceed the operator norm."
            )


def _validate_time(time: float) -> float:
    """Validate and normalize one time value."""

    if isinstance(time, bool):
        raise ValueError(
            "time must be a real non-negative number."
        )

    try:
        validated_time = float(time)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "time must be a real non-negative number."
        ) from error

    if (
        not np.isfinite(validated_time)
        or validated_time < 0.0
    ):
        raise ValueError(
            "time must be finite and non-negative."
        )

    return validated_time


def _validate_threshold(threshold: float) -> float:
    """Validate a convergence threshold."""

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


def state_transition_matrix(
    grounded_laplacian: np.ndarray,
    time: float,
) -> np.ndarray:
    """Return exp(-L_g t) for a square grounded Laplacian."""

    validated_time = _validate_time(time)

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

    transition_matrix = np.asarray(
        expm(
            -matrix
            * validated_time
        ),
        dtype=np.float64,
    )

    if not np.isfinite(transition_matrix).all():
        raise ValueError(
            "The state-transition matrix contains non-finite values."
        )

    transition_matrix.setflags(
        write=False
    )

    return transition_matrix


def state_transition_worst_case_norm(
    grounded_laplacian: np.ndarray,
    time: float,
) -> float:
    """Return sigma_max(exp(-L_g t))."""

    transition_matrix = state_transition_matrix(
        grounded_laplacian,
        time,
    )

    singular_values = svdvals(
        transition_matrix
    )

    return float(
        singular_values[0]
    )


def state_transition_basis_norms(
    grounded_laplacian: np.ndarray,
    time: float,
) -> tuple[float, ...]:
    """Return ||exp(-L_g t)e_k||_2 for every standard basis vector."""

    transition_matrix = state_transition_matrix(
        grounded_laplacian,
        time,
    )

    column_norms = np.linalg.norm(
        transition_matrix,
        axis=0,
        ord=2,
    )

    return tuple(
        float(value)
        for value in column_norms
    )


def build_lyapunov_tail_bound(
    grounded_laplacian: np.ndarray,
) -> LyapunovTailBound:
    """Construct a certified upper bound for the transition norm.

    For P satisfying

        L_g.T P + P L_g = I,

    the bound is

        ||exp(-L_g t)||_2
        <= sqrt(lambda_max(P) / lambda_min(P))
           exp(-t / (2 lambda_max(P))).
    """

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

    matrix_size = matrix.shape[0]

    identity_matrix = np.eye(
        matrix_size,
        dtype=np.float64,
    )

    lyapunov_solution_raw = solve_continuous_lyapunov(
        matrix.T,
        identity_matrix,
    )

    lyapunov_solution = 0.5 * (
        lyapunov_solution_raw
        + lyapunov_solution_raw.T
    )

    if not np.isfinite(
        lyapunov_solution
    ).all():
        raise ValueError(
            "The Lyapunov solution contains non-finite values."
        )

    eigenvalues = np.linalg.eigvalsh(
        lyapunov_solution
    )

    minimum_eigenvalue = float(
        eigenvalues[0]
    )

    maximum_eigenvalue = float(
        eigenvalues[-1]
    )

    matrix_norm = float(
        np.linalg.norm(
            lyapunov_solution,
            ord=2,
        )
    )

    positive_tolerance = (
        4096.0
        * np.finfo(np.float64).eps
        * matrix_size
        * max(1.0, matrix_norm)
    )

    if minimum_eigenvalue <= positive_tolerance:
        raise ValueError(
            "The Lyapunov matrix is not numerically positive definite."
        )

    left_term = (
        matrix.T
        @ lyapunov_solution
    )

    right_term = (
        lyapunov_solution
        @ matrix
    )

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

    residual_relative = (
        residual_norm
        / residual_scale
    )

    condition_number = (
        maximum_eigenvalue
        / minimum_eigenvalue
    )

    prefactor = float(
        np.sqrt(
            condition_number
        )
    )

    exponential_rate = float(
        1.0
        / (
            2.0
            * maximum_eigenvalue
        )
    )

    return LyapunovTailBound(
        lyapunov_min_eigenvalue=minimum_eigenvalue,
        lyapunov_max_eigenvalue=maximum_eigenvalue,
        prefactor=prefactor,
        exponential_rate=exponential_rate,
        lyapunov_residual_relative=residual_relative,
    )


def evaluate_transition_norm(
    configuration: OODAConfiguration,
    edges: Iterable[Edge],
    time: float,
) -> TransitionNormResult:
    """Evaluate exact transition norms and the certified tail bound."""

    matrices = build_topology_matrices(
        configuration,
        edges,
        require_root_reachable=True,
    )

    grounded_laplacian = np.asarray(
        matrices.grounded_laplacian,
        dtype=np.float64,
    )

    validated_time = _validate_time(
        time
    )

    worst_case_norm = state_transition_worst_case_norm(
        grounded_laplacian,
        validated_time,
    )

    basis_response_norms = state_transition_basis_norms(
        grounded_laplacian,
        validated_time,
    )

    tail_bound = build_lyapunov_tail_bound(
        grounded_laplacian
    )

    return TransitionNormResult(
        time=validated_time,
        worst_case_norm=worst_case_norm,
        basis_response_norms=basis_response_norms,
        tail_upper_bound=tail_bound.evaluate(
            validated_time
        ),
    )
