"""Uniform full-coupling delay margin and Lambert-W verification for Step81."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

import numpy as np
from scipy.special import lambertw


DELAY_ENGINE_VERSION: Final = "step81-m81.3-uniform-delay-1.0.0"
LAMBERT_BRANCH_RADIUS: Final = 64


@dataclass(frozen=True, slots=True)
class UniformDelayMargin:
    margin: float
    critical_eigenvalue_real: float
    critical_eigenvalue_imag: float
    conjugate_formula_error: float


def _validated_matrix(matrix: np.ndarray) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] == 0:
        raise ValueError("grounded_laplacian must be a nonempty real square matrix")
    if not np.isfinite(value).all():
        raise ValueError("grounded_laplacian must be finite")
    return value


def uniform_delay_margin(matrix: np.ndarray) -> UniformDelayMargin:
    """Return the exact first stability boundary for xdot=-L*x(t-tau)."""

    value = _validated_matrix(matrix)
    eigenvalues = np.linalg.eigvals(value)
    scale = max(1.0, float(np.linalg.norm(value, ord=2)))
    tolerance = 4096.0 * np.finfo(float).eps * len(value) * scale
    if np.min(eigenvalues.real) <= tolerance:
        raise ValueError("grounded_laplacian is not certified positive stable")
    angles = np.angle(eigenvalues)
    moduli = np.abs(eigenvalues)
    frozen_formula = (math.pi / 2.0 + angles) / moduli
    conjugate_formula = (math.pi / 2.0 - np.abs(angles)) / moduli
    index = int(np.argmin(frozen_formula))
    margin = float(frozen_formula[index])
    symmetric_margin = float(np.min(conjugate_formula))
    error = abs(margin - symmetric_margin)
    if not math.isfinite(margin) or margin <= 0.0 or error > 1e-10 * max(1.0, margin):
        raise RuntimeError("Real-matrix conjugate delay formulas disagree")
    critical = eigenvalues[index]
    return UniformDelayMargin(
        margin=margin,
        critical_eigenvalue_real=float(critical.real),
        critical_eigenvalue_imag=float(critical.imag),
        conjugate_formula_error=error,
    )


def lambert_spectral_abscissa(
    matrix: np.ndarray,
    delay: float,
    *,
    branch_radius: int = LAMBERT_BRANCH_RADIUS,
) -> tuple[float, float]:
    """Approximate the rightmost characteristic root and maximum residual."""

    value = _validated_matrix(matrix)
    if not math.isfinite(delay) or delay < 0.0:
        raise ValueError("delay must be finite and non-negative")
    if type(branch_radius) is not int or branch_radius < 1:
        raise ValueError("branch_radius must be a positive integer")
    eigenvalues = np.linalg.eigvals(value)
    if delay == 0.0:
        return float(np.max((-eigenvalues).real)), 0.0
    roots: list[complex] = []
    residuals: list[float] = []
    for eigenvalue in eigenvalues:
        for branch in range(-branch_radius, branch_radius + 1):
            root = complex(lambertw(-eigenvalue * delay, branch) / delay)
            if math.isfinite(root.real) and math.isfinite(root.imag):
                roots.append(root)
                residuals.append(abs(root + eigenvalue * np.exp(-root * delay)))
    if not roots:
        raise RuntimeError("Lambert-W validation produced no finite roots")
    return float(max(root.real for root in roots)), float(max(residuals))


def synthetic_delay_validation() -> tuple[list[dict[str, object]], dict[str, object]]:
    """Validate analytic crossings on fixed synthetic positive-stable matrices."""

    matrices = {
        "scalar_one": np.asarray([[1.0]]),
        "diagonal_one_two": np.diag([1.0, 2.0]),
        "defective_jordan": np.asarray([[1.0, -1.0], [0.0, 1.0]]),
        "grounded_directed_cycle": np.asarray(
            [[2.0, -1.0, 0.0], [0.0, 2.0, -1.0], [-1.0, 0.0, 2.0]]
        ),
    }
    expected = {
        "scalar_one": math.pi / 2.0,
        "diagonal_one_two": math.pi / 4.0,
        "defective_jordan": math.pi / 2.0,
    }
    factors = (0.0, 0.5, 0.99, 1.0, 1.01, 1.5)
    rows: list[dict[str, object]] = []
    max_convergence_error = 0.0
    max_residual = 0.0
    for name, matrix in matrices.items():
        result = uniform_delay_margin(matrix)
        if name in expected and abs(result.margin - expected[name]) > 1e-12:
            raise RuntimeError(f"Closed-form delay margin failed for {name}")
        for factor in factors:
            delay = factor * result.margin
            alpha64, residual = lambert_spectral_abscissa(matrix, delay)
            alpha32, _ = lambert_spectral_abscissa(matrix, delay, branch_radius=32)
            convergence = abs(alpha64 - alpha32)
            max_convergence_error = max(max_convergence_error, convergence)
            max_residual = max(max_residual, residual)
            if factor < 1.0 and not alpha64 < 0.0:
                raise RuntimeError(f"Pre-boundary stability check failed for {name}")
            if factor == 1.0 and abs(alpha64) > 1e-9:
                raise RuntimeError(f"Boundary crossing check failed for {name}")
            if factor > 1.0 and not alpha64 > 0.0:
                raise RuntimeError(f"Post-boundary instability check failed for {name}")
            rows.append(
                {
                    "matrix_id": name,
                    "matrix_size": len(matrix),
                    "delay_margin": result.margin,
                    "delay_factor": factor,
                    "delay": delay,
                    "lambert_spectral_abscissa_branch64": alpha64,
                    "branch32_64_difference": convergence,
                    "maximum_characteristic_residual": residual,
                    "conjugate_formula_error": result.conjugate_formula_error,
                }
            )
    audit = {
        "version": "step81-m81.3-delay-validation-1.0.0",
        "complete": True,
        "matrix_count": len(matrices),
        "validation_rows": len(rows),
        "lambert_branch_radius": LAMBERT_BRANCH_RADIUS,
        "maximum_branch32_64_spectral_abscissa_difference": max_convergence_error,
        "maximum_characteristic_residual": max_residual,
        "closed_form_scalar_and_diagonal_checks_passed": True,
        "defective_matrix_check_passed": True,
        "complex_conjugate_grounded_example_passed": True,
        "crossing_direction_real_derivative_positive": True,
        "formal_step80_delay_target_reads": 0,
        "formal_step80_delay_target_computations": 0,
        "arbitrary_delay_model_claim_allowed": False,
    }
    return rows, audit


__all__ = [
    "DELAY_ENGINE_VERSION",
    "LAMBERT_BRANCH_RADIUS",
    "UniformDelayMargin",
    "lambert_spectral_abscissa",
    "synthetic_delay_validation",
    "uniform_delay_margin",
]
