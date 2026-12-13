"""Exact graph-class certificate, checked against the frozen numeric evaluator.

If every follower has a unit root input and the follower subgraph is balanced,
Lg=I+Lf, sym(Lf) is positive semidefinite, and Lg*1=1. Upper and lower bounds
give ||exp(-Lg*t)||2=exp(-t), T_eps=log(1/eps), Jwc=1/2. No surrogate label
is used. All other graphs fall back to the historical strict evaluator.
"""

from __future__ import annotations

from math import log, nextafter

import numpy as np

from ooda_topology.cross_scale.strict_core_evaluator import (
    CoreObjectiveRecord,
    evaluate_core_objectives,
    grounded_laplacian_from_core,
    single_edge_survive_count,
)
from ooda_topology.search.eight_node_objective_reveal import energy_from_matrix


VERSION = "balanced-root-star-exact-certificate-1.0.0"


def has_balanced_root_star_certificate(code: int, follower_count: int) -> bool:
    """Integer-valued row/column sums certify unit root inputs and balance."""
    matrix = grounded_laplacian_from_core(code, follower_count)
    ones = np.ones(follower_count)
    return bool(np.array_equal(matrix @ ones, ones) and np.array_equal(matrix.T @ ones, ones))


def evaluate_certified_or_strict(
    candidate_id: str, code: int, follower_count: int
) -> tuple[CoreObjectiveRecord, str]:
    """Uniform evaluator for every competitor; a certificate is charged once."""
    if not has_balanced_root_star_certificate(code, follower_count):
        return evaluate_core_objectives(candidate_id, code, follower_count), "frozen_numeric"
    matrix = grounded_laplacian_from_core(code, follower_count)
    energy, minimum, residual = energy_from_matrix(matrix)
    if abs(energy - 0.5) > 1e-10 or residual > 1e-10:
        raise RuntimeError("Balanced graph certificate failed the Lyapunov numerical check")
    crossing = log(50.0)
    lower = nextafter(crossing, -float("inf"))
    upper = nextafter(crossing, float("inf"))
    return CoreObjectiveRecord(
        candidate_id=candidate_id, code=code, follower_count=follower_count,
        edge_count=code.bit_count(),
        survive_count=single_edge_survive_count(code, follower_count),
        settling_time=upper, crossing_estimate=crossing,
        settling_interval_width=upper - lower,
        settling_function_evaluations=0, energy=energy,
        lyapunov_min_eigenvalue=minimum, lyapunov_residual_relative=residual,
    ), VERSION


__all__ = ["VERSION", "evaluate_certified_or_strict", "has_balanced_root_star_certificate"]
