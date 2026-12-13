"""Scale-generic strict evaluator for root-incoming-free performance cores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from ooda_topology.metrics import FORMAL_SETTLING_TIME_TOLERANCE
from ooda_topology.search.eight_node_objective_reveal import (
    _strict_settling_with_escalating_subdivision_budget,
    energy_from_matrix,
)
from ooda_topology.search.performance_core_factorization import (
    is_root_reachable_core,
    universal_core_edges,
)


STRICT_CORE_EVALUATOR_VERSION: Final[str] = "strict-core-evaluator-1.0.0"


@dataclass(frozen=True, slots=True)
class CoreObjectiveRecord:
    """Three formal objectives plus frozen numerical certificates."""

    candidate_id: str
    code: int
    follower_count: int
    edge_count: int
    survive_count: int
    settling_time: float
    crossing_estimate: float
    settling_interval_width: float
    settling_function_evaluations: int
    energy: float
    lyapunov_min_eigenvalue: float
    lyapunov_residual_relative: float

    @property
    def retention(self) -> float:
        return self.survive_count / self.edge_count


def _validate_core(code: int, follower_count: int) -> int:
    catalogue_size = len(universal_core_edges(follower_count))
    value = int(code)
    if value <= 0 or value >> catalogue_size:
        raise ValueError("Core code is empty or exceeds the universal catalogue.")
    if not is_root_reachable_core(value, follower_count):
        raise ValueError("Performance core must be root reachable.")
    return value


def grounded_laplacian_from_core(code: int, follower_count: int) -> np.ndarray:
    """Construct ``L_g`` under the receiver-row/sender-column convention."""

    value = _validate_core(code, follower_count)
    matrix = np.zeros((follower_count, follower_count), dtype=np.float64)
    catalogue = universal_core_edges(follower_count)
    while value:
        edge_bit = value & -value
        source, target = catalogue[edge_bit.bit_length() - 1]
        target_index = target - 1
        matrix[target_index, target_index] += 1.0
        if source != 0:
            matrix[target_index, source - 1] -= 1.0
        value ^= edge_bit
    return matrix


def single_edge_survive_count(code: int, follower_count: int) -> int:
    """Count core-edge deletions that preserve exact root reachability."""

    value = _validate_core(code, follower_count)
    remaining = value
    survive = 0
    while remaining:
        edge_bit = remaining & -remaining
        if is_root_reachable_core(value ^ edge_bit, follower_count):
            survive += 1
        remaining ^= edge_bit
    return survive


def evaluate_core_objectives(
    candidate_id: str,
    code: int,
    follower_count: int,
) -> CoreObjectiveRecord:
    """Evaluate exact R1 and frozen strict ``T_0.02^math``/``J_wc``."""

    value = _validate_core(code, follower_count)
    matrix = grounded_laplacian_from_core(value, follower_count)
    energy, lyapunov_minimum, lyapunov_residual = energy_from_matrix(matrix)
    settling = _strict_settling_with_escalating_subdivision_budget(matrix)
    interval_width = float(
        settling.settling_time_upper_bound
        - settling.last_uncertified_interval_start
    )
    allowed_width = FORMAL_SETTLING_TIME_TOLERANCE * (1.0 + 1e-9)
    if interval_width > allowed_width:
        raise RuntimeError("Strict settling interval exceeds frozen tolerance.")
    return CoreObjectiveRecord(
        candidate_id=str(candidate_id),
        code=value,
        follower_count=follower_count,
        edge_count=value.bit_count(),
        survive_count=single_edge_survive_count(value, follower_count),
        settling_time=float(settling.settling_time_upper_bound),
        crossing_estimate=float(settling.crossing_estimate),
        settling_interval_width=interval_width,
        settling_function_evaluations=int(settling.function_evaluation_count),
        energy=energy,
        lyapunov_min_eigenvalue=lyapunov_minimum,
        lyapunov_residual_relative=lyapunov_residual,
    )


__all__ = [
    "STRICT_CORE_EVALUATOR_VERSION",
    "CoreObjectiveRecord",
    "evaluate_core_objectives",
    "grounded_laplacian_from_core",
    "single_edge_survive_count",
]
