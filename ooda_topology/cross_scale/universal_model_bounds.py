"""Certified objective bounds for the project's fixed unit-weight leader model."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import log


@dataclass(frozen=True, slots=True)
class ModelObjectiveBounds:
    r1_upper: Fraction
    settling_time_lower: float
    error_energy_lower: float
    follower_count: int
    edge_count: int


def universal_model_bounds(node_count: int, edge_count: int) -> ModelObjectiveBounds:
    """Return valid bounds, not a claim that one legal graph attains them all.

    Requires simple directed unit edges, one fixed root, root reachability,
    follower dynamics ``dot e = -L_g e``, and one possible root-to-follower
    edge per follower. Role legality may make the bounds unattainable.
    """
    if (type(node_count) is not int or node_count < 2
            or type(edge_count) is not int or edge_count < node_count - 1):
        raise ValueError("Root-reachable simple graph requires n>=2 and m>=n-1")
    followers = node_count - 1
    surplus = edge_count - followers
    return ModelObjectiveBounds(
        r1_upper=min(Fraction(1), Fraction(2 * surplus, edge_count)),
        settling_time_lower=log(50),
        error_energy_lower=.5,
        follower_count=followers,
        edge_count=edge_count,
    )


__all__ = ["ModelObjectiveBounds", "universal_model_bounds"]
