"""Independent numerical enclosure of the last threshold crossing.

This checker deliberately does not import the original solver. It provides
a lower witness (a measured violation) and an upper witness (a tail argument).
Bounds use double precision rather than interval arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov, svdvals


@dataclass(frozen=True)
class Enclosure:
    lower: float
    upper: float
    original_upper: float
    original_norm: float
    energy_error: float
    tail: str
    intervals: int


def enclose(nodes, edges, root, reported_t, reported_j, *, threshold=0.02):
    """Enclose T and check J directly from edges in independent coordinates."""
    followers = sorted(set(nodes) - {root})
    pos = {v: i for i, v in enumerate(followers)}
    matrix = np.zeros((len(pos), len(pos)))
    for u, v in edges:
        if v == root:
            continue
        i = pos[v]
        matrix[i, i] += 1
        if u != root:
            matrix[i, pos[u]] -= 1
    gram = solve_continuous_lyapunov(matrix.T, np.eye(len(pos)))
    j = float(np.linalg.eigvalsh((gram + gram.T) * 0.5)[-1])
    error = abs(j - reported_j)
    if not np.isfinite(error) or error >= 1e-7:
        raise ValueError("Independent Lyapunov check failed")
    mu = float(np.linalg.eigvalsh((matrix + matrix.T) * 0.5)[0])

    def sample(t):
        f = expm(-matrix * t)
        return f, float(svdvals(f)[0])

    _, observed = sample(reported_t)
    if not np.isfinite(observed) or observed > threshold + 1e-11:
        raise ValueError("Reported T is above threshold")
    step = 2e-7
    left = max(0.0, reported_t - step)
    while sample(left)[1] <= threshold + 1e-12:
        if left == 0.0:
            raise ValueError("No lower violation witness")
        step *= 2
        left = max(0.0, reported_t - step)
    right = reported_t
    while right - left > 2e-7:
        mid = (left + right) * 0.5
        if sample(mid)[1] > threshold + 1e-12:
            left = mid
        else:
            right = mid
    # A strictly positive symmetric part certifies nonincrease for every state.
    if mu > 1e-10:
        return Enclosure(
            left, right + 1e-8, reported_t, observed, error, "contraction", 0
        )

    # It suffices to check [b,2b]. Beyond 2b, use the semigroup property and
    # ||F(b)|| < 1. Piecewise linear interpolation of the MATRIX has operator
    # error <= h^2 sup ||F''||/8. The norm of the interpolant is convex.
    upper = right + 1e-7
    start, g1 = sample(upper)
    _, g2 = sample(2 * upper)
    pending = [(upper, 2 * upper, start, g1, g2)]
    checked = 0
    a2 = matrix @ matrix
    while pending:
        a, b, fa, ga, gb = pending.pop()
        h = b - a
        if max(ga, gb) > threshold + 1e-11 or h < 1e-12 or checked > 20000:
            raise ValueError("Independent tail check failed to close")
        if h * max(0.0, -mu) < 30:
            bound = float(svdvals(a2 @ fa)[0]) * exp(max(0.0, -mu) * h)
            if max(ga, gb) + bound * h * h / 8 + 1e-12 <= threshold:
                checked += 1
                continue
        mid = (a + b) * 0.5
        fm, gm = sample(mid)
        pending.append((mid, b, fm, gm, gb))
        pending.append((a, mid, fa, ga, gm))
    return Enclosure(left, upper, reported_t, observed, error, "semigroup", checked)
