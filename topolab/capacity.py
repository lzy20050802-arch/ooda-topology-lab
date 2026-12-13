"""Inverse design: feasible edge budgets for K distinct balanced families.

Within a role, coefficients are indexed by the number of internal arcs and
covered receivers. Pair-cut ranking affects the order, not task capacity.
Both the CLI and offline calculator use the same six small layer factors.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import log

from .common import TASKS, check_int, configuration, profile
from .families import LIMIT, catalogue


@lru_cache(maxsize=LIMIT + 1)
def factor(size):
    """Return (arcs, support, classes, labelled graphs) for one layer."""
    table = defaultdict(lambda: [0, 0])
    for (k, c, _), representatives in catalogue(size).items():
        table[k, c][0] += len(representatives)
        table[k, c][1] += sum(n for _, n in representatives)
    return tuple((k, c, *values) for (k, c), values in sorted(table.items()))


@lru_cache(maxsize=128)
def _product(sizes):
    table = {(0, 0): (1, 1)}
    for size in sizes:
        updated = defaultdict(lambda: [0, 0])
        for (i, u), (a, b) in table.items():
            for j, v, c, d in factor(size):
                updated[i + j, u + v][0] += a * c
                updated[i + j, u + v][1] += b * d
        table = updated
    return table


def capacity(roles, *, task="fast_low_error", target=4):
    """Return all edge budgets in the structural domain, including holes."""
    config = configuration(roles)
    check_int(target, 1, 64, "target")
    profile(task)
    sizes = tuple(sorted((roles[0] - 1, *roles[1:])))
    if sizes[-1] > LIMIT:
        raise ValueError("Each role can contain at most 5 non-root vertices")
    q = config.node_count - 1
    upper = q + sum(s * (s - 1) for s in sizes)
    limits = TASKS[task]
    a, b = limits["minimum_r1"]
    rows = [dict(edges=m, families=0, labels=0) for m in range(q, upper + 1)]
    # All currently supported tasks admit T=ln 50 and J=1/2.

    if log(50) <= limits["maximum_t"] and 0.5 <= limits["maximum_j"]:
        for (k, c), (families, labels) in _product(sizes).items():
            if (k + c) * b >= a * (k + q):
                rows[k]["families"] += families
                rows[k]["labels"] += labels
    feasible = [p["edges"] for p in rows if p["families"] >= target]
    return dict(
        roles=list(roles),
        task=task,
        target=target,
        domain="balanced_broadcast_role_isomorphism",
        budgets=rows,
        feasible=feasible,
        minimum_edges=min(feasible, default=None),
    )
