"""Task-aware edit minimization in a class with a two-dimensional norm bound.

All directly addressed followers form a balanced subgraph. One receiver may
lack a direct root arc; it then becomes a sink with at least p distinct parents
among those directly addressed. No strict objective values are queried during
construction. See docs/Recovery.md.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ooda_topology.reconfiguration.protocol import FaultScenario, build_candidate
from .common import TASKS

# Bound the size of the optional integer program. The cut algorithm still runs
# on the full supported domain, including cases with several missing root arcs.
MAX_VARIABLES = 640


def task_candidate(s: FaultScenario, root: str, task: str):
    """Return a change-minimizing class member or None if the branch is skipped."""
    if task not in TASKS or root not in s.viable_root_candidates:
        raise ValueError("Unknown task or ineligible root")
    allowed = set(s.available_edges)
    work = set(s.working_edges)
    direct = tuple(v for v in s.surviving_nodes if (root, v) in allowed)
    missing = set(s.surviving_nodes) - {root} - set(direct)
    if len(missing) > 1:
        return None
    star = {(root, v) for v in direct}
    # By the prefix balance argument any internal arc must stay in one layer.
    internal = sorted(
        (u, v) for u, v in allowed if u in direct and v in direct and u[:3] == v[:3]
    )
    bypass = sorted((u, v) for u, v in allowed if u in direct and v in missing)
    parents = (3 if task == "fast_low_error" else 2) if missing else 0
    if len(bypass) < parents:
        return None
    arcs = internal + bypass
    count = len(arcs)
    variables = count + len(direct)
    if variables > MAX_VARIABLES:
        return None
    # Integer lexicographic objective: one edit outweighs the whole secondary
    # range. Among equal edit counts select a smaller number of arcs.
    objective = [(1 if edge not in work else -1) * (count + 1) + 1 for edge in arcs] + [
        0
    ] * len(direct)
    rr, cc, vv, lower, upper = [], [], [], [], []

    def constrain(coefficients, lo, hi):
        for i, x in coefficients:
            rr.append(len(lower))
            cc.append(i)
            vv.append(x)
        lower.append(lo)
        upper.append(hi)

    for j, v in enumerate(direct):
        incoming = [i for i, e in enumerate(internal) if e[1] == v]
        outgoing = [i for i, e in enumerate(internal) if e[0] == v]
        constrain([(i, 1) for i in incoming] + [(i, -1) for i in outgoing], 0, 0)
        # y_v = 1 iff at least one internal arc enters v.
        constrain([(i, 1) for i in incoming] + [(count + j, -1)], 0, np.inf)
        constrain(
            [(i, 1) for i in incoming] + [(count + j, -len(incoming))], -np.inf, 0
        )
    if missing:
        constrain([(i, 1) for i in range(len(internal), count)], parents, np.inf)
    # R1 = (selected arcs + covered direct followers) / (selected arcs + direct).
    ratio = Fraction(*TASKS[task]["minimum_r1"])
    a, b = ratio.numerator, ratio.denominator
    constrain(
        [(i, b - a if i < count else b) for i in range(variables)],
        a * len(direct),
        np.inf,
    )
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), variables)).tocsc()
    result = milp(
        objective,
        integrality=np.ones(variables),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"mip_rel_gap": 0.0, "node_limit": 10000},
    )
    if result.status in (1, 2):
        return None
    if not result.success:
        raise RuntimeError("Integer flow solver failed: " + str(result.message))
    selected = {e for i, e in enumerate(arcs) if result.x[i] > 0.5}
    active = len({v for u, v in selected if v in direct})
    if (
        Fraction(len(selected) + active, len(star) + len(selected)) < ratio
        or sum(v in missing for _, v in selected) < parents
        or any(
            sum(t == v for _, t in selected)
            != sum(u == v and t in direct for u, t in selected)
            for v in direct
        )
    ):
        raise RuntimeError(
            "Integer solution did not satisfy the structural certificate"
        )
    return build_candidate(s, root, star | selected)
