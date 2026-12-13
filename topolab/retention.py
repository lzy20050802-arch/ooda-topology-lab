"""Certified edit-budget versus single-failure retention for a fixed scenario.

A reachable graph has at most one incoming bridge per non-root vertex.
A degree bound often closes with a constructive witness. For harder instances
a binary cut model handles cycles and collective bottlenecks. No T or J calls.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

from .common import check_int
from .cuts import minimum_repair


def _bridges(nodes, edges, root):
    """Map each critical head v to its sole reachable predecessor and reachable set in G-v."""
    pred = {v: set() for v in nodes}
    adj = {v: [] for v in nodes}
    for u, v in edges:
        pred[v].add(u)
        adj[u].append(v)
    critical = {}
    for v in nodes:
        if v == root:
            continue
        reached = {root}
        todo = [root]
        for x in todo:
            for y in adj[x]:
                if y != v and y not in reached:
                    reached.add(y)
                    todo.append(y)
        sources = pred[v] & reached
        if not sources:
            raise ValueError("Expected a reachable graph")
        if len(sources) == 1:
            critical[v] = (next(iter(sources)), reached)
    return critical


def _add_one(critical, remaining, root):
    """Prefer a short alternate entry to a critical head available without it."""
    useful = [(u, v) for u, v in remaining if v in critical and u in critical[v][1]]
    return min(useful or remaining, key=lambda e: (e[0] != root, e))


def _optimize(nodes, root, work, legal, additions, degree_lower):
    """Minimize the number of incoming bridges with exactly 'additions' new arcs.

    For C not containing root and v in C, require at least two units of
    entrance into C. Arcs entering at v contribute 1, other entries contribute
    2. The binary b[v] grants an exception of one unit. Separate violated
    inequalities on integer solutions, retaining the best prior witness if
    a deterministic work limit is hit.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    heads = [v for v in nodes if v != root]
    arcs = sorted(legal - work)
    n = len(arcs)
    b = {v: n + i for i, v in enumerate(heads)}
    size = n + len(heads)
    constraints = []

    def add_cut(cut, v):
        def weight(u, w):
            return (1 if w == v else 2) if w in cut and u not in cut else 0

        fixed = sum(weight(*e) for e in work)
        row = {i: weight(*e) for i, e in enumerate(arcs) if weight(*e)}
        row[b[v]] = 1
        constraints.append((row, 2 - fixed, np.inf))

    constraints.append((dict.fromkeys(range(n), 1), additions, additions))
    constraints.append((dict.fromkeys(b.values(), 1), degree_lower, np.inf))
    for v in heads:
        add_cut({v}, v)
    # Secondary objective favours direct arcs without trading a single bridge.
    cost = [int(u != root) for u, _ in arcs] + [n + 1] * len(heads)
    for iteration in range(1, 65):
        rr, cc, data, lo, hi = [], [], [], [], []
        for index, (row, low, high) in enumerate(constraints):
            rr.extend([index] * len(row))
            cc.extend(row.keys())
            data.extend(row.values())
            lo.append(low)
            hi.append(high)
        matrix = coo_matrix((data, (rr, cc)), shape=(len(lo), size)).tocsc()
        result = milp(
            cost,
            integrality=np.ones(size),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, lo, hi),
            options={"mip_rel_gap": 0, "node_limit": 5000},
        )
        if result.status == 1:
            break
        if not result.success:
            raise RuntimeError("Budget model failed: " + str(result.message))
        selected = {e for i, e in enumerate(arcs) if result.x[i] > 0.5}
        if len(selected) != additions:
            raise RuntimeError("Non-integral budget solution")
        active = selected | work
        reached = {root}
        while True:
            before = len(reached)
            reached.update(v for u, v in active if u in reached)
            if before == len(reached):
                break
        if len(reached) < len(nodes):
            cut = set(nodes) - reached
            for v in sorted(cut):
                add_cut(cut, v)
            continue
        missing = {
            v: set(nodes) - seen
            for v, (_, seen) in _bridges(nodes, active, root).items()
            if result.x[b[v]] < 0.5
        }
        if not missing:
            return active, iteration
        for v, cut in missing.items():
            add_cut(cut, v)
    return None, iteration


def _root_curve(scenario, root, limit):
    plan = minimum_repair(scenario, root)
    nodes = scenario.surviving_nodes
    legal = {e for e in scenario.available_edges if e[1] != root}
    work = {e for e in scenario.working_edges if e[1] != root}
    forced = len(scenario.working_edges) - len(work)
    degree = Counter(v for _, v in work)
    zero = len(nodes) - 1 - len(degree)
    single = sum(d == 1 for d in degree.values())
    permanent = _bridges(nodes, legal, root)
    active = set(plan.candidate.reconstructed_edges)
    critical = _bridges(nodes, active, root)
    rows = []
    for budget in range(plan.candidate.reconstruction_cost, limit + 1):
        additions = min(budget - forced, len(legal - work))
        if len(active) < len(work) + additions and critical:
            active.add(_add_one(critical, legal - active, root))
            critical = _bridges(nodes, active, root)
        # First give each zero-indegree vertex one entry. Every subsequent
        # arc can raise at most one more indegree above one.
        lower = max(len(permanent), single + 2 * zero - additions)
        rounds = 0
        solver = "degree"
        if len(critical) > lower:
            exact, rounds = _optimize(nodes, root, work, legal, additions, lower)
            if exact is None:
                solver = "open"
            else:
                active = exact
                critical = _bridges(nodes, active, root)
                solver = "cuts" if len(critical) > lower else "degree"
        m = len(active)
        if len(critical) < lower:
            raise RuntimeError("Witness contradicts degree bound")
        rows.append(
            dict(
                budget=budget,
                cost=len(active - work) + forced,
                add=sorted(map(list, active - work)),
                m=m,
                safe=m - len(critical),
                bridges=sorted([u, v] for v, (u, _) in critical.items()),
                lower_bridges=lower,
                method=solver,
                rounds=rounds,
            )
        )
        if not critical or active == legal:
            break
    return dict(
        root=root,
        minimum=plan.proof(),
        unavoidable=sorted([u, v] for v, (u, _) in permanent.items()),
        points=rows,
    )


def tradeoff(scenario, *, max_cost=16):
    """Best R1 at each edit budget, including a witness and optimality status."""
    check_int(max_cost, 0, 96, "max_cost")
    check_int(len(scenario.surviving_nodes), 0, 32, "surviving nodes")
    roots = [
        _root_curve(scenario, root, max_cost)
        for root in scenario.viable_root_candidates
    ]
    frontier = []
    for budget in range(max_cost + 1):
        options = []
        ceiling = Fraction(0)
        for curve in roots:
            points = curve["points"]
            if not points or points[0]["budget"] > budget:
                continue
            i = min(len(points) - 1, budget - points[0]["budget"])
            point = points[i]
            best = Fraction(point["safe"], point["m"])
            upper = (
                best
                if point["method"] != "open"
                else Fraction(point["m"] - point["lower_bridges"], point["m"])
            )
            ceiling = max(upper, ceiling)
            options.append((best, -point["cost"], curve["root"], i))
        if not options:
            continue
        best, negative_cost, root, index = min(
            options, key=lambda p: (-p[0], -p[1], p[2])
        )
        frontier.append(
            dict(
                budget=budget,
                cost=-negative_cost,
                root=root,
                index=index,
                R1=float(best),
                upper=float(ceiling),
                exact=best == ceiling,
            )
        )
    return dict(
        scenario_id=scenario.scenario_id,
        status=scenario.status.value,
        max_cost=max_cost,
        working_edges=list(map(list, scenario.working_edges)),
        roots=roots,
        frontier=frontier,
    )
