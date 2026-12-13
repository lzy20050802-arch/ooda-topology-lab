"""Spend a small strict-evaluation budget on low-cost high-retention repairs.

The inverse of the grounded Laplacian is the integral of the state transition
matrix. We estimate its norm for many possible edits by rank-one updates.
It guides proposals only. The original evaluator decides all three thresholds.
"""

from __future__ import annotations

import numpy as np

from ooda_topology.reconfiguration.protocol import build_candidate
from .common import TASKS, check_int
from .retention import _bridges, tradeoff
from .recovery import score

METHODS = ("structure", "greedy", "exchange")
NUM, DEN = TASKS["robust"]["minimum_r1"]


def _inverse(ids, edges):
    L = np.zeros((len(ids), len(ids)))
    for u, v in sorted(edges):
        i = ids[v]
        L[i, i] += 1
        if u in ids:
            L[i, ids[u]] -= 1
    return np.linalg.inv(L)


def _proxy(batch):
    """Four power steps from the all-ones vector, monotone in the estimated gain."""
    x = np.ones((*batch.shape[:2], 1))
    for _ in range(4):
        x = batch.transpose(0, 2, 1) @ (batch @ x)
    return np.linalg.norm(x, axis=(1, 2))


def _updated(ids, inv, arcs):
    """Sherman-Morrison for appending each arc independently, in a dense batch."""
    source = np.array([ids.get(u, len(ids)) for u, _ in arcs])
    target = np.array([ids[v] for _, v in arcs])
    rows = inv[target] - np.vstack([inv, np.zeros((1, len(ids)))])[source]
    cols = inv[:, target].T
    denom = 1.0 + rows[np.arange(len(arcs)), target]
    return inv - (cols[:, :, None] * rows[:, None, :]) / denom[:, None, None]


def _choices(remaining, critical, must_improve):
    if not must_improve:
        return sorted(remaining)
    return sorted((u, v) for u, v in remaining if v in critical and u in critical[v][1])


def _greedy(nodes, root, ids, core, available, count, max_bridges):
    active = set(core)
    inv = _inverse(ids, active)
    for step in range(count):
        critical = _bridges(nodes, active, root)
        # Leave one future edit per bridge that still has to be removed.
        must_improve = len(critical) - (count - step - 1) > max_bridges
        moves = _choices(available - active, critical, must_improve)
        if not moves:
            return None
        updates = _updated(ids, inv, moves)
        i = np.argmin(_proxy(updates))
        inv = updates[i]
        active.add(moves[i])
    if len(_bridges(nodes, active, root)) > max_bridges:
        return None
    return active


def _exchange(nodes, root, ids, core, available, active, max_bridges):
    """At most three improving swaps. Keep the minimum-reachability core intact."""
    value = _proxy(_inverse(ids, active)[None, :, :])[0]
    for _ in range(3):
        choice = active
        for drop in sorted(active - core):
            base = active - {drop}
            critical = _bridges(nodes, base, root)
            moves = _choices(available - active, critical, len(critical) > max_bridges)
            if not moves:
                continue
            values = _proxy(_updated(ids, _inverse(ids, base), moves))
            for i in np.argsort(values, kind="stable"):
                if values[i] >= value - 1e-8:
                    break
                trial = base | {moves[i]}
                if (
                    len(critical) > max_bridges + 1
                    and len(_bridges(nodes, trial, root)) > max_bridges
                ):
                    continue
                value, choice = values[i], trial
                break
        if choice == active:
            break
        active = choice
    return active


def _proposal(s, curve, budget, method):
    rows = curve["points"]
    if not rows or rows[0]["cost"] > budget:
        return None
    point = rows[min(budget - rows[0]["cost"], len(rows) - 1)]
    if point["safe"] * DEN < point["m"] * NUM:
        return None
    root = curve["root"]
    ids = {v: i for i, v in enumerate(sorted(set(s.surviving_nodes) - {root}))}
    work = {e for e in s.working_edges if e[1] != root}
    witness = work | set(map(tuple, point["add"]))
    if method == "structure":
        return (0.0, root, witness)
    core = work | set(map(tuple, rows[0]["add"]))
    legal = {e for e in s.available_edges if e[1] != root}
    count = min(budget - rows[0]["cost"], len(legal - core))
    limit = (len(core) + count) * (DEN - NUM) // DEN
    active = _greedy(s.surviving_nodes, root, ids, core, legal, count, limit)
    if active is None:
        active = witness
    elif method == "exchange":
        active = _exchange(s.surviving_nodes, root, ids, core, legal, active, limit)
    return (float(np.linalg.norm(_inverse(ids, active), ord=2)), root, active)


def harden(scenario, *, budget=8, max_cost=16, method="exchange"):
    """Return the first robust witness and a lower bound on its edit cost.

    Budget limits strict calls. Max_cost limits graph edits. A failed search
    alone is never used to certify task infeasibility.
    """
    check_int(budget, 1, 16, "budget")
    check_int(max_cost, 0, 32, "max_cost")
    if method not in METHODS:
        raise ValueError(f"Unknown hardening method. Choose from {', '.join(METHODS)}")
    curve = tradeoff(scenario, max_cost=max_cost)
    first = next(
        (x["budget"] for x in curve["frontier"] if x["upper"] >= NUM / DEN), None
    )
    result = dict(
        curve=curve,
        method=method,
        strict_budget=budget,
        lower_bound=first if first is not None else max_cost + 1,
        status="no_viable_root" if not curve["roots"] else "outside_edit_limit",
        rows=[],
        best_cost=None,
        cost_gap=None,
        certified_minimum=False,
    )
    if first is None:
        return result
    result["status"] = "no_witness"
    tried = set()
    for expense in range(first, max_cost + 1):
        options = [
            p
            for c in curve["roots"]
            if (p := _proposal(scenario, c, expense, method)) is not None
        ]
        if not options:
            continue
        value, root, active = min(options, key=lambda p: p[:2])
        candidate = build_candidate(scenario, root, active)
        if candidate.topology_id in tried:
            continue
        tried.add(candidate.topology_id)
        row = score(candidate, "harden_" + method)
        if method != "structure":
            row["inverse_gain"] = value
        if row["cost"] > expense or row["safe"] * DEN < row["m"] * NUM:
            raise RuntimeError("Proposed edit set misses its structural target")
        result["rows"].append(row)
        if "robust" in row["qualifies"]:
            cost = row["cost"]
            if cost < first:
                raise RuntimeError("Witness contradicts the retention bound")
            result.update(
                status="qualified",
                best_cost=cost,
                cost_gap=cost - first,
                certified_minimum=cost == first,
            )
            break
        if len(tried) >= budget:
            break
    return result
