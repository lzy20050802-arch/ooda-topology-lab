"""Independent budget and task checks for the high-retention study.

The published curves close either by a degree bound or by enumerating a
small set of edge additions. This verifier does not run the MILP or greedy
search, and uses fresh traversal for each deleted edge.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from statistics import median

from ooda_topology.reconfiguration.protocol import build_candidate
from topolab.common import TASKS
from topolab.cuts import verify_minimum
from topolab.numerics import enclose
from verify import qualifies
from .hardening import DESIGN, cases


def check(ok, tag):
    if not ok:
        raise ValueError(f"Hardening check failed: {tag}")


def _bridges(nodes, root, arcs):
    adj = {v: [] for v in nodes}
    for u, v in arcs:
        adj[u].append(v)

    def reachable(skip=None):
        active = {root}
        pending = [root]
        while pending:
            u = pending.pop()
            for v in adj[u]:
                if v not in active and (u, v) != skip:
                    active.add(v)
                    pending.append(v)
        return len(active) == len(nodes)

    if not reachable():
        return None
    return {a for a in arcs if not reachable(a)}


def _curve(s, data):
    nodes = s.surviving_nodes
    work = set(s.working_edges)
    roots = data["roots"]
    limit = DESIGN["max_cost"]
    check([c["root"] for c in roots] == list(s.viable_root_candidates), "roots")
    check(
        data["scenario_id"] == s.scenario_id
        and limit == data["max_cost"]
        and list(map(list, s.working_edges)) == data["working_edges"],
        "input",
    )
    totals = Counter()
    optimal = {}
    for c in roots:
        root = c["root"]
        allowed = {e for e in s.available_edges if e[1] != root}
        keep = work & allowed
        forced = len(work - keep)
        degree = Counter(v for u, v in keep)
        zero = len(nodes) - 1 - len(degree)
        singles = sum(x == 1 for x in degree.values())
        fixed = _bridges(nodes, root, allowed)
        check(fixed == set(map(tuple, c["unavoidable"])), "permanent bridges")
        points = c["points"]
        first = c["minimum"]["cost"]
        check(len(points) > 0 and points[0]["cost"] == first, "reachable minimum")
        for index, p in enumerate(points):
            budget = first + index
            add = set(map(tuple, p["add"]))
            edges = keep | add
            check(
                p["cost"] == p["budget"] == budget <= limit
                and len(work ^ edges) == budget
                and len(edges) == p["m"]
                and edges <= allowed
                and len(add) == len(p["add"]) == budget - forced,
                "edits",
            )
            if index == 0:
                check(
                    verify_minimum(
                        build_candidate(
                            s,
                            root,
                            keep | {tuple(a["entry"]) for a in c["minimum"]["cuts"]},
                        ),
                        c["minimum"],
                    ),
                    "floor proof",
                )
            critical = _bridges(nodes, root, edges)
            check(
                critical is not None
                and critical == set(map(tuple, p["bridges"]))
                and p["safe"] == len(edges) - len(critical),
                "single failures",
            )
            degree_floor = max(len(fixed), 2 * zero + singles - len(add))
            check(
                p["lower_bridges"] == degree_floor and len(critical) >= degree_floor,
                "degree",
            )
            if len(critical) == degree_floor:
                totals["degree"] += 1
            else:
                # Keeping more links cannot lower R1. Enumerating only additions
                # to the working graph suffices even if deletions were permitted.
                space = sorted(allowed - keep)
                check(comb(len(space), len(add)) <= 250_000, "enumeration scope")
                for subset in combinations(space, len(add)):
                    other = _bridges(nodes, root, keep | set(subset))
                    check(
                        other is None or len(other) >= len(critical),
                        "better R1 witness",
                    )
                    totals["enumerated_sets"] += 1
                totals["by_exhaustion"] += 1
            ratio = Fraction(p["safe"], len(edges))
            optimal[budget] = max(optimal.get(budget, 0), ratio)
        last = points[-1]
        if last["cost"] < limit:
            check(
                last["safe"] == last["m"] or last["m"] == len(allowed),
                "early curve end",
            )
            for b in range(last["cost"] + 1, limit + 1):
                optimal[b] = max(optimal.get(b, 0), Fraction(last["safe"], last["m"]))
    check(
        [p["budget"] for p in data["frontier"]] == sorted(optimal),
        "every reachable budget",
    )
    for p in data["frontier"]:
        r = next(r for r in roots if r["root"] == p["root"])
        x = r["points"][p["index"]]
        check(
            p["exact"]
            and p["cost"] == x["cost"] <= p["budget"]
            and p["upper"]
            == p["R1"]
            == float(optimal[p["budget"]])
            == x["safe"] / x["m"],
            "R1 optimum",
        )
    lower = min(
        b for b, v in optimal.items() if v >= Fraction(*TASKS["robust"]["minimum_r1"])
    )
    totals.update(roots=len(roots), budgets=len(optimal), lower=lower)
    return totals


def _score(s, r):
    c = build_candidate(s, r["root"], r["edges"])
    edges = set(c.reconstructed_edges)
    check(
        c.reconstruction_cost == r["cost"]
        and c.topology_id == r["topology_id"]
        and list(map(list, c.deleted_edges)) == r["remove"]
        and list(map(list, c.added_edges)) == r["add"]
        and len(edges) == r["m"]
        and not any(v == r["root"] for u, v in edges),
        "strict edit",
    )
    safe = len(edges) - len(_bridges(s.surviving_nodes, r["root"], edges))
    check(
        safe == r["safe"] and r["R1"] == safe / len(edges) and r["strict"], "strict R1"
    )
    bounds = enclose(s.surviving_nodes, edges, r["root"], r["T"], r["J"])
    for t in [r["T"], bounds.lower, bounds.upper]:
        actual = [
            k for k, v in TASKS.items() if qualifies(safe, len(edges), t, r["J"], v)
        ]
        check(actual == r["qualifies"], "task decision")
    return "robust" in actual


def audit_hardening(data):
    samples = cases()
    runs = data["runs"]
    check(data["plan"] == DESIGN and set(samples) == set(data["curves"]), "design")
    check(
        Counter((x["scenario_id"], x["method"]) for x in runs)
        == Counter((k, m) for m in DESIGN["methods"] for k in samples),
        "paired runs",
    )
    proofs = {k: _curve(s, data["curves"][k]) for k, s in samples.items()}
    for record in runs:
        key = record["scenario_id"]
        rows = record["rows"]
        lower = proofs[key]["lower"]
        cap = DESIGN["strict_cap"]
        check(
            record["elapsed_ns"] > 0
            and record["lower_bound"] == lower
            and len(rows) <= record["strict_budget"] == cap
            and len({r["topology_id"] for r in rows}) == len(rows),
            "budget",
        )
        successes = [r["cost"] for r in rows if _score(samples[key], r)]
        best = min(successes, default=None)
        check(
            all(lower <= r["cost"] <= DESIGN["max_cost"] for r in rows)
            and record["best_cost"] == best
            and record["certified_minimum"] == (best == lower)
            and record["cost_gap"] == (best - lower if best is not None else None)
            and (record["status"] == "qualified") == bool(successes)
            and (not successes or successes == [rows[-1]["cost"]]),
            "success",
        )

    def summarize(group):
        successful = [r for r in group if r["best_cost"] is not None]
        return dict(
            cases=len(group),
            qualified=len(successful),
            total=sum(r["best_cost"] for r in group)
            if len(group) == len(successful)
            else None,
            certified=sum(r["certified_minimum"] for r in group),
            max_gap=max((r["cost_gap"] for r in successful), default=None),
            evaluations=sum(len(r["rows"]) for r in group),
            median_ms=median(r["elapsed_ns"] for r in group) / 1e6,
        )

    result = {}
    for title, prefix in (("historical", "S88"), ("synthetic", "synthetic")):
        keys = [k for k in samples if k.startswith(prefix)]
        result[title] = dict(
            proofs=dict(sum((proofs[k] for k in keys), start=Counter())),
            methods={
                m: summarize(
                    [r for r in runs if r["scenario_id"] in keys and r["method"] == m]
                )
                for m in DESIGN["methods"]
            },
            cases={
                k: dict(
                    lower=proofs[k]["lower"],
                    **{
                        r["method"]: r["best_cost"]
                        for r in runs
                        if r["scenario_id"] == k
                    },
                )
                for k in keys
            },
        )
    return result
