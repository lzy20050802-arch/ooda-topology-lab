"""Multi-objective recovery: certified minimum edits plus strictly scored alternatives."""

from __future__ import annotations

from fractions import Fraction
import json
import networkx as nx

from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    ReconfigurationCandidate,
    build_candidate,
)
from ooda_topology.reconfiguration.step88_simple_repair import (
    build_transparent_repair_pool,
    evaluate_repair_certified,
)
from .common import ROOT, TASKS, case_from_dict, check_int, qualifies
from .cuts import minimum_balanced, minimum_repair
from .task_repair import task_candidate

METHODS = ("cut_repair", "simple_star_repair", "degree_first_repair")


def scenarios():
    data = json.loads((ROOT / "data" / "scenarios.json").read_text(encoding="utf-8"))
    return {item["scenario_id"]: case_from_dict(item) for item in data["scenarios"]}


def _alternatives(s: FaultScenario, optimum: ReconfigurationCandidate):
    """Produce progressively different operating points without strict lookahead."""
    root = optimum.root_node
    for full in (True, False):
        balanced = minimum_balanced(s, root, full_retention=full)
        if balanced is not None:
            yield ("full_retention_floor" if full else "dynamics_floor"), balanced

    allowed = {e for e in s.available_edges if e[1] != root}
    star = {e for e in allowed if e[0] == root}
    old = set(optimum.reconstructed_edges)
    complete = nx.DiGraph()
    complete.add_nodes_from(s.surviving_nodes)
    complete.add_edges_from(sorted(allowed))
    # A BFS tree uses all surviving root arcs, including when a permanent failure
    # makes a full broadcast impossible.
    tree = set(nx.bfs_edges(complete, root))
    parents = {v: [] for v in s.surviving_nodes if v != root}
    for u, v in sorted(
        allowed - star, key=lambda e: (e not in old, e[0][:3] != e[1][:3], e)
    ):
        parents[v].append(u)

    # Cycles give a balanced starting point. Prefer short alternate paths for
    # blocked direct receivers; all additions are restricted to available arcs.
    rings = set()
    for group in s.original_configuration.nodes_by_layer.values():
        selected = [v for v in group if v in parents]
        if len(selected) > 1:
            rings.update(zip(selected, selected[1:] + selected[:1]))
    resilient = tree | (allowed & rings)
    for v, options in parents.items():
        if (root, v) not in star:
            resilient.update((u, v) for u in options[:3])
    yield "cycle_bypass", build_candidate(s, root, resilient)
    yield "shallow_tree", build_candidate(s, root, tree)

    # Interpolate between the cost minimum and a short-path graph. Keep both
    # additions and deletions in play. Ensure reachability via the fixed tree
    # when removing residual arcs.
    extras = sorted(old - tree)
    for portion in (2, 1, 3):
        keep = set(extras[: len(extras) * portion // 4])
        yield "partial_cleanup", build_candidate(s, root, tree | keep)
    current = set(tree)
    for i in range(max(map(len, parents.values()), default=0)):
        current.update(
            (options[i], v) for v, options in parents.items() if i < len(options)
        )
        yield "extra_parents", build_candidate(s, root, current)


def _cut_pool(s, cap):
    roots = s.viable_root_candidates
    plans = [minimum_repair(s, root) for root in roots]
    # Every root gets an exact cost certificate before any root gets a repeat.
    selected = [("minimum_edits", p.candidate) for p in plans]
    seen = {p.candidate.topology_id for p in plans}

    def consider(label, candidate):
        if (
            candidate is not None
            and candidate.topology_id not in seen
            and len(selected) < cap
        ):
            seen.add(candidate.topology_id)
            selected.append((label, candidate))

    for task in TASKS:
        if len(selected) >= cap:
            break
        options = [
            c for root in roots if (c := task_candidate(s, root, task)) is not None
        ]
        if options:
            pick = min(
                options,
                key=lambda c: (
                    c.reconstruction_cost,
                    len(c.reconstructed_edges),
                    c.topology_id,
                ),
            )
            consider("task_" + task, pick)

    # Preserve working links to offer a low-edit alternative to balanced rewiring.
    for plan in sorted(plans, key=lambda p: p.candidate.reconstruction_cost):
        if len(selected) >= cap:
            break
        c = plan.candidate
        star = {e for e in s.available_edges if e[0] == c.root_node}
        consider(
            "keep_and_broadcast",
            build_candidate(s, c.root_node, set(c.reconstructed_edges) | star),
        )

    sources = [_alternatives(s, p.candidate) for p in plans]
    while len(selected) < cap:
        before = len(selected)
        for stream in sources:
            for label, candidate in stream:
                if candidate.topology_id in seen:
                    continue
                seen.add(candidate.topology_id)
                selected.append((label, candidate))
                break
            if len(selected) == cap:
                break
        if len(selected) == before:
            break
    return selected, [p.proof() for p in plans]


def score(candidate, source):
    """Run the same Step88 evaluator for all methods. Preserve misses."""
    value, backend = evaluate_repair_certified(candidate)
    successes = [
        task
        for task in TASKS
        if qualifies(
            value.survive_count,
            value.edge_count,
            value.settling_time,
            value.energy,
            task,
        )
    ]
    return dict(
        topology_id=candidate.topology_id,
        root=candidate.root_node,
        edges=[list(e) for e in candidate.reconstructed_edges],
        add=[list(e) for e in candidate.added_edges],
        remove=[list(e) for e in candidate.deleted_edges],
        cost=candidate.reconstruction_cost,
        m=value.edge_count,
        safe=value.survive_count,
        R1=value.retention,
        T=value.settling_time,
        J=value.energy,
        backend=backend,
        strict=True,
        qualifies=successes,
        source=source,
    )


def _dominates(a, b):
    """Retain near-ties in T and J when neither difference clears numerical resolution."""
    ra, rb = Fraction(a["safe"], a["m"]), Fraction(b["safe"], b["m"])
    if a["cost"] > b["cost"] or a["m"] > b["m"] or ra < rb:
        return False
    if a["T"] > b["T"] + 1e-7 or a["J"] > b["J"] + 1e-10:
        return False
    return (
        a["cost"] < b["cost"]
        or a["m"] < b["m"]
        or ra > rb
        or a["T"] < b["T"] - 1e-7
        or a["J"] < b["J"] - 1e-10
    )


def recover(
    s: FaultScenario,
    *,
    budget: int | None = None,
    method: str = "cut_repair",
    seed: int = 8801,
):
    """Joint root comparison. Only the reachability cost minimum is certified globally."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    roots = s.viable_root_candidates
    budget = max(8, len(roots)) if budget is None else budget
    check_int(budget, 1, 96, "budget")
    check_int(seed, 0, 2**31 - 1, "seed")
    result = dict(
        scenario_id=s.scenario_id,
        roles=list(s.original_configuration.configuration_tuple),
        status=s.status.value,
        kind=s.failure_kind.value,
        method=method,
        root_incoming=False,
        roles_reassigned=False,
        budget=budget,
        original_edges=[list(e) for e in s.original_edges],
        working_edges=[list(e) for e in s.working_edges],
        failed_edges=[list(e) for e in s.failed_edges],
        failed_nodes=list(s.failed_nodes),
        surviving_nodes=list(s.surviving_nodes),
        missing_layers=list(s.missing_required_layers),
        viable_roots=list(roots),
        rows=[],
        proofs=[],
        minimum_cost=None,
        best_observed_cost=None,
        best_by_task={name: None for name in TASKS},
    )
    if not roots:
        return result
    if budget < len(roots):
        raise ValueError(f"Need budget >= {len(roots)} to evaluate each viable root")
    if method == "cut_repair":
        pool, proofs = _cut_pool(s, budget)
        result["proofs"] = proofs
        result["minimum_cost"] = min(p["lower_bound"] for p in proofs)
    else:
        pool = [
            (method, c)
            for c in build_transparent_repair_pool(
                s, method=method, seed=seed, candidate_cap=budget
            )
        ]
    rows = [score(c, source) for source, c in pool]
    for r in rows:
        if r["source"].startswith("task_") and r["source"][5:] not in r["qualifies"]:
            raise RuntimeError("The strict gate rejected a task certificate")
    for row in rows:
        row["on_sample_front"] = not any(_dominates(other, row) for other in rows)
    result["rows"] = rows
    result["best_observed_cost"] = min(row["cost"] for row in rows)
    for name in TASKS:
        options = [r for r in rows if name in r["qualifies"]]
        if options:
            best = min(
                options,
                key=lambda r: (
                    r["cost"],
                    r["m"],
                    -r["R1"],
                    r["T"],
                    r["J"],
                    r["topology_id"],
                ),
            )
            result["best_by_task"][name] = dict(
                cost=best["cost"], topology_id=best["topology_id"]
            )
    return result
