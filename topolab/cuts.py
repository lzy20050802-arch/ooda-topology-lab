"""Certifying minimum-edit recovery under the Step88 root policy.

Adding a missing arc costs one. Keeping an available working arc costs zero.
Deleting an arc into the selected root is mandatory. Every other deletion is
unnecessary for the reachability-only problem. See docs/Recovery.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx

from ooda_topology.core import Edge
from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    ReconfigurationCandidate,
    build_candidate,
)


@dataclass(frozen=True)
class CutPlan:
    candidate: ReconfigurationCandidate
    cuts: tuple[tuple[str, ...], ...]
    entries: tuple[Edge, ...]

    def proof(self) -> dict:
        deletions = self.candidate.deleted_edges
        return dict(
            root=self.candidate.root_node,
            forced_removals=[list(e) for e in deletions],
            cuts=[
                dict(nodes=list(c), entry=list(e))
                for c, e in zip(self.cuts, self.entries)
            ],
            lower_bound=len(deletions) + len(self.cuts),
            cost=self.candidate.reconstruction_cost,
        )


def _entering(edge, vertices):
    return edge[0] not in vertices and edge[1] in vertices


def _reachable(root: str, edges: Iterable[Edge]):
    adj = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    todo = [root]
    reached = {root}
    for u in todo:
        for v in adj.get(u, ()):
            if v not in reached:
                reached.add(v)
                todo.append(v)
    return reached


def verify_minimum(candidate: ReconfigurationCandidate, proof: dict) -> bool:
    """Check a primal solution and disjoint entering-arc lower bounds, without SCCs.

    A structurally valid candidate is guaranteed by ReconfigurationCandidate.
    No optimality solver or knowledge of how the cuts were produced is used.
    """
    s = candidate.scenario
    root = candidate.root_node
    if not isinstance(proof, dict) or proof.get("root") != root:
        return False
    forced = {e for e in s.working_edges if e[1] == root}
    if any(v == root for _, v in candidate.reconstructed_edges):
        return False
    if proof.get("forced_removals") != [
        list(e) for e in s.working_edges if e in forced
    ]:
        return False
    if not isinstance(proof.get("cuts"), list):
        return False
    lower = len(forced) + len(proof["cuts"])
    if (
        lower != candidate.reconstruction_cost
        or proof.get("lower_bound") != lower
        or proof.get("cost") != lower
    ):
        return False
    available = set(s.available_edges)
    work = set(s.working_edges)
    added = set(candidate.added_edges)
    used = set()
    for item in proof["cuts"]:
        if not isinstance(item, dict) or not isinstance(item.get("nodes"), list):
            return False
        if not all(isinstance(v, str) for v in item["nodes"]):
            return False
        cut = set(item["nodes"])
        if (
            not cut
            or len(cut) != len(item["nodes"])
            or root in cut
            or not cut.issubset(s.surviving_nodes)
        ):
            return False
        crossing = {e for e in available if _entering(e, cut)}
        if crossing & (work | used) or len(crossing & added) != 1:
            return False
        if item.get("entry") != list(next(iter(crossing & added))):
            return False
        used.update(crossing)
    return True


def minimum_repair(scenario: FaultScenario, root: str) -> CutPlan:
    """Find the exact minimum edit cost and a checkable cut certificate for one root."""
    if root not in scenario.viable_root_candidates:
        raise ValueError("Root is not viable after these failures")
    nodes = scenario.surviving_nodes
    work = {e for e in scenario.working_edges if e[1] != root}
    legal = [e for e in scenario.available_edges if e[1] != root]
    free = nx.DiGraph()
    free.add_nodes_from(nodes)
    free.add_edges_from(sorted(work))
    cuts = []
    buckets = []
    while len(nx.descendants(free, root)) + 1 < len(nodes):
        # In the condensation DAG at least one source component excludes root.
        condensation = nx.condensation(free)
        sources = [
            condensation.nodes[i]["members"]
            for i, indeg in condensation.in_degree
            if indeg == 0 and root not in condensation.nodes[i]["members"]
        ]
        cut = min(sources, key=lambda s: tuple(sorted(s)))
        bucket = tuple(e for e in legal if _entering(e, cut))
        if not bucket:
            raise RuntimeError("Viability and admissible cut disagree")
        cuts.append(tuple(sorted(cut)))
        buckets.append(bucket)
        free.add_edges_from(bucket)

    # Reverse the relaxations. The first entry along a root path suffices,
    # since the entire cut was already strongly connected before relaxation.
    chosen = []
    for bucket in reversed(buckets):
        free.remove_edges_from(bucket)
        reached = _reachable(root, free.edges)
        options = [e for e in bucket if e[0] in reached]
        if not options:
            raise RuntimeError("No reachable predecessor to lift the cut")
        chosen.append(min(options, key=lambda e: (e[0] != root, e)))
        free.add_edge(*chosen[-1])
    candidate = build_candidate(scenario, root, tuple(free.edges))
    plan = CutPlan(candidate, tuple(cuts), tuple(reversed(chosen)))
    if not verify_minimum(candidate, plan.proof()):
        raise RuntimeError("Minimum-edit proof failed independent verification")
    return plan


def minimum_balanced(
    scenario: FaultScenario, root: str, *, full_retention: bool = False
):
    """Minimum edits among root broadcasters with balanced follower subgraphs.

    Optional unit lower bounds at every vertex enforce R1=1. Returns None if
    the selected class is empty. This is not the general task-constrained optimum.
    """
    if root not in scenario.viable_root_candidates:
        raise ValueError("Root is not viable")
    followers = [v for v in scenario.surviving_nodes if v != root]
    star = {(root, v) for v in followers}
    allowed = set(scenario.available_edges)
    if not star.issubset(allowed):
        return None
    working = set(scenario.working_edges)
    internal = sorted(e for e in allowed if root not in e and e[0][:3] == e[1][:3])
    lower = int(full_retention)
    net = nx.DiGraph()
    for v in followers:
        net.add_node((v, "in"), demand=lower)
        net.add_node((v, "out"), demand=-lower)
        net.add_edge(
            (v, "in"), (v, "out"), capacity=len(followers) - 1 - lower, weight=0
        )
    for u, v in internal:
        # Relative to deleting every old non-star arc, retaining costs -1.
        net.add_edge(
            (u, "out"), (v, "in"), capacity=1, weight=-1 if (u, v) in working else 1
        )
    try:
        delta, flow = nx.network_simplex(net)
    except nx.NetworkXUnfeasible:
        return None
    selected = {(u, v) for u, v in internal if flow[(u, "out")][(v, "in")]}
    candidate = build_candidate(scenario, root, star | selected)
    if candidate.reconstruction_cost != len(working ^ star) + delta:
        raise RuntimeError("Flow and edit cost disagree")
    return candidate
