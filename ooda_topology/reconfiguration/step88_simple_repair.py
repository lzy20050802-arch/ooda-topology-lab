"""Transparent, target-free fault repair in a uniform root-incoming-free domain.

Degree-first is an explicit new OODA adaptation, not an exact HDA reproduction.
Old sealed Step83 remains untouched. Every viable root is represented before
repeated roots, and removing old edges is charged in the original C_rec.
"""

from __future__ import annotations

from hashlib import sha256
import json

from ooda_topology.cross_scale.constructive_certificate import evaluate_certified_or_strict
from ooda_topology.reconfiguration.protocol import (
    FaultScenario, ReconfigurationCandidate, build_candidate,
)
from ooda_topology.search.performance_core_factorization import universal_core_edges


VERSION = "step88-root-clean-transparent-repair-1.0.0"


def _reachable(scenario: FaultScenario, root: str, edges: set) -> set[str]:
    visited = {root}
    changed = True
    while changed:
        changed = False
        for source, target in edges:
            if source in visited and target not in visited:
                visited.add(target)
                changed = True
    return visited


def _seed_key(edge: tuple, seed: int) -> bytes:
    return sha256(json.dumps([edge, seed], separators=(",", ":")).encode()).digest()


def _root_queue(scenario: FaultScenario, root: str, *, method: str,
                seed: int, cap: int) -> tuple[ReconfigurationCandidate, ...]:
    allowed = {edge for edge in scenario.available_edges if edge[1] != root}
    if method == "simple_star_repair":
        current = {edge for edge in allowed if edge[0] == root}
    else:
        current = {edge for edge in scenario.working_edges if edge[1] != root}
    remaining = allowed - current
    output = []
    position = {node: index for index, node in enumerate(scenario.surviving_nodes)}
    while True:
        if len(_reachable(scenario, root, current)) == len(scenario.surviving_nodes):
            output.append(build_candidate(scenario, root, current))
            if len(output) >= cap:
                break
        if not remaining:
            break
        if method == "degree_first_repair":
            degree = {node: 0 for node in scenario.surviving_nodes}
            for source, target in current:
                degree[source] += 1
                degree[target] += 1
            edge = min(remaining, key=lambda e: (
                -(degree[e[0]]+degree[e[1]]), -max(degree[e[0]], degree[e[1]]),
                -min(degree[e[0]], degree[e[1]]), position[e[0]], position[e[1]],
            ))
        elif method == "simple_star_repair":
            reached = _reachable(scenario, root, current)
            incoming = {node: 0 for node in scenario.surviving_nodes}
            for _, target in current:
                incoming[target] += 1
            edge = min(remaining, key=lambda e: (
                not (e[0] in reached and e[1] not in reached),
                incoming[e[1]], _seed_key(e, seed),
            ))
        else:
            raise ValueError("Unknown transparent repair method")
        current.add(edge)
        remaining.remove(edge)
    return tuple(output)


def root_fair_prefix(scenario: FaultScenario, candidates: tuple,
                     cap: int) -> tuple[ReconfigurationCandidate, ...]:
    if cap < len(scenario.viable_root_candidates):
        raise ValueError("Candidate cap cannot cover all viable roots")
    seen = set()
    queues = {root: [] for root in scenario.viable_root_candidates}
    for item in candidates:
        if item.topology_id not in seen:
            seen.add(item.topology_id)
            queues[item.root_node].append(item)
    if any(not queue for queue in queues.values()):
        raise ValueError("Candidate pool omits a viable Observe root")
    result = []
    for index in range(max(map(len, queues.values()))):
        for root in scenario.viable_root_candidates:
            if index < len(queues[root]):
                result.append(queues[root][index])
                if len(result) == cap:
                    return tuple(result)
    return tuple(result)


def build_transparent_repair_pool(scenario: FaultScenario, *, method: str,
                                  seed: int = 0, candidate_cap: int = 96) -> tuple:
    if not scenario.is_reconfiguration_feasible:
        raise ValueError("Model-infeasible fault scenario; do not reassign roles")
    if method not in ("degree_first_repair", "simple_star_repair"):
        raise ValueError("Unsupported method")
    if type(candidate_cap) is not int or not 1 <= candidate_cap <= 96:
        raise ValueError("Candidate cap must be 1..96")
    values = tuple(item for root in scenario.viable_root_candidates
                   for item in _root_queue(scenario, root, method=method,
                                           seed=seed, cap=candidate_cap))
    return root_fair_prefix(scenario, values, candidate_cap)


def clean_legacy_pool(scenario: FaultScenario, candidates: tuple,
                      candidate_cap: int = 96) -> tuple:
    """Charge root-edge cleanup, preserve legacy order within each root."""
    values = tuple(build_candidate(
        scenario, item.root_node,
        tuple(edge for edge in item.reconstructed_edges if edge[1] != item.root_node),
    ) for item in candidates)
    return root_fair_prefix(scenario, values, candidate_cap)


def evaluate_repair_certified(candidate: ReconfigurationCandidate) -> tuple:
    """Same unit-weight dynamics in root-first surviving-node coordinates."""
    root = candidate.root_node
    if any(target == root for _, target in candidate.reconstructed_edges):
        raise ValueError("Step88 uniform domain excludes root incoming edges")
    nodes = (root,) + tuple(node for node in candidate.scenario.surviving_nodes if node != root)
    index = {node: i for i, node in enumerate(nodes)}
    bits = {edge: bit for bit, edge in enumerate(universal_core_edges(len(nodes)-1))}
    code = sum(1 << bits[(index[source], index[target])]
               for source, target in candidate.reconstructed_edges)
    return evaluate_certified_or_strict(candidate.topology_id, code, len(nodes)-1)


__all__ = ["build_transparent_repair_pool", "clean_legacy_pool",
           "evaluate_repair_certified", "root_fair_prefix"]
