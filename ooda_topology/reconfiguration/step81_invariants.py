"""Executable legality invariants for frozen fault-reconfiguration candidates."""

from __future__ import annotations

import json
from typing import Mapping

import pandas as pd

from ooda_topology.reconfiguration.protocol import FaultScenario, build_candidate


def _edges(value: object) -> tuple[tuple[str, str], ...]:
    payload = json.loads(str(value))
    if not isinstance(payload, list):
        raise ValueError("reconstructed_edges_json must contain a JSON list")
    return tuple((str(edge[0]), str(edge[1])) for edge in payload)


def audit_candidate_invariants(
    candidates: pd.DataFrame,
    scenarios: Mapping[str, FaultScenario],
) -> dict[str, object]:
    """Check structural, failure-semantic, identity, budget, and root invariants."""
    required = {
        "scenario_id",
        "failure_kind",
        "seed",
        "method",
        "routed_method",
        "method_rank",
        "strict_b8",
        "strict_b16",
        "strict_b32",
        "topology_id",
        "active_root",
        "reconstruction_cost",
        "edge_count",
        "reconstructed_edges_json",
        "roles_reassigned",
        "global_optimum_claim_allowed",
    }
    missing = required - set(candidates)
    if missing:
        raise ValueError(f"Step81 invariant table missing columns: {sorted(missing)}")
    if any("delay" in str(column).lower() or "tau_margin" in str(column).lower() for column in candidates):
        raise ValueError("Delay target appeared before the invariant milestone")
    scenario_ids = set(candidates["scenario_id"].astype(str))
    if scenario_ids != set(scenarios):
        raise ValueError("Candidate/scenario identity coverage changed")
    if candidates["roles_reassigned"].astype(bool).any():
        raise ValueError("A candidate reassigns an OODA role")
    if candidates["global_optimum_claim_allowed"].astype(bool).any():
        raise ValueError("A budgeted candidate allows a global-optimum claim")
    groups = candidates.groupby(["scenario_id", "seed", "method"], sort=True)
    sizes = groups.size()
    ranks = groups["method_rank"].nunique()
    if not sizes.eq(96).all() or not ranks.eq(96).all():
        raise ValueError("A frozen method queue is not an exact unique-rank B96 queue")
    for budget, column in ((8, "strict_b8"), (16, "strict_b16"), (32, "strict_b32")):
        expected = candidates["method_rank"].le(budget)
        if not candidates[column].astype(bool).eq(expected).all():
            raise ValueError(f"Step81 {column} is not the exact rank prefix")

    unique = candidates.drop_duplicates("topology_id", keep="first")
    failure_counts = {kind: 0 for kind in sorted(candidates["failure_kind"].unique())}
    for row in unique.to_dict(orient="records"):
        scenario = scenarios[str(row["scenario_id"])]
        edges = _edges(row["reconstructed_edges_json"])
        if len(edges) != len(set(edges)) or any(source == target for source, target in edges):
            raise ValueError("Candidate contains a duplicate edge or self-loop")
        candidate = build_candidate(scenario, str(row["active_root"]), edges)
        if candidate.topology_id != str(row["topology_id"]):
            raise ValueError("Candidate full-SHA identity changed")
        if len(candidate.reconstructed_edges) != int(row["edge_count"]):
            raise ValueError("Candidate edge count changed")
        if candidate.reconstruction_cost != int(row["reconstruction_cost"]):
            raise ValueError("Candidate symmetric-difference cost changed")
        failed_nodes = set(scenario.failed_nodes)
        if any(source in failed_nodes or target in failed_nodes for source, target in edges):
            raise ValueError("Failed node survived in reconstructed edges")
        if set(edges) & set(scenario.failed_edges):
            raise ValueError("Permanently failed edge was reconstructed")
        failure_counts[scenario.failure_kind.value] += 1

    routes = {
        "edge_failure": "local_rule",
        "follower_node_failure": "step58_1_fault_ml",
        "root_node_failure": "step61_fault_fusion",
    }
    keys = ["scenario_id", "seed", "method_rank"]
    route_pair_rows = 0
    for failure_kind, routed_method in routes.items():
        fixed = candidates.loc[
            candidates["failure_kind"].eq(failure_kind)
            & candidates["method"].eq("fixed_fault_router"),
            keys + ["topology_id", "active_root"],
        ].rename(columns={"topology_id": "fixed_id", "active_root": "fixed_root"})
        routed = candidates.loc[
            candidates["failure_kind"].eq(failure_kind)
            & candidates["method"].eq(routed_method),
            keys + ["topology_id", "active_root"],
        ].rename(columns={"topology_id": "route_id", "active_root": "route_root"})
        paired = fixed.merge(routed, on=keys, validate="one_to_one")
        if not paired["fixed_id"].eq(paired["route_id"]).all():
            raise ValueError("Fixed router changed the constituent topology queue")
        if not paired["fixed_root"].eq(paired["route_root"]).all():
            raise ValueError("Fixed router changed the constituent root queue")
        route_pair_rows += len(paired)

    root_rows = candidates.loc[
        candidates["failure_kind"].eq("root_node_failure")
        & candidates["method_rank"].le(8)
    ]
    root_groups = 0
    for (scenario_id, _seed, _method), group in root_rows.groupby(
        ["scenario_id", "seed", "method"], sort=True
    ):
        expected = set(scenarios[str(scenario_id)].viable_root_candidates)
        if not expected.issubset(set(group["active_root"].astype(str))):
            raise ValueError("Root B8 prefix omits a viable surviving Observe root")
        root_groups += 1

    return {
        "version": "step81-invariant-audit-1.0.0",
        "complete": True,
        "candidate_method_rows": len(candidates),
        "unique_topologies_checked": len(unique),
        "scenario_count": len(scenarios),
        "method_queue_count": len(sizes),
        "exact_queue_size": 96,
        "route_pair_rows": route_pair_rows,
        "root_b8_groups_checked": root_groups,
        "unique_topologies_by_failure_kind": failure_counts,
        "node_set_closed_after_failure": True,
        "self_loops_absent": True,
        "edges_unique_and_ooda_allowed": True,
        "roles_immutable": True,
        "failed_items_permanently_absent": True,
        "active_root_viable_and_reaches_all_survivors": True,
        "identity_and_reconstruction_cost_exact": True,
        "fixed_route_queue_identity_exact": True,
        "all_surviving_observe_roots_covered_by_b8": True,
        "delay_target_reads": 0,
        "delay_target_computations": 0,
        "performance_claim_established": False,
    }


__all__ = ["audit_candidate_invariants"]
