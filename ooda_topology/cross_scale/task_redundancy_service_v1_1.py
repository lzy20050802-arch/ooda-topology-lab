"""Service-only exact-bound correction; frozen construction and experiments unchanged."""

from __future__ import annotations

from fractions import Fraction
from math import log
from time import perf_counter

from ooda_topology.analysis import TopologyObjectiveRecord
from ooda_topology.core import generate_allowed_edges
from ooda_topology.cross_scale.constructive_certificate import evaluate_certified_or_strict
from ooda_topology.cross_scale.live_generation import _feasible, _representative
from ooda_topology.cross_scale.near_pareto import label_condition_quality_layers
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.cross_scale.simple_constructive import _catalogue
from ooda_topology.cross_scale.task_redundancy import METHOD, build_task_pool
from ooda_topology.predictor_v2.step60 import STEP60_LABELED_IDENTITY_VERSION
from ooda_topology.search.performance_core_factorization import edges_to_performance_core

VERSION = "task-redundancy-service-1.0.1"


def exact_r1_upper_bound(condition):
    root = condition.configuration.root_node
    incoming = {node: 0 for node in condition.configuration.canonical_nodes if node != root}
    for _, target in generate_allowed_edges(condition.configuration):
        if target != root:
            incoming[target] += 1
    q, m = condition.node_count - 1, condition.edge_budget
    forced = sum(value == 1 for value in incoming.values())
    bridges = max(0, 2 * q - m, forced)
    return Fraction(m - bridges, m)


def generate_task_library(condition: GenerationCondition, *, task_profile: TaskProfile,
                          candidate_cap=48, strict_budget=12, seed=0, progress=None):
    """Exact rational necessary check, then unchanged candidate and strict pipeline."""
    if not 4 <= condition.node_count <= 20:
        raise ValueError("Current verified interface supports n=4..20")
    if (type(strict_budget) is not int or type(candidate_cap) is not int
            or not 1 <= strict_budget <= 48 or not strict_budget + 2 <= candidate_cap <= 96
            or type(seed) is not int or seed < 0 or not isinstance(task_profile, TaskProfile)):
        raise ValueError("Require valid profile, seed, strict budget and cap >= strict+2")
    _catalogue(condition)
    started = perf_counter()
    upper = exact_r1_upper_bound(condition)
    constraints = task_profile.constraints
    base = {"version": VERSION, "method": METHOD, "condition": condition.to_payload(),
            "task_profile": task_profile.to_payload(), "seed": seed,
            "candidate_cap": candidate_cap, "strict_budget": strict_budget,
            "source_kind": "generated_demo", "identity_version": STEP60_LABELED_IDENTITY_VERSION,
            "global_optimum_claimed": False, "real_wireless_or_flight_validation": False,
            "claim_scope": "strictly_evaluated_generated_cohort_best_found_under_budget",
            "necessary_R1_upper_bound": float(upper),
            "necessary_R1_upper_fraction": [upper.numerator, upper.denominator],
            "rows": [], "strict_evaluations": 0, "task_representative_id": None}
    impossible = ((constraints.minimum_r1 is not None and constraints.minimum_r1 > upper)
                  or (constraints.maximum_edge_count is not None
                      and condition.edge_budget > constraints.maximum_edge_count)
                  or (constraints.maximum_settling_time is not None
                      and constraints.maximum_settling_time < log(50))
                  or (constraints.maximum_error_energy is not None
                      and constraints.maximum_error_energy < .5))
    if impossible:
        return {**base, "status": "model_constraint_infeasible",
                "complete_seconds": perf_counter() - started}
    pool = build_task_pool(condition, task_profile=task_profile, count=candidate_cap,
                           seed=seed, protected_prefix=strict_budget)
    construction = perf_counter() - started
    strict_started = perf_counter()
    by_id = {item.topology_id: item for item in pool.candidates}
    rows, objectives = [], []
    for rank, identity in enumerate(pool.ranking[:strict_budget], 1):
        item = by_id[identity]
        incoming, code = edges_to_performance_core(condition.configuration, item.canonical_edges)
        if incoming:
            raise ValueError("Unexpected root incoming edge")
        value, backend = evaluate_certified_or_strict(identity, code, condition.node_count - 1)
        row = {"topology_id": identity, "rank": rank, "edges": [list(e) for e in item.canonical_edges],
               "edge_count": value.edge_count, "survive_count": value.survive_count,
               "R1": value.retention, "T_0.02_math": value.settling_time, "J_wc": value.energy,
               "strictly_verified": True, "backend": backend,
               "families": [name for name, ids in pool.family_membership.items() if identity in ids],
               "settling_interval_width": value.settling_interval_width,
               "lyapunov_residual_relative": value.lyapunov_residual_relative}
        row["task_feasible"] = _feasible(row, task_profile)
        rows.append(row)
        objectives.append(TopologyObjectiveRecord(
            identity, f"TASK_{identity[:12]}", condition.node_count, condition.configuration_id,
            value.edge_count, value.survive_count, value.edge_count, value.settling_time, value.energy))
        if progress is not None:
            progress({"completed": rank, "total": min(strict_budget, len(pool.ranking))})
    layers = label_condition_quality_layers(objectives)
    for row in rows:
        row["quality_layer"] = ("pareto_core" if row["topology_id"] in layers.pareto_core_ids
                                else "near_pareto" if row["topology_id"] in layers.near_pareto_ids
                                else "ordinary")
    representative = _representative([row for row in rows if row["task_feasible"]
                                      and row["quality_layer"] != "ordinary"], task_profile.preset)
    return {**base, "rows": rows, "strict_evaluations": len(rows),
            "status": "feasible_found" if any(row["task_feasible"] for row in rows) else "budget_not_found",
            "task_representative_id": representative,
            "pareto_core_ids": sorted(layers.pareto_core_ids),
            "near_pareto_ids": sorted(layers.near_pareto_ids),
            "ranking_policy": pool.ranking_policy, "preserved_prefix": list(pool.preserved_prefix),
            "family_membership": {k: list(v) for k, v in pool.family_membership.items()},
            "retained_candidates": len(pool.candidates), "attempted_proposals": pool.attempted_proposals,
            "construction_ranking_seconds": construction,
            "strict_seconds": perf_counter() - strict_started,
            "complete_seconds": perf_counter() - started}


__all__ = ["VERSION", "exact_r1_upper_bound", "generate_task_library"]
