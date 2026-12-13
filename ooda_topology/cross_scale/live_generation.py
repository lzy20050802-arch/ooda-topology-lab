"""Bounded new-input generation, without writing or claiming a formal archive."""

from __future__ import annotations

from fractions import Fraction
from time import perf_counter
from typing import Callable

import numpy as np

from ooda_topology.analysis import TopologyObjectiveRecord
from ooda_topology.cross_scale.constructive_certificate import evaluate_certified_or_strict
from ooda_topology.cross_scale.near_pareto import label_condition_quality_layers
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskPreset, TaskProfile
from ooda_topology.cross_scale.simple_constructive import METHODS, build_method_pool
from ooda_topology.cross_scale.simple_constructive import structural_r1_upper_bound
from ooda_topology.predictor_v2.step60 import STEP60_LABELED_IDENTITY_VERSION
from ooda_topology.search.performance_core_factorization import edges_to_performance_core


VERSION = "step89-bounded-live-generation-1.0.0"


def _feasible(row: dict, profile: TaskProfile) -> bool:
    constraints = profile.constraints
    return (
        (constraints.minimum_r1 is None or
         Fraction(row["survive_count"], row["edge_count"]) >= constraints.minimum_r1)
        and (constraints.maximum_settling_time is None or
             row["T_0.02_math"] <= constraints.maximum_settling_time)
        and (constraints.maximum_error_energy is None or
             row["J_wc"] <= constraints.maximum_error_energy)
        and (constraints.maximum_edge_count is None or
             row["edge_count"] <= constraints.maximum_edge_count)
    )


def _representative(rows: list[dict], preset: TaskPreset) -> str | None:
    if not rows:
        return None
    if preset is TaskPreset.BALANCED:
        costs = np.asarray([(1-r["R1"], r["T_0.02_math"], r["J_wc"]) for r in rows])
        widths = np.ptp(costs, axis=0)
        widths[widths <= np.finfo(float).eps] = 1
        regrets = (costs - costs.min(axis=0)) / widths
        return min(zip(rows, regrets, strict=True), key=lambda pair: (
            float(pair[1].max()), *pair[1], pair[0]["topology_id"]
        ))[0]["topology_id"]
    def key(row: dict) -> tuple:
        r, t, j = -row["R1"], row["T_0.02_math"], row["J_wc"]
        orders = {
            TaskPreset.HIGH_ROBUSTNESS: (r, t, j),
            TaskPreset.FAST_SETTLING: (t, r, j),
            TaskPreset.LOW_ENERGY: (j, r, t),
            TaskPreset.LOW_COST: (row["edge_count"], r, t, j),
        }
        return (*orders[preset], row["topology_id"])
    return min(rows, key=key)["topology_id"]


def generate_live_library(
    condition: GenerationCondition, *, method: str = "transparent_portfolio",
    task_profile: TaskProfile | None = None, candidate_cap: int = 48,
    strict_budget: int = 12, seed: int = 0,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    """Compute real metrics on new input; return cohort layers, never global labels.

    Invalid input raises ValueError. Callback/evaluator exceptions propagate, so
    callers must report an engineering failure, not scientific infeasibility.
    This API has no filesystem side effects. Labeled identity is deliberately
    Step60 identity, NOT factorial layer-canonical Step55 identity.
    """
    if not 4 <= condition.node_count <= 20 or method not in METHODS:
        raise ValueError("Live demo supports n=4..20 and registered methods only")
    if (type(candidate_cap) is not int or type(strict_budget) is not int
            or not 1 <= strict_budget <= 48 or not strict_budget <= candidate_cap <= 96):
        raise ValueError("Require 1 <= strict <= 48 and strict <= candidates <= 96")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    profile = task_profile or TaskProfile()
    started = perf_counter()
    r1_upper = structural_r1_upper_bound(condition)
    output = {
        "version": VERSION, "condition": condition.to_payload(),
        "method": method, "seed": seed, "task_profile": profile.to_payload(),
        "candidate_cap": candidate_cap, "strict_budget": strict_budget,
        "source_kind": "generated_demo", "global_optimum_claimed": False,
        "claim_scope": "strictly_evaluated_generated_cohort_best_found_under_budget",
        "identity_version": STEP60_LABELED_IDENTITY_VERSION,
        "necessary_R1_upper_bound": r1_upper,
        "physical_model": "fixed_roles_unit_weight_delay_free_ooda_consensus",
        "real_wireless_or_flight_validation": False,
        "rows": [], "pareto_core_ids": [], "near_pareto_ids": [],
        "task_representative_id": None, "strict_evaluations": 0,
    }
    constraints = profile.constraints
    if ((constraints.minimum_r1 is not None and float(constraints.minimum_r1) > r1_upper)
            or (constraints.maximum_edge_count is not None
                and condition.edge_budget > constraints.maximum_edge_count)):
        return {**output, "status": "model_constraint_infeasible",
                "reason": "necessary_bound_or_fixed_edge_budget_violated",
                "complete_seconds": perf_counter() - started}
    fallback_reason = None
    try:
        pool = build_method_pool(condition, method=method, count=candidate_cap, seed=seed)
    except RuntimeError as error:
        # Do not modify the sealed comparison engine. Its sampler may not fill
        # a unique reservoir; disclose a LIVE-ONLY fallback, not global exhaustion.
        if str(error) not in {"Cannot fill a disjoint legacy pool",
                              "Unable to fill the Step60 labeled candidate pool."}:
            raise
        fallback_reason = "requested_sampler_unique_candidate_cap_not_filled"
        pool = build_method_pool(condition, method="balanced_cycle_first",
                                 count=candidate_cap, seed=seed)
    construction_seconds = perf_counter() - started
    by_id = {item.topology_id: item for item in pool.candidates}
    selected = pool.ranking[:strict_budget]
    rows, records = [], []
    strict_started = perf_counter()
    for rank, topology_id in enumerate(selected, 1):
        candidate = by_id[topology_id]
        incoming, code = edges_to_performance_core(condition.configuration, candidate.canonical_edges)
        if incoming:
            raise ValueError("Live route unexpectedly generated root incoming edges")
        value, backend = evaluate_certified_or_strict(topology_id, code, condition.node_count-1)
        row = {"topology_id": topology_id, "rank": rank,
               "edges": [list(edge) for edge in candidate.canonical_edges],
               "edge_count": value.edge_count, "survive_count": value.survive_count,
               "R1": value.retention, "T_0.02_math": value.settling_time,
               "J_wc": value.energy, "strictly_verified": True,
               "backend": backend, "settling_interval_width": value.settling_interval_width,
               "lyapunov_residual_relative": value.lyapunov_residual_relative}
        row["task_feasible"] = _feasible(row, profile)
        rows.append(row)
        records.append(TopologyObjectiveRecord(
            topology_id, f"LIVE_{topology_id[:12]}", condition.node_count,
            condition.configuration_id, value.edge_count, value.survive_count,
            value.edge_count, value.settling_time, value.energy,
        ))
        if progress is not None:
            progress({"status": "evaluating", "completed": rank, "total": len(selected)})
    if not rows:
        raise RuntimeError("Construction produced no valid unique candidates")
    layers = label_condition_quality_layers(records)
    high_quality = layers.pareto_core_ids | layers.near_pareto_ids
    representative = _representative(
        [row for row in rows if row["task_feasible"] and row["topology_id"] in high_quality],
        profile.preset,
    )
    for row in rows:
        row["quality_layer"] = ("pareto_core" if row["topology_id"] in layers.pareto_core_ids
                                else "near_pareto" if row["topology_id"] in layers.near_pareto_ids
                                else "ordinary")
    return {**output, "rows": rows, "pareto_core_ids": sorted(layers.pareto_core_ids),
            "effective_method": pool.method, "construction_fallback_reason": fallback_reason,
            "failed_sampler_proposals_unknown": fallback_reason is not None,
            "near_pareto_ids": sorted(layers.near_pareto_ids),
            "task_representative_id": representative,
            "status": "feasible_found" if any(row["task_feasible"] for row in rows)
            else "budget_bounded_infeasible",
            "retained_candidates": len(pool.candidates),
            "attempted_proposals": pool.attempted_proposals,
            "strict_evaluations": len(rows),
            "construction_ranking_seconds": construction_seconds,
            "strict_seconds": perf_counter()-strict_started,
            "complete_seconds": perf_counter()-started}


__all__ = ["VERSION", "generate_live_library"]
