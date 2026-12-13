"""Task-aware training-free redundancy; historical sealed constructors stay intact."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import log
from time import perf_counter
from typing import Callable

from ooda_topology.analysis import TopologyObjectiveRecord
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.constructive_certificate import (
    evaluate_certified_or_strict, has_balanced_root_star_certificate,
)
from ooda_topology.cross_scale.live_generation import _feasible, _representative
from ooda_topology.cross_scale.near_pareto import label_condition_quality_layers
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskPreset, TaskProfile
from ooda_topology.cross_scale.simple_constructive import (
    _catalogue, _key, _structure, build_simple_pool, structural_r1_upper_bound,
)
from ooda_topology.predictor_v2.step60 import STEP60_LABELED_IDENTITY_VERSION
from ooda_topology.search.performance_core_factorization import edges_to_performance_core

VERSION = "task-redundancy-1.0.0"
METHOD = "task_redundancy_v1"


@dataclass(frozen=True, slots=True)
class TaskConstructivePool:
    candidates: tuple[GeneratedStructure, ...]
    ranking: tuple[str, ...]
    family_membership: dict[str, tuple[str, ...]]
    preserved_prefix: tuple[str, ...]
    attempted_proposals: int
    ranking_policy: str
    method: str = METHOD


def _concentrated_pool(condition, *, count, seed):
    star, extras = _catalogue(condition)
    needed = condition.edge_budget - len(star)
    groups = {}
    for edge in extras:
        groups.setdefault(edge[1], []).append(edge)
    result = {}
    attempts = 0
    for attempt in range(max(32, 8 * count)):
        # Exhaust a receiver before moving on. Capacity, then seeded identity,
        # decides order; no strict target or learned objective participates.
        targets = sorted(groups, key=lambda t: (-len(groups[t]), _key(seed, attempt, t), t))
        chosen = []
        for target in targets:
            parents = sorted(groups[target], key=lambda e: (_key(seed, attempt, "parent", e), e))
            chosen.extend(parents[:needed - len(chosen)])
            if len(chosen) == needed:
                break
        if len(chosen) != needed:
            raise ValueError("Concentrated construction cannot fill fixed legal budget")
        item = _structure(condition, star + tuple(chosen), method="concentrated_receiver",
                          seed=seed, attempt=attempt)
        item = replace(item, explanation_tags=(*item.explanation_tags, VERSION))
        result.setdefault(item.topology_id, item)
        attempts += 1
        if len(result) >= count or needed == 0:
            break
    return tuple(result.values()), attempts


def structure_facts(condition, candidate):
    root = condition.configuration.root_node
    coverage = len({target for source, target in candidate.canonical_edges if source != root})
    k = condition.edge_budget - condition.node_count + 1
    _, code = edges_to_performance_core(condition.configuration, candidate.canonical_edges)
    # Exact root-star receiver-coverage certificate; the strict evaluator still
    # checks each deleted edge when a candidate is finally evaluated.
    return Fraction(k + coverage, condition.edge_budget), coverage, has_balanced_root_star_certificate(
        code, condition.node_count - 1)


def build_task_pool(condition: GenerationCondition, *, task_profile: TaskProfile,
                    count: int = 48, seed: int = 0, protected_prefix: int = 12):
    """Reserve room for all families while protecting requested old prefix.

    count >= protected_prefix+2 is necessary for this guarantee. Fewer unique
    graphs are disclosed, not padded or called full-space exhaustion.
    """
    if (type(count) is not int or type(protected_prefix) is not int
            or not 3 <= count <= 96 or not 1 <= protected_prefix <= count - 2):
        raise ValueError("Require 3 <= cap <= 96 and 1 <= protected_prefix <= cap-2")
    if type(seed) is not int or seed < 0 or not isinstance(task_profile, TaskProfile):
        raise ValueError("Nonnegative integer seed and TaskProfile required")
    balanced = build_simple_pool(condition, method="balanced_cycle_first", count=count, seed=seed)
    cover = build_simple_pool(condition, method="star_target_cover", count=count, seed=seed)
    central, attempts = _concentrated_pool(condition, count=count, seed=seed)
    families = {"balanced_cycle_first": balanced.candidates, "distributed_cover": cover.candidates,
                "concentrated_receiver": central}
    all_items = {item.topology_id: item for items in families.values() for item in items}
    speed_mode = task_profile.preset in (TaskPreset.FAST_SETTLING, TaskPreset.LOW_ENERGY)
    kept = []

    def add(identity):
        if identity not in kept and len(kept) < count:
            kept.append(identity)

    protected = () if speed_mode else balanced.ranking[:protected_prefix]
    for identity in protected:
        add(identity)
    # One representative per nonempty family, then round-robin diversity.
    for items in families.values():
        if items:
            add(items[0].topology_id)
    for index in range(count):
        for items in families.values():
            if index < len(items):
                add(items[index].topology_id)
    memberships = {name: tuple(item.topology_id for item in items if item.topology_id in kept)
                   for name, items in families.items()}
    facts = {identity: structure_facts(condition, all_items[identity]) for identity in kept}
    minimum = task_profile.constraints.minimum_r1 or Fraction(0)
    central_ids = set(memberships["concentrated_receiver"])

    def speed_key(identity):
        r1, coverage, certified = facts[identity]
        if certified and r1 >= minimum:
            return (0, -r1, 0, identity)
        if r1 >= minimum and identity in central_ids:
            return (1, coverage, 0, identity)
        if r1 >= minimum:
            return (2, -r1, 0, identity)
        return (3, -r1, coverage, identity)

    remainder = sorted((i for i in kept if i not in protected), key=speed_key)
    ranking = tuple(remainder) if speed_mode else (*protected, *remainder)
    return TaskConstructivePool(
        tuple(all_items[i] for i in ranking), ranking, memberships, protected,
        (balanced.attempted_proposals or 0) + (cover.attempted_proposals or 0) + attempts,
        "balanced_certificate_then_feasible_concentration" if speed_mode
        else "preserve_old_budget_prefix_then_task_candidates",
    )


def generate_task_library(condition: GenerationCondition, *, task_profile: TaskProfile,
                          candidate_cap: int = 48, strict_budget: int = 12, seed: int = 0,
                          progress: Callable[[dict], None] | None = None):
    """Pure bounded API; return generated candidates and true strict metrics."""
    if not 4 <= condition.node_count <= 20:
        raise ValueError("Current verified interface supports n=4..20")
    if (type(strict_budget) is not int or type(candidate_cap) is not int
            or not 1 <= strict_budget <= 48 or not strict_budget + 2 <= candidate_cap <= 96
            or type(seed) is not int or seed < 0 or not isinstance(task_profile, TaskProfile)):
        raise ValueError("Require valid profile, seed, strict budget and cap >= strict+2")
    _catalogue(condition)  # Reject invalid root-free budgets before any infeasibility verdict.
    started = perf_counter()
    upper = structural_r1_upper_bound(condition)
    constraints = task_profile.constraints
    base = {"version": VERSION, "method": METHOD, "condition": condition.to_payload(),
            "task_profile": task_profile.to_payload(), "seed": seed,
            "candidate_cap": candidate_cap, "strict_budget": strict_budget,
            "source_kind": "generated_demo", "identity_version": STEP60_LABELED_IDENTITY_VERSION,
            "global_optimum_claimed": False, "real_wireless_or_flight_validation": False,
            "claim_scope": "strictly_evaluated_generated_cohort_best_found_under_budget",
            "necessary_R1_upper_bound": upper, "rows": [], "strict_evaluations": 0,
            "task_representative_id": None}
    impossible = ((constraints.minimum_r1 is not None and float(constraints.minimum_r1) > upper)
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


__all__ = ["VERSION", "METHOD", "TaskConstructivePool", "build_task_pool", "generate_task_library"]
