"""Budgeted K-graph generator using balanced extensions and a strict final gate."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import comb, log
from random import Random

from ooda_topology.core import generate_allowed_edges, normalize_edges
from ooda_topology.cross_scale.budgeted_library import run_strict_library
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.simple_constructive import _structure
from ooda_topology.cross_scale.universal_model_bounds import universal_model_bounds

from .balanced import INDEX_LIMIT, histogram, rank_order, strata, unrank
from .common import TASKS, check_int, configuration, profile, qualifies
from .construction import best_support, realize
from .sinks import sink_proposals


def certify(condition: GenerationCondition, edges) -> dict | None:
    """Prove the balanced broadcast formulas. No normality assumption is needed."""
    config = condition.configuration
    normalized = normalize_edges(config, edges)
    if len(normalized) != condition.edge_budget:
        raise ValueError("Mismatched edge count")
    q, m = condition.node_count - 1, condition.edge_budget
    root = config.root_node
    if (
        any(v == root for _, v in normalized)
        or sum(u == root for u, _ in normalized) != q
    ):
        return None
    internal = [(u, v) for u, v in normalized if u != root]
    incoming = Counter(v for _, v in internal)
    if incoming != Counter(u for u, _ in internal):
        return None
    safe = len(internal) + len(incoming)
    internal_set = set(internal)
    single_input = sum(d == 1 for d in incoming.values())
    reciprocal_pairs = sum(
        u < v and incoming[u] == incoming[v] == 1 and (v, u) in internal_set
        for u, v in internal
    )
    penalty = single_input + reciprocal_pairs
    return dict(
        minimal_pair_count=penalty,
        pair_safe=comb(safe, 2) - penalty,
        R2=(comb(safe, 2) - penalty) / comb(m, 2),
        covered=len(incoming),
        surplus=m - q,
        survive_count=safe,
        R1=safe / m,
        T=log(50.0),
        J=0.5,
        reaches_all_bounds=(safe == min(m, 2 * (m - q))),
    )


def _cover(groups, extras, amount: int, rng: Random):
    """Spread incoming arcs first. These fallback candidates have no a priori T/J claim."""
    bins = {v: [] for group in groups for v in group}
    for u, v in extras:
        bins[v].append((u, v))
    for choices in bins.values():
        rng.shuffle(choices)
    edges = []
    while len(edges) < amount:
        available = [v for v, choices in bins.items() if choices]
        if not available:
            raise ValueError("Insufficient legal arcs for this budget")
        rng.shuffle(available)
        edges.extend(bins[v].pop() for v in available[: amount - len(edges)])
    return tuple(edges)


def build_pool(
    condition: GenerationCondition,
    *,
    cap: int,
    seed: int,
    task: str,
    use_sinks: bool = True,
):
    """Order balanced candidates by exact coverage, then try unbalanced backups."""
    check_int(cap, 1, 128, "cap")
    check_int(seed, 0, 2**31 - 1, "seed")
    profile(task)
    config = condition.configuration
    root = config.root_node
    groups = tuple(
        tuple(v for v in group if v != root) for group in config.nodes_by_layer.values()
    )
    sizes = tuple(map(len, groups))
    star = tuple((root, v) for group in groups for v in group)
    extras = tuple(e for e in generate_allowed_edges(config) if root not in e)
    m = condition.edge_budget
    k = m - len(star)
    if k > len(extras):
        raise ValueError("Budget exceeds the domain without edges into OBS1")
    rng = Random(seed)
    candidates = {}
    attempted = 0

    def add(edges, method):
        nonlocal attempted
        item = _structure(
            condition, star + edges, method=method, seed=seed, attempt=attempted
        )
        attempted += 1
        candidates.setdefault(item.topology_id, item)

    counts = None
    levels = None
    if max(sizes) <= INDEX_LIMIT:
        engine = "exact_balanced_index"
        counts = histogram(groups, k)
        best = max(counts, default=None)
        levels = strata(groups, k)
        for (covered, penalty), total in levels.items():
            if len(candidates) == cap or not qualifies(
                k + covered, m, log(50), 0.5, task
            ):
                break
            for rank in rank_order(
                total, seed, (sizes, k, covered), cap - len(candidates)
            ):
                add(unrank(groups, k, covered, rank, pair_cuts=penalty), engine)
    else:
        engine = "max_support_construction"
        best, draw = best_support(sizes, k)
        if best is not None and qualifies(k + best, m, log(50), 0.5, task):
            for _ in range(4 * cap):
                add(realize(groups, draw(rng), rng), engine)
                if len(candidates) == cap or k == 0:
                    break
    balanced = len(candidates)
    if use_sinks and len(candidates) < cap and max(sizes) <= INDEX_LIMIT:
        minimum = Fraction(*TASKS[task]["minimum_r1"])
        for extra in sink_proposals(groups, k, seed=seed, limit=4 * cap):
            if Fraction(k + len({v for _, v in extra}), m) < minimum:
                continue
            add(extra, "balanced_core_sinks")
            if len(candidates) == cap:
                break
    sink_count = len(candidates) - balanced
    # Backups need strict evaluation. Never pad with duplicates, including a unique star.
    if 0 < k <= len(extras) and len(candidates) < cap:
        for _ in range(4 * cap):
            add(_cover(groups, extras, k, rng), "cover_fallback")
            if len(candidates) == cap or k == len(extras):
                break
    meta = dict(
        engine=engine,
        surplus=k,
        best_balanced_support=best,
        # Strings keep exact large integers intact in JavaScript clients.
        counts_by_support=(
            {str(c): str(n) for c, n in counts.items()} if counts is not None else None
        ),
        best_pair_cut_count=next(iter(levels))[1] if levels else None,
        best_stratum_size=str(next(iter(levels.values()))) if levels else None,
        balanced_prefix=balanced,
        sink_candidates=sink_count,
        attempts=attempted,
        candidates=len(candidates),
        qualified_balanced_count=(
            str(
                sum(
                    n
                    for c, n in counts.items()
                    if qualifies(k + c, m, log(50), 0.5, task)
                )
            )
            if counts is not None
            else None
        ),
    )
    return tuple(candidates.values()), meta


def generate(
    roles,
    edges: int,
    *,
    target: int = 4,
    cap: int | None = None,
    strict: int | None = None,
    task: str = "fast_low_error",
    seed: int = 110100,
    checkpoint=None,
    use_sinks: bool = True,
) -> dict:
    """Return every strict row, including misses and the reason for stopping."""
    config = configuration(roles)
    condition = GenerationCondition(config.node_count, config, edges)
    spec = profile(task)
    check_int(seed, 0, 2**31 - 1, "seed")
    check_int(target, 1, 64, "target")
    cap = target if cap is None else cap
    strict = target if strict is None else strict
    check_int(cap, 1, 128, "cap")
    check_int(strict, 1, 128, "strict")
    domain = sum(v != config.root_node for _, v in generate_allowed_edges(config))
    bounds = universal_model_bounds(config.node_count, edges)
    result = dict(
        roles=list(roles),
        edge_count=edges,
        target=target,
        cap=cap,
        strict_budget=strict,
        task=task,
        thresholds=TASKS[task],
        seed=seed,
        root_incoming=False,
        bounds=dict(R1_max=float(bounds.r1_upper), T_min=log(50), J_min=0.5),
        strict_rows=[],
        strict_evaluations=0,
        qualified_count=0,
    )
    if edges > domain:
        return dict(result, status="outside_root_free_domain", max_edges=domain)
    if bounds.r1_upper < Fraction(*TASKS[task]["minimum_r1"]):
        return dict(result, status="infeasible_r1_bound")
    pool, meta = build_pool(
        condition, cap=cap, seed=seed, task=task, use_sinks=use_sinks
    )
    ev = run_strict_library(
        condition,
        pool,
        spec,
        target_k=target,
        strict_budget=strict,
        wall_clock_budget_seconds=120.0,
        checkpoint_path=checkpoint,
        resume=True,
    )
    rows = []
    for i, row in enumerate(ev.strict_rows):
        proof = certify(condition, row["edges"])
        if not row["strictly_verified"]:
            raise RuntimeError("Unverified row rejected")
        if i < meta["balanced_prefix"] and proof is None:
            raise RuntimeError("Lost a structural guarantee")
        if proof and (
            proof["survive_count"] != row["survive_count"]
            or abs(proof["J"] - row["J_wc"]) > 1e-8
            or abs(proof["T"] - row["T_0.02_math"]) > 1e-6
        ):
            raise RuntimeError("Strict metrics and structural certificate disagree")
        rows.append(
            dict(
                row,
                certificate=proof,
                proposed_by=pool[i].explanation_tags[1],
            )
        )
    result.update(
        status=ev.status,
        plan=meta,
        strict_rows=rows,
        qualified_count=ev.qualified_count,
        strict_evaluations=ev.strict_evaluations,
        all_bounds_count=sum(
            bool(r["certificate"] and r["certificate"]["reaches_all_bounds"])
            for r in rows
        ),
    )
    return result
