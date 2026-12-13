"""Independent combinatorial checks. No historical labels used to build graphs."""

from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from random import Random

import numpy as np
import pytest
from scipy.linalg import expm, svdvals, solve_continuous_lyapunov

from ooda_topology.core import OODAConfiguration, generate_allowed_edges
from ooda_topology.cross_scale.protocol import GenerationCondition
from topolab.balanced import histogram, layer_counts, rank_order, unrank
from topolab.construction import best_support, realize_layer
from topolab.generation import certify, generate


def _brute(groups):
    arcs = [e for group in groups for e in permutations(group, 2)]
    result = defaultdict(set)
    for k in range(len(arcs) + 1):
        for sub in combinations(arcs, k):
            ends = Counter(v for _, v in sub)
            if Counter(u for u, _ in sub) == ends:
                result[k, len(ends)].add(frozenset(sub))
    return result


@pytest.mark.parametrize(
    "sizes", [(0,), (1,), (2,), (3,), (4,), (0, 3, 2, 2), (2, 1, 2, 2)]
)
def test_index_is_bijective_against_all_subsets(sizes):
    groups = tuple(tuple(f"{i}-{j}" for j in range(s)) for i, s in enumerate(sizes))
    brute = _brute(groups)
    if len(sizes) == 1:
        assert layer_counts(sizes[0]) == {p: len(v) for p, v in brute.items()}
    for k in range(sum(s * (s - 1) for s in sizes) + 2):
        counts = histogram(groups, k)
        assert counts == {c: len(x) for (t, c), x in brute.items() if t == k}
        for c, count in counts.items():
            produced = {frozenset(unrank(groups, k, c, i)) for i in range(count)}
            assert produced == brute[k, c]
            with pytest.raises(ValueError):
                unrank(groups, k, c, count)


def test_scalable_constructor_matches_complete_index():
    rng = Random(2)
    for s in range(8):
        counts = layer_counts(s)
        for t in range(s * (s - 1) + 2):
            optimum = max((c for k, c in counts if k == t), default=None)
            best, sample = best_support((s,), t)
            assert best == optimum
            if best is None:
                continue
            assert sample(rng) == (t,)
            realized = realize_layer(tuple(map(str, range(s))), t, rng)
            assert t == len(realized) == len(set(realized))
            assert Counter(v for _, v in realized) == Counter(v for v, _ in realized)
            assert all(u != v for u, v in realized)
            assert len({u for u, _ in realized}) == best
    for sizes in product(range(4), repeat=4):
        groups = tuple(tuple(map(str, range(s))) for s in sizes)
        for t in range(sum(s * (s - 1) for s in sizes) + 1):
            goal = max(histogram(groups, t), default=None)
            best, draw = best_support(sizes, t)
            assert best == goal
            if best is not None:
                allocation = draw(rng)
                assert sum(allocation) == t
                assert sum(map(min, sizes, allocation)) == best


def test_oversized_exact_index_is_refused_and_ranks_do_not_repeat():
    with pytest.raises(ValueError):
        layer_counts(12)
    for total in [1, 2, 5, 100, 1234567890987654321]:
        order = list(rank_order(total, 1, "test", 120))
        assert len(order) == len(set(order)) == min(total, 120)
        assert order == list(rank_order(total, 1, "test", 120))


def test_non_normal_balanced_broadcast_has_exact_metrics():
    config = OODAConfiguration(1, 4, 1, 1)
    star = [("OBS1", v) for v in config.canonical_nodes[1:]]
    arcs = [
        ("ORI1", "ORI2"),
        ("ORI2", "ORI3"),
        ("ORI3", "ORI1"),
        ("ORI1", "ORI4"),
        ("ORI4", "ORI1"),
    ]
    condition = GenerationCondition(7, config, len(star) + len(arcs))
    proof = certify(condition, star + arcs)
    assert proof["covered"] == 4
    L = np.eye(6)
    nodes = config.canonical_nodes[1:]
    for u, v in arcs:
        i, j = nodes.index(v), nodes.index(u)
        L[i, i] += 1
        L[i, j] -= 1
    assert not np.allclose(L @ L.T, L.T @ L)
    assert svdvals(expm(-proof["T"] * L))[0] == pytest.approx(0.02)
    P = solve_continuous_lyapunov(L.T, np.eye(6))
    assert np.linalg.eigvalsh(P)[-1] == pytest.approx(proof["J"])
    assert certify(condition, star + arcs[:-1] + [("ORI2", "ORI4")]) is None


@pytest.mark.parametrize(
    "n,m,k",
    [(10, 13, 4), (10, 15, 4), (10, 17, 4), (21, 25, 6), (21, 35, 6), (21, 50, 6)],
)
def test_paired_examples(n, m, k):
    args = (3, 3, 2, 2) if n == 10 else (6, 5, 5, 5)
    a = generate(args, m, target=k)
    assert a == generate(args, m, target=k)
    assert a["status"] == "target_k_reached"
    rows = a["strict_rows"]
    assert len({r["topology_id"] for r in rows}) == k
    assert all(
        r["strictly_verified"] and r["task_qualified"] and r["certificate"]
        for r in rows
    )
    if m == 17:
        assert a["plan"]["counts_by_support"] == {"8": "3", "7": "9", "5": "3"}
        assert a["all_bounds_count"] == 3


def test_enforces_limits_and_budgets(tmp_path):
    with pytest.raises(ValueError):
        generate([1, 2, 2, True], 7)
    with pytest.raises(ValueError):
        generate([1, 2, 2, 2], 7, seed=False)
    with pytest.raises(ValueError):
        generate([1, 2, 2, 2], 7, task="typo")
    assert generate([1] * 4, 3)["status"] == "infeasible_r1_bound"
    m = len(generate_allowed_edges(OODAConfiguration(2, 1, 1, 1)))
    assert generate([2, 1, 1, 1], m)["status"] == "outside_root_free_domain"
    checkpoint = tmp_path / "checkpoint.json"
    a = generate([3, 3, 2, 2], 15, target=5, strict=2, checkpoint=checkpoint)
    assert a["status"] == "strict_evaluation_budget_reached"
    b = generate([3, 3, 2, 2], 15, target=5, strict=5, checkpoint=checkpoint)
    assert b == generate([3, 3, 2, 2], 15, target=5)
    with pytest.raises(ValueError):
        generate([3, 3, 2, 2], 15, target=5, seed=12, checkpoint=checkpoint)
    # No balanced broadcast exists, but this is not a model infeasibility proof.
    backup = generate([2, 2, 2, 2], 10)
    assert backup["plan"]["best_balanced_support"] is None
    assert backup["strict_evaluations"] > 0
    assert all(r["proposed_by"] == "balanced_core_sinks" for r in backup["strict_rows"])


def test_dense_large_layer_needs_no_exponential_index():
    result = generate([4, 8, 3, 3], 42, task="robust")
    assert result["plan"]["engine"] == "max_support_construction"
    assert result["plan"]["counts_by_support"] is None
    assert result["all_bounds_count"] == 4


def test_pair_index_against_independent_pair_deletion_on_every_small_balanced_graph():
    from topolab.balanced import strata
    from experiments.outages import bfs_reference

    for sizes in ((0, 4, 1, 1), (2, 3, 2, 1), (0, 3, 2, 2)):
        roles = (sizes[0] + 1, *sizes[1:])
        config = OODAConfiguration(*roles)
        groups = tuple(
            tuple(v for v in vs if v != "OBS1") for vs in config.nodes_by_layer.values()
        )
        star = tuple(("OBS1", v) for v in config.canonical_nodes[1:])
        for t in range(sum(s * (s - 1) for s in sizes) + 1):
            for (support, h), total in strata(groups, t).items():
                cond = GenerationCondition(sum(roles), config, len(star) + t)
                for rank in range(total):
                    arcs = star + unrank(groups, t, support, rank, pair_cuts=h)
                    bfs = bfs_reference(config.canonical_nodes, arcs, "OBS1")
                    certificate = certify(cond, arcs)
                    assert (
                        certificate["minimal_pair_count"]
                        == h
                        == bfs["minimal_pair_count"]
                    )
                    assert certificate["pair_safe"] == bfs["pair_safe"]


@pytest.mark.parametrize("m,expected", [(25, 40), (35, 420), (50, 1215)])
def test_tiebreak_uses_full_second_order_index(m, expected):
    r = generate([6, 5, 5, 5], m, target=6)
    assert all(row["certificate"]["pair_safe"] == expected for row in r["strict_rows"])


@pytest.mark.parametrize(
    "roles,k",
    [
        ([2] * 4, 10),
        ([2] * 4, 14),
        ([2] * 4, 17),
        ([3, 2, 2, 2], 16),
        ([3, 2, 2, 2], 20),
    ],
)
def test_balanced_core_with_sink_receivers(roles, k):
    result = generate(roles, k, seed=121399, target=3, cap=4)
    assert result["qualified_count"] == 3
    assert result["plan"]["sink_candidates"] > 0
    assert all(
        len(r["edges"]) == k and r["strictly_verified"] for r in result["strict_rows"]
    )
    assert all(
        r["certificate"] is None
        for r in result["strict_rows"]
        if r["proposed_by"] == "balanced_core_sinks"
    )
