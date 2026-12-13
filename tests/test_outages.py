from itertools import combinations, permutations
from random import Random

import pytest

from experiments.outages import bfs_reference, shared_fields
from topolab.outages import analyze, outages


def _lost(nodes, edges, root, indices):
    available = [e for i, e in enumerate(edges) if i not in indices]
    reached = {root}
    for _ in range(len(nodes)):
        reached |= {v for u, v in available if u in reached}
    return [v for v in nodes if v not in reached]


def test_all_four_vertex_digraphs_with_arbitrary_labels_and_cycles():
    nodes = list("dabc")
    possible = list(permutations(nodes, 2))
    graphs = 0
    for count in range(3, 13):
        for edges in combinations(possible, count):
            if _lost(nodes, edges, "a", []):
                continue
            expected = bfs_reference(nodes, edges, "a")
            actual = outages(nodes, edges, "a", block_bits=max(8, len(edges)))
            assert shared_fields(actual) == expected
            for w in actual["critical_singles"] + actual["minimal_pair_examples"]:
                assert w["unreachable"] == _lost(nodes, edges, "a", w["indices"])
            graphs += 1
    assert graphs == 2432


@pytest.mark.parametrize("n", [3, 6, 10, 23])
def test_blocking_cannot_change_result(n):
    nodes = list(map(str, range(n)))
    rng = Random(n)
    tree = list(zip(nodes, nodes[1:]))
    other = sorted(set(permutations(nodes, 2)) - set(tree))
    for m in range(0, len(other) + 1, max(1, len(other) // 4)):
        edges = tree + rng.sample(other, m)
        one = outages(nodes, edges, nodes[0], block_bits=len(edges))
        many = outages(nodes, edges, nodes[0])
        assert one == many
        if n < 12:
            assert shared_fields(one) == bfs_reference(nodes, edges, nodes[0])


def test_robust_singles_can_hide_fragile_pairs():
    edges = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("b", "c"), ("c", "b")]
    r = outages(list("abcd"), edges, "a")
    assert r["R1"] == 1 and r["R2"] == 11 / 15
    assert r["minimal_pair_count"] == 4
    assert r["minimal_pair_examples"][0]["unreachable"] == ["b", "c", "d"]
    assert sum(r["pair_participation"]) == 8


def test_singletons_and_root_incoming_are_charged_correctly():
    arcs = [("OBS1", v) for v in ("OBS2", "ORI1", "DEC1", "ACT1")] + [("OBS2", "OBS1")]
    r = analyze([2, 1, 1, 1], arcs)
    assert r["single_safe"] == 1
    assert r["minimal_pair_count"] == 0 and r["pair_safe"] == 0
    assert r["J"] == pytest.approx(0.5)
    assert r["T"] == pytest.approx(3.912023005, abs=1e-7)
    with pytest.raises(ValueError):
        analyze([2, 1, 1, 1], arcs + [("ACT1", "ORI1")])


@pytest.mark.parametrize(
    "bad",
    [
        [("a", "b"), ("a", "b")],
        [("b", "c"), ("c", "b")],
        [("a", "c"), ("b", "b")],
        [("a", "b"), ("a", "z")],
    ],
)
def test_invalid_graph_is_rejected(bad):
    with pytest.raises(ValueError):
        outages(list("abc"), bad, "a")
