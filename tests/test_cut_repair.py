"""Independent subset optimization, handovers, and counterexamples to shortcut bounds."""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from collections import Counter
from random import Random

import networkx as nx
import pytest

from ooda_topology.core import OODAConfiguration, generate_allowed_edges
from ooda_topology.reconfiguration.protocol import FaultScenario
from topolab.common import case_from_dict
from topolab.cuts import minimum_balanced, minimum_repair, verify_minimum
from topolab.recovery import recover, scenarios


def _reachable(nodes, edges, root):
    reached = {root}
    for _ in nodes:
        reached.update(v for u, v in edges if u in reached)
    return reached == set(nodes)


def _subset_oracle(s, root):
    nodes = s.surviving_nodes
    work = set(s.working_edges)
    legal = [e for e in s.available_edges if e[1] != root]
    values = [None] * 3
    for n in range(len(nodes) - 1, len(legal) + 1):
        for arcs in combinations(legal, n):
            if not _reachable(nodes, arcs, root):
                continue
            cost = len(work.symmetric_difference(arcs))
            values[0] = cost if values[0] is None else min(values[0], cost)
            if not all((root, v) in arcs for v in nodes if v != root):
                continue
            incoming = Counter(v for u, v in arcs if u != root)
            outgoing = Counter(u for u, v in arcs if u != root)
            if incoming != outgoing:
                continue
            values[1] = cost if values[1] is None else min(values[1], cost)
            if len(incoming) == len(nodes) - 1:
                values[2] = cost if values[2] is None else min(values[2], cost)
    return values


def test_subset_oracle_on_all_4_node_failures():
    c = OODAConfiguration(1, 1, 1, 1)
    legal = generate_allowed_edges(c)
    runs = 0
    for size in range(3, len(legal) + 1):
        for original in combinations(legal, size):
            if not _reachable(c.canonical_nodes, original, "OBS1"):
                continue
            for failure_count in (1, 2):
                for fail in combinations(original, failure_count):
                    s = FaultScenario("exact", c, original, failed_edges=fail)
                    oracle = _subset_oracle(s, "OBS1")[0]
                    if oracle is None:
                        assert not s.is_reconfiguration_feasible
                    else:
                        p = minimum_repair(s, "OBS1")
                        assert p.candidate.reconstruction_cost == oracle
                        assert verify_minimum(p.candidate, p.proof())
                    runs += 1
    assert runs > 100


def test_nested_cut_is_stronger_than_counting_initial_scc_sources():
    # The surviving OBS2 -> OBS3 edge and the failed OBS1 -> OBS2
    # require an indirect route via OBS3. One initially unreachable source SCC,
    # but two distinct additions. The old incoming root edge is also charged.
    c = OODAConfiguration(3, 1, 1, 1)
    edges = (
        ("OBS1", "OBS2"),
        ("OBS2", "OBS3"),
        ("OBS2", "OBS1"),
        ("OBS1", "ORI1"),
        ("OBS1", "DEC1"),
        ("OBS1", "ACT1"),
    )
    s = FaultScenario("nested", c, edges, failed_edges=(edges[0],))
    plan = minimum_repair(s, "OBS1")
    assert plan.candidate.reconstruction_cost == 3
    assert plan.candidate.deleted_edges == (("OBS2", "OBS1"),)
    assert list(map(set, plan.cuts)) == [{"OBS2"}, {"OBS2", "OBS3"}]
    assert set(plan.entries) == {("OBS3", "OBS2"), ("OBS1", "OBS3")}
    assert verify_minimum(plan.candidate, plan.proof())
    for key, val in [
        ("cuts", []),
        ("cost", 1),
        ("forced_removals", []),
        ("root", "OBS2"),
    ]:
        assert not verify_minimum(plan.candidate, dict(plan.proof(), **{key: val}))
    bad = deepcopy(plan.proof())
    bad["cuts"][1] = bad["cuts"][0]
    assert not verify_minimum(plan.candidate, bad)


def test_circulation_and_cut_oracles_on_root_handover_and_faults():
    rng = Random(132)
    for roles in ((3, 1, 1, 1), (2, 2, 1, 1), (1, 3, 1, 1)):
        c = OODAConfiguration(*roles)
        star = {("OBS1", v) for v in c.canonical_nodes[1:]}
        other = sorted(set(generate_allowed_edges(c)) - star)
        for i in range(10):
            edges = tuple(sorted(star | set(rng.sample(other, i % len(other)))))
            s = FaultScenario(
                "node",
                c,
                edges,
                failed_nodes=(c.canonical_nodes[i % len(c.canonical_nodes)],),
            )
            for root in s.viable_root_candidates:
                actual = [minimum_repair(s, root).candidate.reconstruction_cost]
                for full in [False, True]:
                    p = minimum_balanced(s, root, full_retention=full)
                    actual.append(p.reconstruction_cost if p else None)
                assert actual == _subset_oracle(s, root)


def test_minima_match_independent_edmonds_on_all_archived_roots():
    count = 0
    for s in scenarios().values():
        for root in s.viable_root_candidates:
            work = set(s.working_edges)
            graph = nx.DiGraph()
            graph.add_nodes_from(s.surviving_nodes)
            for edge in s.available_edges:
                if edge[1] != root:
                    graph.add_edge(*edge, weight=int(edge not in work))
            tree = nx.minimum_spanning_arborescence(graph)
            cost = sum(v == root for _, v in work) + sum(
                d["weight"] for _, _, d in tree.edges(data=True)
            )
            plan = minimum_repair(s, root)
            assert cost == plan.candidate.reconstruction_cost
            assert verify_minimum(plan.candidate, plan.proof())
            count += 1
    assert count == 26


def test_handover_and_ranked_choices():
    s = scenarios()["S88_N14_C185_root"]
    result = recover(s, budget=6)
    assert [p["cost"] for p in result["proofs"]] == [5, 3, 5]
    assert [r["root"] for r in result["rows"][:3]] == list(s.viable_root_candidates)
    assert result["minimum_cost"] == result["best_observed_cost"] == 3
    assert all(row["strict"] for row in result["rows"])
    assert any(row["on_sample_front"] for row in result["rows"])
    with pytest.raises(ValueError):
        recover(s, budget=2)


@pytest.mark.parametrize(
    "failed,expected",
    [
        ({"failed_nodes": ["OBS1"]}, "no_surviving_observe"),
        ({"failed_nodes": ["ACT1"]}, "required_ooda_layer_empty"),
        (
            {"failed_edges": [["OBS1", "ORI1"]]},
            "no_viable_root_under_permanent_failures",
        ),
    ],
)
def test_no_solution_is_an_explicit_state(failed, expected):
    payload = dict(
        roles=[1, 1, 1, 1],
        edges=[["OBS1", v] for v in ("ORI1", "DEC1", "ACT1")],
        **failed,
    )
    r = recover(case_from_dict(payload))
    assert r["status"] == expected
    assert not r["rows"] and r["minimum_cost"] is None
    with pytest.raises(ValueError):
        case_from_dict(dict(payload, T=3.91))
