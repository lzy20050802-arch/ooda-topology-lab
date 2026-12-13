"""Check the budget frontier against unrestricted replacements and direct solves."""

from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest

from topolab.__main__ import main
from topolab.api import dispatch
from topolab.common import case_from_dict, ROOT
from topolab.hardening import _inverse, _updated, harden
from topolab.recovery import scenarios
from topolab.retention import tradeoff


def unrestricted(s, max_cost):
    """Allow arbitrary deletions as well as additions. No optimizer or degree bound."""
    best = {}
    for root in s.viable_root_candidates:
        allowed = [e for e in s.available_edges if e[1] != root]

        def reachable(edges):
            seen = {root}
            for _ in s.surviving_nodes:
                seen.update(v for u, v in edges if u in seen)
            return len(seen) == len(s.surviving_nodes)

        for size in range(len(s.surviving_nodes) - 1, len(allowed) + 1):
            for edges in combinations(allowed, size):
                cost = len(set(edges) ^ set(s.working_edges))
                if cost > max_cost or not reachable(edges):
                    continue
                safe = sum(reachable(edges[:j] + edges[j + 1 :]) for j in range(size))
                rate = Fraction(safe, size)
                for budget in range(cost, max_cost + 1):
                    best[budget] = max(best.get(budget, 0), rate)
    return {k: float(v) for k, v in best.items()}


def shared_bridge():
    # ORI1 has two incoming arcs but one comes from inside the dependent cycle.
    return case_from_dict(
        dict(
            roles=[1, 2, 1, 1],
            edges=[
                ["OBS1", "ORI1"],
                ["ORI1", "ORI2"],
                ["ORI2", "ORI1"],
                ["ORI1", "DEC1"],
                ["DEC1", "ACT1"],
                ["OBS1", "ACT1"],
            ],
            failed_edges=[["OBS1", "ACT1"]],
        )
    )


@pytest.mark.parametrize("case", ["cycle", "nested", "late", "root"])
def test_budget_optimality_despite_optional_deletions(case):
    if case == "cycle":
        s = shared_bridge()
    elif case == "nested":
        s = case_from_dict(
            json.loads((ROOT / "examples" / "nested.json").read_text(encoding="utf-8"))
        )
    elif case == "late":
        s = case_from_dict(
            dict(
                roles=[1, 1, 1, 2],
                edges=[
                    ["OBS1", "ORI1"],
                    ["ORI1", "DEC1"],
                    ["DEC1", "ACT1"],
                    ["ACT1", "ACT2"],
                    ["ACT2", "ACT1"],
                ],
                failed_edges=[["DEC1", "ACT1"]],
            )
        )
    else:
        s = case_from_dict(
            dict(
                roles=[3, 1, 1, 1],
                edges=[
                    ["OBS1", "OBS2"],
                    ["OBS2", "OBS3"],
                    ["OBS3", "OBS2"],
                    ["OBS3", "ORI1"],
                    ["ORI1", "DEC1"],
                    ["OBS2", "ACT1"],
                ],
                failed_nodes=["OBS1"],
            )
        )
    output = tradeoff(s, max_cost=6)
    assert {p["budget"]: p["R1"] for p in output["frontier"]} == unrestricted(s, 6)
    assert all(p["exact"] for p in output["frontier"])
    if case == "cycle":
        p = output["roots"][0]["points"][0]
        assert p["method"] == "cuts" and p["rounds"] >= 2
        assert len(p["bridges"]) == 4 > p["lower_bridges"]


def test_rank_one_proposals_match_full_inverse():
    s = scenarios()["S88_N14_C185_root"]
    root = "OBS3"
    names = {v: i for i, v in enumerate(sorted(set(s.surviving_nodes) - {root}))}
    star = {(root, v) for v in names}
    work = {e for e in s.working_edges if e[1] != root}
    base = star | work
    # The old links retain most direct targets when one root arc is left out.
    base.remove((root, "ACT1"))
    moves = sorted(e for e in s.available_edges if e not in base and e[1] != root)
    assert any(u == root for u, v in moves)
    batch = _updated(names, _inverse(names, base), moves)
    expected = np.stack([_inverse(names, base | {e}) for e in moves])
    np.testing.assert_allclose(batch, expected, rtol=1e-11, atol=1e-12)


def test_robust_branch_proves_its_minimum_and_reports_all_misses():
    key = "S88_N14_C185_root"
    s = scenarios()[key]
    short = harden(s, max_cost=7)
    assert short["status"] == "outside_edit_limit" and short["rows"] == []
    answer = dispatch("harden", dict(scenario=key, budget=1))
    assert (
        answer["best_cost"] == answer["lower_bound"] == 8
        and answer["certified_minimum"]
    )
    row = answer["rows"][0]
    assert "robust" in row["qualifies"] and row["safe"] == 20 and row["m"] == 24
    assert row["T"] <= 6 and row["J"] <= 1
    other = harden(scenarios()["S88_N12_C091_edge"], budget=1)
    assert len(other["rows"]) == 1 and not other["certified_minimum"]
    assert other["best_cost"] is None and other["status"] == "no_witness"


def test_cli_tradeoff_and_extinction(tmp_path):
    output = tmp_path / "curve.json"
    main(
        [
            "tradeoff",
            "--scenario",
            "S88_N14_C185_root",
            "--max-cost",
            "7",
            "-o",
            str(output),
        ]
    )
    r = json.loads(Path(output).read_text(encoding="utf-8"))
    assert r["frontier"][-1]["upper"] == 18 / 23
    case = json.loads(
        (ROOT / "examples" / "extinction.json").read_text(encoding="utf-8")
    )
    assert harden(case_from_dict(case))["status"] == "no_viable_root"
    with pytest.raises(ValueError):
        dispatch("harden", dict(scenario=case, method="unknown"))
    with pytest.raises(ValueError):
        dispatch("tradeoff", dict(scenario=case, max_cost=-1))
