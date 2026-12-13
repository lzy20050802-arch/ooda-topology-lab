"""Task-qualified subset checks and a blocked-receiver extremal example."""

from itertools import product
from collections import Counter

import pytest

from ooda_topology.reconfiguration.protocol import FaultScenario
from topolab.common import TASKS, configuration, qualifies
from topolab.task_repair import task_candidate
from topolab.cuts import minimum_balanced
from topolab.recovery import scenarios, score


def _support_oracle(s):
    allowed = set(s.available_edges)
    star = {e for e in allowed if e[0] == "OBS1"}
    direct = {v for u, v in star}
    arcs = sorted(
        e
        for e in allowed
        if e[0] in direct
        and (e[1] not in direct or e[0][:3] == e[1][:3])
        and e[1] != "OBS1"
    )
    missing = set(s.surviving_nodes) - direct - {"OBS1"}
    best = {task: float("inf") for task in TASKS}
    for keep in product([0, 1], repeat=len(arcs)):
        extra = {a for a, x in zip(arcs, keep) if x}
        internal = {e for e in extra if e[1] in direct}
        incoming = Counter(v for _, v in internal)
        if incoming != Counter(u for u, _ in internal):
            continue
        for task in TASKS:
            if missing and len(extra - internal) < (
                3 if task == "fast_low_error" else 2
            ):
                continue
            if qualifies(
                len(extra) + len(incoming), len(star) + len(extra), 0, 0, task
            ):
                best[task] = min(best[task], len((star | extra) ^ set(s.working_edges)))
    return best


@pytest.mark.parametrize("missing", [False, True])
def test_integer_costs_against_all_admissible_subsets(missing):
    c = configuration([1, 2, 2, 2])
    star = tuple(("OBS1", v) for v in c.canonical_nodes[1:])
    other = (("ORI1", "ORI2"), ("ORI2", "ACT1"), ("ACT2", "ACT1"), ("DEC1", "DEC2"))
    failed = (("OBS1", "ACT1"),) if missing else (("ORI2", "ACT1"),)
    s = FaultScenario("grid", c, star + other, failed_edges=failed)
    costs = _support_oracle(s)
    for task in TASKS:
        item = task_candidate(s, "OBS1", task)
        assert item.reconstruction_cost == costs[task]
        assert task in score(item, "check")["qualifies"]
    full = minimum_balanced(s, "OBS1", full_retention=True)
    if missing:
        assert full is None
    else:
        assert score(full, "check")["R1"] == 1
        assert full.reconstruction_cost == 3


def test_a_blocked_receiver_still_meets_the_fast_profile():
    s = scenarios()["S88_N12_C091_edge"]
    item = task_candidate(s, "OBS1", "fast_low_error")
    row = score(item, "blocked")
    assert 3.912 < row["T"] < 4.2 and row["J"] < 0.65
    assert all(v != "OBS1" and u != "ACT1" for u, v in item.reconstructed_edges)
    assert not set(s.failed_edges) & set(item.reconstructed_edges)


def test_two_missing_receivers_skip_only_the_specialized_candidate():
    c = configuration([1, 2, 2, 2])
    star = tuple(("OBS1", v) for v in c.canonical_nodes[1:])
    s = FaultScenario("double", c, star, failed_edges=star[-2:])
    assert task_candidate(s, "OBS1", "balanced") is None
    from topolab.cuts import minimum_repair

    assert minimum_repair(s, "OBS1").candidate.reconstruction_cost == 2
