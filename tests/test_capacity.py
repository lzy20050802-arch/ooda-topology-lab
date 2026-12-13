"""Inverse design, gaps in feasible budgets and the exact counting domain."""

import json
from math import prod

import pytest

from topolab.capacity import capacity, factor
from topolab.api import dispatch
from topolab.__main__ import main
from topolab.families import families


def test_only_one_budget_can_supply_eight_types(capsys):
    main(["capacity", "--roles", "3", "3", "2", "2", "--target", "8"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["minimum_edges"] == 15
    assert plan["feasible"] == [15]
    assert [p["families"] for p in plan["budgets"]] == [
        0,
        0,
        4,
        1,
        7,
        3,
        8,
        3,
        7,
        1,
        4,
        0,
        1,
    ]
    assert families(plan["roles"], 15, target=8)["qualified_count"] == 8


@pytest.mark.parametrize("task", ["fast_low_error", "balanced", "robust"])
def test_capacity_agrees_with_strict_generation_at_each_small_budget(task):
    roles = [3, 3, 2, 2]
    result = dispatch("capacity", dict(roles=roles, target=4, task=task))
    for row in result["budgets"]:
        actual = families(roles, row["edges"], task=task, target=16)
        assert row["families"] == actual["qualified_count"]
        assert row["labels"] == sum(
            int(x["multiplicity"]) for x in actual["strict_rows"]
        )


def test_empty_class_and_exact_integer_limit():
    no = capacity([1, 1, 1, 1])
    assert no["minimum_edges"] is None and not no["feasible"]
    labels = [sum(x[3] for x in factor(i)) for i in range(6)]
    assert prod([max(labels)] * 4) < 2**53
    with pytest.raises(ValueError, match="at most"):
        capacity([7, 2, 2, 2])
    with pytest.raises(ValueError):
        capacity([3, 2, 2, 1], target=0)
