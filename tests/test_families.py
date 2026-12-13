"""Structural diversity, independent orbit counts and no fallback duplication."""

from collections import Counter
from itertools import product
import json

import pytest

from experiments.check_families import burnside
from topolab.api import dispatch
from topolab.balanced import strata
from topolab.common import configuration
from topolab.families import catalogue, counts, decode, families, family_key
from topolab.__main__ import main


@pytest.mark.parametrize("size", range(6))
def test_permutation_fixed_point_counts_and_label_weights(size):
    local = catalogue(size)
    frequency = Counter()
    weighted = {}
    for (k, c, h), items in local.items():
        frequency[k] += len(items)
        weighted[(k, c, h)] = sum(n for mask, n in items)
    assert frequency == burnside(size)
    for k in range(size * (size - 1) + 1):
        assert {(c, h): n for (x, c, h), n in weighted.items() if x == k} == strata(
            (tuple(str(i) for i in range(size)),), k
        )


def test_each_family_and_weight_on_tiny_layers():
    roles = [3, 3, 2, 2]
    groups = tuple(
        tuple(v for v in g if v != "OBS1")
        for g in configuration(roles).nodes_by_layer.values()
    )
    star = [("OBS1", v) for g in groups for v in g]
    legal = [(u, v) for g in groups for u, v in product(g, repeat=2) if u != v]
    full = Counter()
    for bits in range(1 << len(legal)):
        arcs = [e for i, e in enumerate(legal) if bits & (1 << i)]
        if Counter(u for u, v in arcs) != Counter(v for u, v in arcs):
            continue
        full[family_key(roles, star + arcs)] += 1
    witness = {}
    for level, (n, weight) in counts(tuple(map(len, groups))).items():
        subtotal = 0
        for rank in range(n):
            ext, key, multiple = decode(groups, level, rank)
            assert key not in witness and family_key(roles, star + list(ext)) == key
            witness[key] = multiple
            subtotal += multiple
        assert subtotal == weight
        with pytest.raises(ValueError):
            decode(groups, level, n)
    assert witness == full


def test_the_best_three_labelled_graphs_collapse_to_one_structure():
    output = families([3, 3, 2, 2], 17, target=8)
    assert output["status"] == "balanced_family_shortage"
    assert output["plan"]["qualified_families"] == "7"
    assert output["plan"]["qualified_labels"] == "15"
    rows = output["strict_rows"]
    assert output["all_bounds_count"] == 1
    assert len(rows) == len({r["family_id"] for r in rows}) == 7
    assert sum(int(r["multiplicity"]) for r in rows) == 15
    assert all(r["task_qualified"] for r in rows)


def test_role_swaps_and_domain():
    rows = families([3, 3, 2, 2], 17)["strict_rows"]
    edges = rows[0]["edges"]
    rename = {"ORI1": "ORI2", "ORI2": "ORI1"}
    other = [(rename.get(u, u), rename.get(v, v)) for u, v in reversed(edges)]
    assert family_key([3, 3, 2, 2], other) == rows[0]["family_id"]
    assert family_key([3, 3, 2, 2], other) != rows[1]["family_id"]
    with pytest.raises(ValueError, match="within-role"):
        family_key([3, 3, 2, 2], edges + [["ORI3", "ACT1"]])
    with pytest.raises(ValueError, match="at most"):
        families([6, 6, 5, 5], 51)
    assert not families([1, 1, 1, 1], 3)["strict_rows"]


def test_large_layer_product_and_downstream_cli(tmp_path, capsys):
    result = dispatch("families", dict(roles=[6, 5, 5, 5], edges=50, target=6))
    first = result["plan"]["strata"][0]
    assert first["families"] == "28498" and first["labels"] == "1608682830336"
    assert result["qualified_count"] == result["all_bounds_count"] == 6
    out = tmp_path / "families.json"
    main(["families", "--roles", "3", "3", "2", "2", "--edges", "17", "-o", str(out)])
    capsys.readouterr()
    main(["analyze", str(out), "--index", "3"])
    assert json.loads(capsys.readouterr().out)["single_safe"] == 15
