import pytest
import pandas as pd
from lab import query
from repair import repair
from router import generate, validate_request, DATA
from verify import audit
from ooda_topology.property_discovery.feature_registry import (
    build_scalar_feature_registry,
)


def test_archived_graphs():
    audit()


def test_evidence():
    assert len(build_scalar_feature_registry()) == 150
    assert len(pd.read_parquet(DATA / "matched_pairs.parquet")) == 7624
    assert len(pd.read_parquet(DATA / "discovery_cases.parquet")) == 783
    assert query(6, 1)["matches"] == 20
    assert query(5, 1)["rows"] == []


@pytest.mark.parametrize("edges", [13, 15, 17])
def test_ten(edges):
    result = generate(
        dict(node_count=10, edge_budget=edges, task="fast_low_error", seed=110100)
    )
    assert result["qualified_count"] == result["strict_evaluations"] == 4
    assert all(len(r["edges"]) == edges for r in result["strict_rows"])


def test_scope():
    with pytest.raises(ValueError):
        validate_request(dict(node_count=21, edge_budget=35, task="balanced", seed=0))


@pytest.mark.parametrize("case", ["edge", "root", "follower", "extinction"])
def test_repair(case):
    rows = repair(case)["rows"]
    if case == "extinction":
        assert not rows
        return
    assert rows and all(r["cost"] == len(r["add"]) + len(r["remove"]) for r in rows)
    if case == "root":
        assert {r["root"] for r in rows} == {"OBS2", "OBS3"}
    if case == "edge":
        assert all(("OBS1", "ACT1") not in r["add"] for r in rows)
