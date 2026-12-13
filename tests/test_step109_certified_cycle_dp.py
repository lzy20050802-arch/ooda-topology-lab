from __future__ import annotations

from itertools import product
from math import log

import numpy as np
import pandas as pd
import pytest

from ooda_topology.core import OODAConfiguration, iter_ooda_configurations, validate_topology
from ooda_topology.cross_scale.budgeted_library import run_strict_library
from ooda_topology.cross_scale.capability_atlas import exact_configuration_id
from ooda_topology.cross_scale.certified_cycle_dp import (
    build_certified_cycle_pool, build_certified_multicycle_pool,
    plan_cycle_allocations,
)
from ooda_topology.cross_scale.cycle_union_certificate import certify_broadcast_cycle_union
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.cross_scale.simple_constructive import _structure
from ooda_topology.cross_scale.universal_model_bounds import universal_model_bounds
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def test_exact_role_allocation_dp_matches_brute_force_for_small_configurations():
    for n in (4, 5, 6):
        for configuration in iter_ooda_configurations(n):
            sizes = (configuration.observe - 1, configuration.orient,
                     configuration.decide, configuration.act)
            choices = [(0, *range(2, size + 1)) for size in sizes]
            for surplus in range(sum(sizes) + 1):
                condition = GenerationCondition(n, configuration, n - 1 + surplus)
                expected = tuple(values for values in product(*choices)
                                 if sum(values) == surplus)
                plan = plan_cycle_allocations(condition, materialize_limit=2)
                assert plan.total_count_exact == len(expected)
                assert plan.allocations == expected[:2]
                assert plan.truncated is (len(expected) > 2)


def test_certified_pool_rejects_only_its_structure_class_not_full_problem():
    condition = GenerationCondition(8, OODAConfiguration(2, 2, 2, 2), 10)
    pool = build_certified_cycle_pool(condition, count=4, seed=12)
    assert pool.status == "no_disjoint_cycle_allocation"
    assert pool.allocation_count_exact == 0
    assert pool.candidates == ()


def test_star_has_one_unique_identity_and_reports_natural_exhaustion():
    condition = GenerationCondition(4, OODAConfiguration(1, 1, 1, 1), 3)
    pool = build_certified_cycle_pool(condition, count=4, seed=12)
    assert pool.status == "unique_structure_exhausted"
    assert pool.attempted_proposals == 1
    assert len(pool.candidates) == 1


def test_exact_structure_count_and_rank_unrank_exhaustion():
    condition = GenerationCondition(8, OODAConfiguration(3, 2, 2, 1), 11)
    plan = plan_cycle_allocations(condition)
    assert plan.total_count_exact == 3
    assert plan.unique_structure_count_exact == 3
    pool = build_certified_cycle_pool(condition, count=4, seed=19)
    assert pool.status == "unique_structure_exhausted"
    assert pool.unique_structure_count_exact == 3
    assert len({item.topology_id for item in pool.candidates}) == 3


def test_exact_count_is_only_for_one_cycle_per_role_not_all_certified_graphs():
    condition = GenerationCondition(8, OODAConfiguration(1, 4, 1, 2), 11)
    plan = plan_cycle_allocations(condition)
    # Six Orient 4-cycles and six Orient/Act 2-cycle pairs are in this
    # subclass; three pairings of two Orient 2-cycles are only in the
    # broader structural certificate class.
    assert plan.unique_structure_count_exact == 12
    pool = build_certified_cycle_pool(condition, count=14, seed=10952)
    assert pool.status == "unique_structure_exhausted"
    assert len(pool.candidates) == 12
    root = condition.configuration.root_node
    broadcast = tuple((root, node) for node in condition.configuration.canonical_nodes
                      if node != root)
    orient = condition.configuration.nodes_by_layer["ORI"]
    two_cycles = (*broadcast, (orient[0], orient[1]), (orient[1], orient[0]),
                  (orient[2], orient[3]), (orient[3], orient[2]))
    assert certify_broadcast_cycle_union(condition, two_cycles) is not None
    expanded = build_certified_multicycle_pool(condition, count=16, seed=10952)
    assert expanded.status == "unique_structure_exhausted"
    assert expanded.unique_structure_count_exact == 15
    assert len({item.topology_id for item in expanded.candidates}) == 15
    assert all(certify_broadcast_cycle_union(condition, item.canonical_edges)
               is not None for item in expanded.candidates)
    assert {item.topology_id for item in pool.candidates}.issubset(
        {item.topology_id for item in expanded.candidates})


def test_explicit_attempt_limit_is_reported_without_duplicate_padding():
    condition = GenerationCondition(12, OODAConfiguration(3, 3, 3, 3), 17)
    pool = build_certified_cycle_pool(condition, count=4, seed=10951, attempt_limit=2)
    assert pool.status == "attempt_limit_reached"
    assert pool.attempted_proposals == 2
    assert len({item.topology_id for item in pool.candidates}) == 2
    small_class = GenerationCondition(8, OODAConfiguration(3, 2, 2, 1), 11)
    capped = build_certified_cycle_pool(small_class, count=4, seed=19, attempt_limit=1)
    assert capped.unique_structure_count_exact == 3
    assert capped.status == "attempt_limit_reached"
    assert len(capped.candidates) == 1


def test_large_scale_target_free_generation_keeps_exact_count_and_identity():
    condition = GenerationCondition(256, OODAConfiguration(64, 64, 64, 64), 383)
    pool = build_certified_cycle_pool(condition, count=16, seed=10956)
    assert pool.status == "target_count_reached"
    assert pool.allocation_count_exact > 0
    assert pool.unique_structure_count_exact >= 16
    assert len({item.topology_id for item in pool.candidates}) == 16
    for item in pool.candidates:
        assert len(item.canonical_edges) == 383
        assert len(item.topology_id) == 64


def test_certified_pool_is_deterministic_distinct_and_strictly_optimal_when_feasible():
    condition = GenerationCondition(12, OODAConfiguration(3, 3, 3, 3), 17)
    first = build_certified_cycle_pool(condition, count=4, seed=10951)
    second = build_certified_cycle_pool(condition, count=4, seed=10951)
    assert first.status == "target_count_reached"
    assert [item.topology_id for item in first.candidates] == [
        item.topology_id for item in second.candidates]
    assert len({item.topology_id for item in first.candidates}) == 4
    bound = universal_model_bounds(condition.node_count, condition.edge_budget)
    for item in first.candidates:
        established_identity = _structure(
            condition, item.canonical_edges, method="identity_cross_check",
            seed=10951, attempt=item.attempt_index,
        )
        assert item.topology_id == established_identity.topology_id
        assert item.canonical_edges == established_identity.canonical_edges
        assert validate_topology(condition.configuration, item.canonical_edges).is_root_reachable
        certificate = certify_broadcast_cycle_union(condition, item.canonical_edges)
        assert certificate is not None
        assert certificate.r1 == float(bound.r1_upper)
        assert certificate.settling_time == log(50)
        assert certificate.error_energy == .5
    evaluated = run_strict_library(
        condition, first.candidates, TaskProfile(), target_k=4,
        strict_budget=4, wall_clock_budget_seconds=30,
    )
    assert evaluated.strict_evaluations == 4
    for row in evaluated.strict_rows:
        assert row["strictly_verified"] is True
        assert row["R1"] == float(bound.r1_upper)
        assert abs(row["T_0.02_math"] - log(50)) < 1e-7
        assert abs(row["J_wc"] - .5) < 1e-8


def test_multicycle_pool_is_deterministic_and_uses_the_same_strict_gate():
    condition = GenerationCondition(12, OODAConfiguration(3, 3, 3, 3), 17)
    first = build_certified_multicycle_pool(condition, count=4, seed=10953)
    second = build_certified_multicycle_pool(condition, count=4, seed=10953)
    assert first.status == "target_count_reached"
    assert [item.topology_id for item in first.candidates] == [
        item.topology_id for item in second.candidates]
    assert len({item.topology_id for item in first.candidates}) == 4
    for item in first.candidates:
        assert item.topology_id == _structure(
            condition, item.canonical_edges, method="identity_cross_check",
            seed=10953, attempt=item.attempt_index,
        ).topology_id
        assert certify_broadcast_cycle_union(condition, item.canonical_edges)
    evaluated = run_strict_library(
        condition, first.candidates, TaskProfile(), target_k=4,
        strict_budget=4, wall_clock_budget_seconds=30,
    )
    assert evaluated.qualified_count == 4
    assert evaluated.strict_evaluations == 4
    assert all(row["strictly_verified"] for row in evaluated.strict_rows)


def test_multicycle_rank_unrank_exhausts_a_five_node_role_class():
    condition = GenerationCondition(9, OODAConfiguration(1, 5, 1, 2), 13)
    # One five-cycle/derangement on Orient gives 44 graphs; Orient
    # three-cycle plus the Act 2-cycle gives C(5,3)*2=20 more.
    pool = build_certified_multicycle_pool(condition, count=65, seed=10954)
    assert pool.status == "unique_structure_exhausted"
    assert pool.unique_structure_count_exact == 64
    assert len({item.topology_id for item in pool.candidates}) == 64


def test_invalid_pool_and_allocation_budgets_are_rejected():
    condition = GenerationCondition(8, OODAConfiguration(2, 2, 2, 2), 11)
    with pytest.raises(ValueError):
        plan_cycle_allocations(condition, materialize_limit=0)
    with pytest.raises(ValueError):
        build_certified_cycle_pool(condition, count=0, seed=1)
    with pytest.raises(ValueError):
        build_certified_cycle_pool(condition, count=4, seed=-1)


def test_dp_feasibility_matches_joint_bound_attainment_in_exact_four_to_six_data():
    path = ROOT / "data/exact456.parquet"
    columns = ["node_count", "configuration_id", "edge_budget",
               "single_edge_failure_retention_R1", "settling_time",
               "worst_case_error_energy"]
    frame = pd.read_parquet(path, columns=columns)
    frame = frame[frame.node_count <= 6].copy()
    upper = np.minimum(1, 2 * (frame.edge_budget - frame.node_count + 1)
                       / frame.edge_budget)
    frame["joint_bound"] = ((frame.single_edge_failure_retention_R1 >= upper - 1e-8)
                            & (frame.settling_time <= log(50) + 1e-6)
                            & (frame.worst_case_error_energy <= .5 + 1e-8))
    grouped = frame.groupby(["node_count", "configuration_id", "edge_budget"])
    checked = feasible = 0
    for n in (4, 5, 6):
        for configuration in iter_ooda_configurations(n):
            config_id = exact_configuration_id(configuration)
            budgets = frame.loc[(frame.node_count == n)
                                & (frame.configuration_id == config_id), "edge_budget"].unique()
            for m in budgets:
                condition = GenerationCondition(n, configuration, int(m))
                has_allocation = plan_cycle_allocations(condition).total_count_exact > 0
                archive_attains = bool(grouped.get_group((n, config_id, m)).joint_bound.any())
                assert has_allocation == archive_attains
                checked += 1
                feasible += has_allocation
    assert checked == 170
    assert feasible == 34
