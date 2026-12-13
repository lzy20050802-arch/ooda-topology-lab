from __future__ import annotations

from math import isclose, log

import pytest

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.budgeted_library import run_strict_library
from ooda_topology.cross_scale.cycle_union_certificate import certify_broadcast_cycle_union
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.cross_scale.simple_constructive import build_simple_pool


@pytest.mark.parametrize("n,configuration,m", [
    (9, (3, 2, 2, 2), 12),
    (12, (3, 3, 3, 3), 17),
    (32, (8, 8, 8, 8), 47),
    (64, (16, 16, 16, 16), 95),
])
def test_cycle_union_certificate_matches_common_strict_evaluator(n, configuration, m):
    condition = GenerationCondition(n, OODAConfiguration(*configuration), m)
    candidates = build_simple_pool(condition, method="balanced_cycle_first", count=4, seed=10920).candidates
    assert len(candidates) == 4
    certificates = [certify_broadcast_cycle_union(condition, item.canonical_edges)
                    for item in candidates]
    assert all(certificate is not None for certificate in certificates)
    evaluated = run_strict_library(condition, candidates, TaskProfile(), target_k=4,
                                   strict_budget=4, wall_clock_budget_seconds=30)
    for certificate, row in zip(certificates, evaluated.strict_rows, strict=True):
        assert certificate is not None
        assert certificate.survive_count == row["survive_count"]
        assert isclose(certificate.r1, row["R1"], abs_tol=1e-12)
        assert isclose(certificate.settling_time, row["T_0.02_math"], abs_tol=1e-6)
        assert isclose(certificate.error_energy, row["J_wc"], abs_tol=1e-8)
        assert isclose(certificate.settling_time, log(50.0), abs_tol=1e-12)


def test_certificate_rejects_other_legal_graphs_and_wrong_edge_count():
    condition = GenerationCondition(8, OODAConfiguration(2, 2, 2, 2), 14)
    candidate = build_simple_pool(condition, method="balanced_cycle_first", count=1, seed=10920).candidates[0]
    assert certify_broadcast_cycle_union(condition, candidate.canonical_edges) is None
    assert certify_broadcast_cycle_union(condition, candidate.canonical_edges[:-1]) is None


def test_task_threshold_uses_exact_rational_comparison():
    from fractions import Fraction

    from ooda_topology.cross_scale.protocol import TaskConstraints

    condition = GenerationCondition(9, OODAConfiguration(3, 2, 2, 2), 12)
    candidate = build_simple_pool(condition, method="balanced_cycle_first", count=1, seed=10920).candidates[0]
    certificate = certify_broadcast_cycle_union(condition, candidate.canonical_edges)
    assert certificate is not None
    passing = TaskProfile(constraints=TaskConstraints(minimum_r1=Fraction(2, 3)))
    failing = TaskProfile(constraints=TaskConstraints(minimum_r1=Fraction(7, 10)))
    assert certificate.task_qualified(passing)
    assert not certificate.task_qualified(failing)
