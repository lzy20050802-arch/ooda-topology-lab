"""The exact threshold must not be rejected due to 1-b/m float cancellation."""

from fractions import Fraction

import pytest

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskConstraints, TaskPreset, TaskProfile
from ooda_topology.cross_scale.task_redundancy import generate_task_library as frozen_service
from ooda_topology.cross_scale.task_redundancy_service_v1_1 import exact_r1_upper_bound, generate_task_library


def test_exact_rational_boundary_is_feasible_and_above_boundary_is_not():
    c = GenerationCondition(10, OODAConfiguration(1, 1, 1, 7), 10)
    profile = TaskProfile(preset=TaskPreset.HIGH_ROBUSTNESS,
                          constraints=TaskConstraints(minimum_r1=Fraction(1, 5)))
    assert exact_r1_upper_bound(c) == Fraction(1, 5)
    value = generate_task_library(c, task_profile=profile, candidate_cap=12, strict_budget=4)
    assert value["status"] == "feasible_found" and value["strict_evaluations"] == 4
    assert value["necessary_R1_upper_fraction"] == [1, 5]
    above = TaskProfile(constraints=TaskConstraints(minimum_r1=Fraction(200001, 1000000)))
    assert generate_task_library(c, task_profile=above)["status"] == "model_constraint_infeasible"


@pytest.mark.parametrize("counts,m,preset,r1,t,j", [
    ((1, 1, 1, 1), 5, TaskPreset.FAST_SETTLING, Fraction(35, 100), 4.2, .65),
    ((2, 2, 2, 2), 10, TaskPreset.FAST_SETTLING, Fraction(35, 100), 4.2, .65),
    ((3, 4, 5, 6), 26, TaskPreset.BALANCED, Fraction(65, 100), 4.8, .8),
])
def test_new_service_preserves_frozen_candidate_ranks_and_real_metrics(counts, m, preset, r1, t, j):
    c = GenerationCondition(sum(counts), OODAConfiguration(*counts), m)
    profile = TaskProfile(preset=preset, constraints=TaskConstraints(
        minimum_r1=r1, maximum_settling_time=t, maximum_error_energy=j))
    kwargs = {"task_profile": profile, "candidate_cap": 12, "strict_budget": 4, "seed": 9201}
    old, new = frozen_service(c, **kwargs), generate_task_library(c, **kwargs)
    assert old["status"] == new["status"]
    assert old["rows"] == new["rows"]
    assert old["family_membership"] == new["family_membership"]
