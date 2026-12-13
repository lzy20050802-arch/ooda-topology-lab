"""Fixed roles, root fairness, deletion cost, and numerical compatibility."""

import pytest

from ooda_topology.core import OODAConfiguration
from ooda_topology.reconfiguration.library_first import evaluate_reconfiguration_strict
from ooda_topology.reconfiguration.protocol import FaultScenario
from ooda_topology.reconfiguration.step88_simple_repair import (
    build_transparent_repair_pool, evaluate_repair_certified,
)


def _scenario(failed):
    configuration = OODAConfiguration(3, 2, 2, 2)
    edges = tuple(("OBS1", node) for node in configuration.canonical_nodes if node != "OBS1")
    return FaultScenario("synthetic_step88", configuration, edges, failed_nodes=(failed,))


@pytest.mark.parametrize("method", ["degree_first_repair", "simple_star_repair"])
@pytest.mark.parametrize("failed", ["OBS1", "ACT1"])
def test_transparent_fault_pool_all_roots_roles_and_cost(method, failed):
    scenario = _scenario(failed)
    pool = build_transparent_repair_pool(scenario, method=method, seed=2, candidate_cap=24)
    assert {item.root_node for item in pool[:len(scenario.viable_root_candidates)]} == set(
        scenario.viable_root_candidates)
    assert len({item.topology_id for item in pool}) == len(pool)
    assert pool == build_transparent_repair_pool(scenario, method=method, seed=2, candidate_cap=24)
    for item in pool:
        assert all(edge[1] != item.root_node for edge in item.reconstructed_edges)
        assert failed not in {node for edge in item.reconstructed_edges for node in edge}
        assert item.reconstruction_cost == len(set(scenario.working_edges) ^ set(item.reconstructed_edges))


def test_fault_certified_truth_matches_original_solver():
    scenario = _scenario("OBS1")
    pool = build_transparent_repair_pool(scenario, method="simple_star_repair", candidate_cap=4)
    for item in pool[:2]:
        new, _ = evaluate_repair_certified(item)
        old = evaluate_reconfiguration_strict(item)
        assert new.retention == old.r1
        assert new.energy == pytest.approx(old.worst_case_error_energy, abs=1e-10)
        assert new.settling_time <= old.settling_time+1e-10
        assert old.settling_time-new.settling_time < 1e-6


def test_required_layer_extinction_is_not_repaired_by_role_reassignment():
    configuration = OODAConfiguration(2, 1, 1, 1)
    edges = tuple(("OBS1", n) for n in configuration.canonical_nodes if n != "OBS1")
    scenario = FaultScenario("synthetic_extinction", configuration, edges, failed_nodes=("ACT1",))
    with pytest.raises(ValueError, match="Model-infeasible"):
        build_transparent_repair_pool(scenario, method="simple_star_repair")
