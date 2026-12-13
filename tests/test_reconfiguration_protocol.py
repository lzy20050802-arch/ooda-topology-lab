from __future__ import annotations

import pytest

from ooda_topology.core import OODAConfiguration
from ooda_topology.reconfiguration import (
    FailureKind,
    FaultScenario,
    ScenarioStatus,
    build_candidate,
    fault_reconfiguration_protocol_payload,
)


CONFIGURATION = OODAConfiguration(2, 2, 1, 1)
ORIGINAL_EDGES = (
    ("OBS1", "OBS2"),
    ("OBS1", "ORI1"),
    ("OBS2", "ORI2"),
    ("ORI1", "DEC1"),
    ("DEC1", "ACT1"),
)


def test_edge_failure_preserves_roles_and_original_root() -> None:
    scenario = FaultScenario(
        scenario_id="edge-001",
        original_configuration=CONFIGURATION,
        original_edges=ORIGINAL_EDGES,
        failed_edges=(("ORI1", "DEC1"),),
    )
    assert scenario.failure_kind is FailureKind.EDGE
    assert scenario.status is ScenarioStatus.READY
    assert scenario.candidate_roots == ("OBS1",)
    assert scenario.surviving_counts == {"OBS": 2, "ORI": 2, "DEC": 1, "ACT": 1}
    assert ("ORI1", "DEC1") not in scenario.available_edges
    assert scenario.to_payload()["roles_reassigned"] is False


def test_follower_failure_reduces_only_its_fixed_role_count() -> None:
    scenario = FaultScenario(
        scenario_id="follower-001",
        original_configuration=CONFIGURATION,
        original_edges=ORIGINAL_EDGES,
        failed_nodes=("ORI2",),
    )
    assert scenario.failure_kind is FailureKind.FOLLOWER_NODE
    assert scenario.surviving_counts == {"OBS": 2, "ORI": 1, "DEC": 1, "ACT": 1}
    assert scenario.status is ScenarioStatus.READY
    assert all("ORI2" not in edge for edge in scenario.working_edges)


def test_required_layer_extinction_is_reported_infeasible() -> None:
    scenario = FaultScenario(
        scenario_id="decide-extinct",
        original_configuration=CONFIGURATION,
        original_edges=ORIGINAL_EDGES,
        failed_nodes=("DEC1",),
    )
    assert scenario.status is ScenarioStatus.REQUIRED_LAYER_EMPTY
    assert scenario.missing_required_layers == ("DEC",)
    assert scenario.is_reconfiguration_feasible is False
    with pytest.raises(ValueError, match="infeasible scenario"):
        build_candidate(scenario, "OBS1", scenario.working_edges)


def test_root_failure_handover_is_limited_to_surviving_observe() -> None:
    scenario = FaultScenario(
        scenario_id="root-001",
        original_configuration=CONFIGURATION,
        original_edges=ORIGINAL_EDGES,
        failed_nodes=("OBS1",),
    )
    assert scenario.failure_kind is FailureKind.ROOT_NODE
    assert scenario.candidate_roots == ("OBS2",)
    assert scenario.viable_root_candidates == ("OBS2",)
    assert scenario.status is ScenarioStatus.READY
    reconstructed = (
        ("OBS2", "ORI1"),
        ("OBS2", "ORI2"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )
    candidate = build_candidate(scenario, "OBS2", reconstructed)
    assert candidate.root_node == "OBS2"
    assert candidate.reconstruction_cost == 1
    assert len(candidate.topology_id) == 64
    assert candidate.topology_id == build_candidate(
        scenario,
        "OBS2",
        tuple(reversed(reconstructed)),
    ).topology_id


def test_reconstruction_cost_counts_both_deletions_and_additions() -> None:
    scenario = FaultScenario(
        scenario_id="edge-002",
        original_configuration=CONFIGURATION,
        original_edges=ORIGINAL_EDGES,
        failed_edges=(("ORI1", "DEC1"),),
    )
    reconstructed = (
        ("OBS1", "OBS2"),
        ("OBS1", "ORI1"),
        ("OBS2", "ORI2"),
        ("ORI2", "DEC1"),
        ("DEC1", "ACT1"),
    )
    candidate = build_candidate(scenario, "OBS1", reconstructed)
    assert candidate.added_edges == (("ORI2", "DEC1"),)
    assert candidate.deleted_edges == ()
    assert candidate.reconstruction_cost == 1

    changed = build_candidate(
        scenario,
        "OBS1",
        (
            ("OBS1", "OBS2"),
            ("OBS1", "ORI1"),
            ("OBS1", "ORI2"),
            ("ORI2", "DEC1"),
            ("DEC1", "ACT1"),
        ),
    )
    assert changed.reconstruction_cost == 3


def test_failed_edge_cannot_be_silently_reused() -> None:
    scenario = FaultScenario(
        scenario_id="edge-003",
        original_configuration=CONFIGURATION,
        original_edges=ORIGINAL_EDGES,
        failed_edges=(("ORI1", "DEC1"),),
    )
    with pytest.raises(ValueError, match="permanently failed edges"):
        build_candidate(scenario, "OBS1", ORIGINAL_EDGES)


def test_protocol_freezes_claim_and_evaluation_boundaries() -> None:
    payload = fault_reconfiguration_protocol_payload()
    assert payload["physical_constraints"]["surviving_node_roles_are_immutable"] is True
    assert payload["physical_constraints"]["normal_edges_may_be_deleted"] is True
    assert payload["physical_constraints"]["new_legal_edges_may_be_added"] is True
    assert payload["strict_evaluator_is_final_authority"] is True
    assert payload["proxy_or_ml_may_replace_strict_evaluation"] is False
    assert payload["reconstruction_algorithm_complete"] is False


def test_scenario_rejects_ambiguous_or_invalid_failures() -> None:
    with pytest.raises(ValueError, match="at least one failure"):
        FaultScenario("empty", CONFIGURATION, ORIGINAL_EDGES)
    with pytest.raises(ValueError, match="does not mix"):
        FaultScenario(
            "mixed",
            CONFIGURATION,
            ORIGINAL_EDGES,
            failed_nodes=("ORI2",),
            failed_edges=(("ORI1", "DEC1"),),
        )
    with pytest.raises(ValueError, match="present in the original"):
        FaultScenario(
            "new-link",
            CONFIGURATION,
            ORIGINAL_EDGES,
            failed_edges=(("ORI2", "DEC1"),),
        )
