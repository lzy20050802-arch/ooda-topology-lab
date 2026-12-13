"""Stable Step56 contracts for fault-aware topology reconfiguration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Final, Iterable

from ooda_topology.core import (
    Edge,
    LAYER_ORDER,
    OODAConfiguration,
    generate_allowed_edges,
    layer_of_node,
    validate_topology,
)
from ooda_topology.core.identity import normalize_edges
from ooda_topology.cross_scale.protocol import (
    EvaluationBudget,
    TaskPreset,
    TaskProfile,
)


FAULT_RECONFIGURATION_PROTOCOL_VERSION: Final[str] = (
    "fault-reconfiguration-protocol-1.0.0"
)
FAULT_SCENARIO_SCHEMA_VERSION: Final[str] = "fault-scenario-schema-1.0.0"
RECONFIGURATION_CANDIDATE_SCHEMA_VERSION: Final[str] = (
    "reconfiguration-candidate-schema-1.0.0"
)


class FailureKind(str, Enum):
    """Supported physical failure classes."""

    EDGE = "edge_failure"
    FOLLOWER_NODE = "follower_node_failure"
    ROOT_NODE = "root_node_failure"


class ScenarioStatus(str, Enum):
    """Mechanically checkable feasibility states before optimization."""

    READY = "ready_for_reconfiguration"
    NO_SURVIVING_OBSERVE = "no_surviving_observe"
    REQUIRED_LAYER_EMPTY = "required_ooda_layer_empty"
    NO_VIABLE_ROOT = "no_viable_root_under_permanent_failures"


def _reachable_nodes(
    nodes: tuple[str, ...],
    root_node: str,
    edges: tuple[Edge, ...],
) -> tuple[str, ...]:
    outgoing = {node: [] for node in nodes}
    for source, target in edges:
        outgoing[source].append(target)
    visited = {root_node}
    queue = [root_node]
    position = 0
    while position < len(queue):
        source = queue[position]
        position += 1
        for target in outgoing[source]:
            if target not in visited:
                visited.add(target)
                queue.append(target)
    return tuple(node for node in nodes if node in visited)


def _identity_payload(
    scenario_id: str,
    configuration: OODAConfiguration,
    surviving_nodes: tuple[str, ...],
    root_node: str,
    edges: tuple[Edge, ...],
) -> bytes:
    payload = {
        "scenario_id": scenario_id,
        "original_configuration": list(configuration.configuration_tuple),
        "surviving_nodes": list(surviving_nodes),
        "root_node": root_node,
        "edges": [list(edge) for edge in edges],
        "schema_version": RECONFIGURATION_CANDIDATE_SCHEMA_VERSION,
    }
    return json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class FaultScenario:
    """One immutable failure state derived from a legal normal topology.

    Node failures and edge failures are kept as separate scenario classes in v1.
    Multiple failed nodes or multiple failed edges are supported, but they may not
    be mixed in one scenario until a later version explicitly freezes that policy.
    """

    scenario_id: str
    original_configuration: OODAConfiguration
    original_edges: tuple[Edge, ...]
    failed_nodes: tuple[str, ...] = ()
    failed_edges: tuple[Edge, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be a non-empty string.")
        normalized_original = normalize_edges(
            self.original_configuration,
            self.original_edges,
        )
        if not validate_topology(
            self.original_configuration,
            normalized_original,
        ).is_root_reachable:
            raise ValueError("original_edges must describe a legal root-reachable topology.")

        canonical_nodes = self.original_configuration.canonical_nodes
        node_position = {node: index for index, node in enumerate(canonical_nodes)}
        if len(set(self.failed_nodes)) != len(self.failed_nodes):
            raise ValueError("failed_nodes must be distinct.")
        unknown_nodes = set(self.failed_nodes).difference(canonical_nodes)
        if unknown_nodes:
            raise ValueError(f"Unknown failed nodes: {sorted(unknown_nodes)!r}.")
        normalized_failed_nodes = tuple(
            sorted(self.failed_nodes, key=node_position.__getitem__)
        )

        normalized_failed_edges = normalize_edges(
            self.original_configuration,
            self.failed_edges,
        ) if self.failed_edges else ()
        if not set(normalized_failed_edges).issubset(normalized_original):
            raise ValueError("failed_edges must be edges present in the original topology.")
        if not normalized_failed_nodes and not normalized_failed_edges:
            raise ValueError("A fault scenario must contain at least one failure.")
        if normalized_failed_nodes and normalized_failed_edges:
            raise ValueError("Step56 v1 does not mix node and edge failures in one scenario.")

        object.__setattr__(self, "scenario_id", self.scenario_id.strip())
        object.__setattr__(self, "original_edges", normalized_original)
        object.__setattr__(self, "failed_nodes", normalized_failed_nodes)
        object.__setattr__(self, "failed_edges", normalized_failed_edges)

    @property
    def failure_kind(self) -> FailureKind:
        if self.failed_edges:
            return FailureKind.EDGE
        if self.original_configuration.root_node in self.failed_nodes:
            return FailureKind.ROOT_NODE
        return FailureKind.FOLLOWER_NODE

    @property
    def surviving_nodes(self) -> tuple[str, ...]:
        failed = set(self.failed_nodes)
        return tuple(
            node
            for node in self.original_configuration.canonical_nodes
            if node not in failed
        )

    @property
    def surviving_counts(self) -> dict[str, int]:
        counts = {layer: 0 for layer in LAYER_ORDER}
        for node in self.surviving_nodes:
            counts[layer_of_node(self.original_configuration, node)] += 1
        return counts

    @property
    def missing_required_layers(self) -> tuple[str, ...]:
        return tuple(
            layer
            for layer in LAYER_ORDER
            if self.surviving_counts[layer] == 0
        )

    @property
    def working_edges(self) -> tuple[Edge, ...]:
        survivors = set(self.surviving_nodes)
        failed_edges = set(self.failed_edges)
        return tuple(
            edge
            for edge in self.original_edges
            if edge[0] in survivors
            and edge[1] in survivors
            and edge not in failed_edges
        )

    @property
    def available_edges(self) -> tuple[Edge, ...]:
        survivors = set(self.surviving_nodes)
        failed_edges = set(self.failed_edges)
        return tuple(
            edge
            for edge in generate_allowed_edges(self.original_configuration)
            if edge[0] in survivors
            and edge[1] in survivors
            and edge not in failed_edges
        )

    @property
    def candidate_roots(self) -> tuple[str, ...]:
        original_root = self.original_configuration.root_node
        if original_root in self.surviving_nodes:
            return (original_root,)
        return tuple(
            node
            for node in self.surviving_nodes
            if layer_of_node(self.original_configuration, node) == "OBS"
        )

    @property
    def viable_root_candidates(self) -> tuple[str, ...]:
        if self.missing_required_layers:
            return ()
        required = set(self.surviving_nodes)
        return tuple(
            root
            for root in self.candidate_roots
            if set(
                _reachable_nodes(
                    self.surviving_nodes,
                    root,
                    self.available_edges,
                )
            ) == required
        )

    @property
    def status(self) -> ScenarioStatus:
        if self.surviving_counts["OBS"] == 0:
            return ScenarioStatus.NO_SURVIVING_OBSERVE
        if self.missing_required_layers:
            return ScenarioStatus.REQUIRED_LAYER_EMPTY
        if not self.viable_root_candidates:
            return ScenarioStatus.NO_VIABLE_ROOT
        return ScenarioStatus.READY

    @property
    def is_reconfiguration_feasible(self) -> bool:
        return self.status is ScenarioStatus.READY

    def to_payload(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "schema_version": FAULT_SCENARIO_SCHEMA_VERSION,
            "failure_kind": self.failure_kind.value,
            "original_configuration": list(
                self.original_configuration.configuration_tuple
            ),
            "original_root": self.original_configuration.root_node,
            "original_edges": [list(edge) for edge in self.original_edges],
            "failed_nodes": list(self.failed_nodes),
            "failed_edges": [list(edge) for edge in self.failed_edges],
            "surviving_nodes": list(self.surviving_nodes),
            "surviving_counts": dict(self.surviving_counts),
            "working_edges": [list(edge) for edge in self.working_edges],
            "candidate_roots": list(self.candidate_roots),
            "viable_root_candidates": list(self.viable_root_candidates),
            "status": self.status.value,
            "is_reconfiguration_feasible": self.is_reconfiguration_feasible,
            "roles_reassigned": False,
        }


@dataclass(frozen=True, slots=True)
class ReconfigurationCandidate:
    """One structurally valid reconfigured topology for a frozen scenario."""

    scenario: FaultScenario
    root_node: str
    reconstructed_edges: tuple[Edge, ...]

    def __post_init__(self) -> None:
        if not self.scenario.is_reconfiguration_feasible:
            raise ValueError("Cannot build a candidate for an infeasible scenario.")
        if self.root_node not in self.scenario.viable_root_candidates:
            raise ValueError("root_node is not an allowed viable root candidate.")
        normalized = normalize_edges(
            self.scenario.original_configuration,
            self.reconstructed_edges,
        )
        unavailable = set(normalized).difference(self.scenario.available_edges)
        if unavailable:
            raise ValueError(
                "reconstructed_edges contain failed-node or permanently failed edges."
            )
        reachable = _reachable_nodes(
            self.scenario.surviving_nodes,
            self.root_node,
            normalized,
        )
        if set(reachable) != set(self.scenario.surviving_nodes):
            raise ValueError("reconstructed topology is not reachable from root_node.")
        object.__setattr__(self, "reconstructed_edges", normalized)

    @property
    def added_edges(self) -> tuple[Edge, ...]:
        working = set(self.scenario.working_edges)
        return tuple(edge for edge in self.reconstructed_edges if edge not in working)

    @property
    def deleted_edges(self) -> tuple[Edge, ...]:
        reconstructed = set(self.reconstructed_edges)
        return tuple(edge for edge in self.scenario.working_edges if edge not in reconstructed)

    @property
    def reconstruction_cost(self) -> int:
        """Return C_rec = |E_f symmetric-difference E_r|."""

        return len(self.added_edges) + len(self.deleted_edges)

    @property
    def topology_id(self) -> str:
        return hashlib.sha256(
            _identity_payload(
                self.scenario.scenario_id,
                self.scenario.original_configuration,
                self.scenario.surviving_nodes,
                self.root_node,
                self.reconstructed_edges,
            )
        ).hexdigest()

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": RECONFIGURATION_CANDIDATE_SCHEMA_VERSION,
            "scenario_id": self.scenario.scenario_id,
            "topology_id": self.topology_id,
            "root_node": self.root_node,
            "reconstructed_edges": [list(edge) for edge in self.reconstructed_edges],
            "added_edges": [list(edge) for edge in self.added_edges],
            "deleted_edges": [list(edge) for edge in self.deleted_edges],
            "reconstruction_cost": self.reconstruction_cost,
            "edge_count": len(self.reconstructed_edges),
            "root_reachable": True,
            "roles_reassigned": False,
            "strict_metrics_required_before_release": True,
        }


@dataclass(frozen=True, slots=True)
class ReconfigurationRequest:
    """Fault scenario plus task preference and fair computation budget."""

    scenario: FaultScenario
    task_profile: TaskProfile = field(
        default_factory=lambda: TaskProfile(TaskPreset.BALANCED)
    )
    budget: EvaluationBudget = field(default_factory=EvaluationBudget)

    def to_payload(self) -> dict[str, object]:
        return {
            "protocol_version": FAULT_RECONFIGURATION_PROTOCOL_VERSION,
            "scenario": self.scenario.to_payload(),
            "task_profile": self.task_profile.to_payload(),
            "budget": self.budget.to_payload(),
        }


def build_candidate(
    scenario: FaultScenario,
    root_node: str,
    reconstructed_edges: Iterable[Edge],
) -> ReconfigurationCandidate:
    """Normalize and validate one candidate without evaluating R1/T/J."""

    return ReconfigurationCandidate(
        scenario=scenario,
        root_node=root_node,
        reconstructed_edges=tuple(reconstructed_edges),
    )


def fault_reconfiguration_protocol_payload() -> dict[str, object]:
    """Return the frozen machine-readable Step56 Phase-A research contract."""

    return {
        "protocol_version": FAULT_RECONFIGURATION_PROTOCOL_VERSION,
        "scenario_schema_version": FAULT_SCENARIO_SCHEMA_VERSION,
        "candidate_schema_version": RECONFIGURATION_CANDIDATE_SCHEMA_VERSION,
        "supported_failure_kinds": [kind.value for kind in FailureKind],
        "physical_constraints": {
            "surviving_node_roles_are_immutable": True,
            "normal_root": "OBS1",
            "root_handover_candidates": "surviving Observe nodes only",
            "empty_required_layer_is_infeasible_under_current_model": True,
            "normal_edges_may_be_deleted": True,
            "new_legal_edges_may_be_added": True,
            "final_edge_count_is_fixed": False,
        },
        "optimization_objectives": [
            {"name": "C_rec", "direction": "minimize"},
            {"name": "edge_count", "direction": "minimize"},
            {"name": "R1", "direction": "maximize"},
            {"name": "T_0.02_math", "direction": "minimize"},
            {"name": "J_wc", "direction": "minimize"},
        ],
        "reconstruction_cost": "|E_failure_state symmetric_difference E_reconstructed|",
        "online_route": [
            "fault_identification",
            "library_lookup",
            "task_and_reconstruction_cost_filter",
            "local_generation_if_needed",
            "proxy_or_ml_ranking",
            "limited_strict_evaluation",
            "release_verified_topology_and_root",
        ],
        "required_baselines": [
            "nearest_library_topology",
            "add_edges_only_repair",
            "from_scratch_same_budget_search",
            "legal_random_reconfiguration",
        ],
        "required_report_metrics": [
            "feasibility_and_success_rate",
            "C_rec",
            "edge_count",
            "strict_R1_T_J",
            "strict_evaluation_count",
            "wall_time",
            "multi_seed_stability",
        ],
        "strict_evaluator_is_final_authority": True,
        "proxy_or_ml_may_replace_strict_evaluation": False,
        "permanent_weighted_composite_score_allowed": False,
        "phase_a_scope": "protocol_and_structural_validation_only",
        "reconstruction_algorithm_complete": False,
        "fault_experiment_complete": False,
    }


__all__ = [
    "FAULT_RECONFIGURATION_PROTOCOL_VERSION",
    "FAULT_SCENARIO_SCHEMA_VERSION",
    "RECONFIGURATION_CANDIDATE_SCHEMA_VERSION",
    "FailureKind",
    "FaultScenario",
    "ReconfigurationCandidate",
    "ReconfigurationRequest",
    "ScenarioStatus",
    "build_candidate",
    "fault_reconfiguration_protocol_payload",
]
