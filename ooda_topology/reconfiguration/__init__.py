"""Fault-aware topology reconfiguration contracts and algorithms."""

from ooda_topology.reconfiguration.protocol import (
    FAULT_RECONFIGURATION_PROTOCOL_VERSION,
    FAULT_SCENARIO_SCHEMA_VERSION,
    RECONFIGURATION_CANDIDATE_SCHEMA_VERSION,
    FailureKind,
    FaultScenario,
    ReconfigurationCandidate,
    ReconfigurationRequest,
    ScenarioStatus,
    build_candidate,
    fault_reconfiguration_protocol_payload,
)
from ooda_topology.reconfiguration.freeze import (
    STEP56_PROTOCOL_FREEZE_VERSION,
    STEP56_SOURCE_ARTIFACTS,
    freeze_step56_protocol,
)

__all__ = [
    "FAULT_RECONFIGURATION_PROTOCOL_VERSION",
    "FAULT_SCENARIO_SCHEMA_VERSION",
    "RECONFIGURATION_CANDIDATE_SCHEMA_VERSION",
    "FailureKind",
    "FaultScenario",
    "ReconfigurationCandidate",
    "ReconfigurationRequest",
    "ScenarioStatus",
    "STEP56_PROTOCOL_FREEZE_VERSION",
    "STEP56_SOURCE_ARTIFACTS",
    "build_candidate",
    "fault_reconfiguration_protocol_payload",
    "freeze_step56_protocol",
]
