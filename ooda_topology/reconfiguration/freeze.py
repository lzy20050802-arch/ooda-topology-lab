"""Freeze and seal the Step56 Phase-A fault-reconfiguration contract."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Final, Mapping

from ooda_topology.core import OODAConfiguration
from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    fault_reconfiguration_protocol_payload,
)
from ooda_topology.search import sha256_file, write_json_atomic


STEP56_PROTOCOL_FREEZE_VERSION: Final[str] = "step56-protocol-freeze-1.0.0"
STEP56_SOURCE_ARTIFACTS: Final[tuple[str, ...]] = (
    "docs/CODEX_PROJECT_PROGRESS.md",
    "docs/STEP56_FAULT_RECONFIGURATION_PROTOCOL.md",
    "docs/exec-plans/active/step56_fault_reconfiguration.md",
    "scripts/build_step56_fault_reconfiguration_protocol_package.py",
    "scripts/freeze_step56_fault_reconfiguration_protocol.py",
    "scripts/install_step56_fault_reconfiguration_protocol.py",
    "src/ooda_topology/reconfiguration/__init__.py",
    "src/ooda_topology/reconfiguration/freeze.py",
    "src/ooda_topology/reconfiguration/protocol.py",
    "tests/test_reconfiguration_protocol.py",
)
STEP55_RELEASE_GATE: Final[str] = (
    "results/logs/step55_m55_8_release_gate_audit.json"
)
STEP55_UNIFIED_MANIFEST: Final[str] = (
    "results/logs/step55_unified_4_9_library_formal_v1_manifest.json"
)


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected one JSON object: {path}")
    return payload


def _verify_step55(root: Path) -> dict[str, str]:
    gate_path = root / STEP55_RELEASE_GATE
    manifest_path = root / STEP55_UNIFIED_MANIFEST
    gate = _read_json(gate_path)
    manifest = _read_json(manifest_path)
    if (
        gate.get("completion_status") != "complete"
        or gate.get("step55_normal_operation_phase_complete") is not True
        or gate.get("fault_reconfiguration_complete") is not False
        or gate.get("m55_8_complete") is not True
    ):
        raise RuntimeError("Step55 release gate is not the expected completed baseline.")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Step55 unified manifest has no artifact map.")
    if int(manifest.get("artifact_count", -1)) != len(artifacts):
        raise RuntimeError("Step55 unified manifest count is inconsistent.")
    for relative_path, expected_hash in artifacts.items():
        path = root / str(relative_path)
        if not path.is_file() or sha256_file(path) != str(expected_hash):
            raise RuntimeError(f"Step55 protected hash mismatch: {relative_path}")
    return {
        STEP55_RELEASE_GATE: sha256_file(gate_path),
        STEP55_UNIFIED_MANIFEST: sha256_file(manifest_path),
    }


def _example_scenarios() -> tuple[FaultScenario, ...]:
    configuration = OODAConfiguration(2, 2, 1, 1)
    edges = (
        ("OBS1", "OBS2"),
        ("OBS1", "ORI1"),
        ("OBS2", "ORI2"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )
    return (
        FaultScenario(
            "example-edge-failure",
            configuration,
            edges,
            failed_edges=(("ORI1", "DEC1"),),
        ),
        FaultScenario(
            "example-follower-failure",
            configuration,
            edges,
            failed_nodes=("ORI2",),
        ),
        FaultScenario(
            "example-root-handover",
            configuration,
            edges,
            failed_nodes=("OBS1",),
        ),
        FaultScenario(
            "example-infeasible-layer-loss",
            configuration,
            edges,
            failed_nodes=("DEC1",),
        ),
    )


def _write_examples_csv(path: Path) -> None:
    rows = []
    for scenario in _example_scenarios():
        rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "failure_kind": scenario.failure_kind.value,
                "failed_nodes": ";".join(scenario.failed_nodes),
                "failed_edges": ";".join(
                    f"{source}->{target}" for source, target in scenario.failed_edges
                ),
                "surviving_counts": json.dumps(
                    scenario.surviving_counts,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "candidate_roots": ";".join(scenario.candidate_roots),
                "viable_root_candidates": ";".join(
                    scenario.viable_root_candidates
                ),
                "status": scenario.status.value,
                "is_reconfiguration_feasible": str(
                    scenario.is_reconfiguration_feasible
                ).lower(),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        delete=False,
        dir=path.parent,
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)


def freeze_step56_protocol(
    project_root: str | Path,
    *,
    validation_gates: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Write protocol, examples, audit, and manifest without changing Step55."""

    root = Path(project_root).resolve()
    protected_before = _verify_step55(root)
    for relative_path in STEP56_SOURCE_ARTIFACTS:
        if not (root / relative_path).is_file():
            raise FileNotFoundError(root / relative_path)

    required_gates = {"focused_pytest", "full_pytest", "ruff"}
    gates = dict(validation_gates or {})
    if set(gates) not in (set(), required_gates):
        raise ValueError("validation_gates must be empty or contain all required gates.")
    if any(not isinstance(value, str) or not value for value in gates.values()):
        raise ValueError("Every validation gate must be a non-empty string.")
    release_complete = set(gates) == required_gates

    config_relative = "configs/step56_fault_reconfiguration_protocol_v1.json"
    examples_relative = "results/tables/step56_fault_scenario_examples_v1.csv"
    audit_relative = "results/logs/step56_fault_reconfiguration_protocol_audit.json"
    manifest_relative = (
        "results/logs/step56_fault_reconfiguration_protocol_manifest.json"
    )
    write_json_atomic(
        root / config_relative,
        {
            "freeze_version": STEP56_PROTOCOL_FREEZE_VERSION,
            "contract": fault_reconfiguration_protocol_payload(),
        },
    )
    _write_examples_csv(root / examples_relative)

    protected_after = _verify_step55(root)
    if protected_before != protected_after:
        raise RuntimeError("Protected Step55 evidence changed during Step56 freeze.")
    source_hashes = {
        path: sha256_file(root / path)
        for path in STEP56_SOURCE_ARTIFACTS
    }
    audit = {
        "completion_status": (
            "complete" if release_complete else "protocol_complete_release_gates_pending"
        ),
        "version": STEP56_PROTOCOL_FREEZE_VERSION,
        "step55_source_chain_before": protected_before,
        "step55_source_chain_after": protected_after,
        "step55_source_chain_unchanged": True,
        "source_hashes": source_hashes,
        "example_scenario_count": len(_example_scenarios()),
        "edge_failure_contract_complete": True,
        "follower_failure_contract_complete": True,
        "root_handover_contract_complete": True,
        "role_extinction_infeasibility_gate_complete": True,
        "reconstruction_cost_contract_complete": True,
        "release_gates_complete": release_complete,
        "validation_gates": gates,
        "strict_evaluator_is_final_authority": True,
        "roles_may_be_reassigned": False,
        "step56_phase_a_protocol_complete": release_complete,
        "reconstruction_algorithm_complete": False,
        "fault_experiment_complete": False,
        "next_gate": "implement_library_first_fault_reconfiguration_baselines",
    }
    write_json_atomic(root / audit_relative, audit)

    artifact_paths = STEP56_SOURCE_ARTIFACTS + (
        config_relative,
        examples_relative,
        audit_relative,
    )
    manifest = {
        "manifest_version": "1.0.0",
        "version": STEP56_PROTOCOL_FREEZE_VERSION,
        "artifact_count": len(artifact_paths),
        "artifacts": {
            path: sha256_file(root / path)
            for path in artifact_paths
        },
        "step55_source_chain_unchanged": True,
        "step56_phase_a_protocol_complete": release_complete,
        "reconstruction_algorithm_complete": False,
    }
    write_json_atomic(root / manifest_relative, manifest)
    return {
        "version": STEP56_PROTOCOL_FREEZE_VERSION,
        "config_path": str(root / config_relative),
        "examples_path": str(root / examples_relative),
        "audit_path": str(root / audit_relative),
        "manifest_path": str(root / manifest_relative),
        "artifact_count": len(artifact_paths),
        "release_complete": release_complete,
    }


__all__ = [
    "STEP56_PROTOCOL_FREEZE_VERSION",
    "STEP56_SOURCE_ARTIFACTS",
    "freeze_step56_protocol",
]
