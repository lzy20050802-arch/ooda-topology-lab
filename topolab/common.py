"""Shared public data contract and strict thresholds."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import json

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.capability_atlas import task_profile

ROOT = Path(__file__).resolve().parents[1]
TASKS = json.loads((ROOT / "data" / "tasks.json").read_text(encoding="utf-8"))
MAX_NODES = 72


def configuration(roles) -> OODAConfiguration:
    if (
        not isinstance(roles, (list, tuple))
        or len(roles) != 4
        or any(type(s) is not int or s < 1 for s in roles)
        or sum(roles) > MAX_NODES
    ):
        raise ValueError(
            f"Expected four positive integer counts totalling at most {MAX_NODES}"
        )
    return OODAConfiguration(*roles)


def profile(name: str):
    if not isinstance(name, str) or name not in TASKS:
        raise ValueError(f"Unknown task. Choose from {', '.join(TASKS)}")
    return task_profile(dict(task=name, thresholds=TASKS[name]))


def qualifies(safe: int, m: int, t: float, j: float, task: str) -> bool:
    limits = TASKS[task]
    return (
        Fraction(safe, m) >= Fraction(*limits["minimum_r1"])
        and t <= limits["maximum_t"]
        and j <= limits["maximum_j"]
    )


def check_int(value, low: int, high: int, name: str):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")


def case_from_dict(payload):
    """Read only scenario inputs. Outputs, rankings and derived labels are rejected."""
    from ooda_topology.reconfiguration.protocol import FaultScenario

    expected = {"scenario_id", "roles", "edges", "failed_nodes", "failed_edges"}
    if (
        not isinstance(payload, dict)
        or set(payload) - expected
        or not {"roles", "edges"} <= set(payload)
    ):
        raise ValueError(
            "Expected roles, edges, optional scenario_id, failed_nodes, failed_edges"
        )
    for field in ("edges", "failed_nodes", "failed_edges"):
        if not isinstance(payload.get(field, ()), (tuple, list)):
            raise ValueError(f"{field} must be an array")
    nodes = tuple(payload.get("failed_nodes", ()))
    if any(not isinstance(v, str) for v in nodes):
        raise ValueError("Failed node names must be strings")
    return FaultScenario(
        payload.get("scenario_id", "custom"),
        configuration(payload["roles"]),
        tuple(payload["edges"]),
        failed_nodes=nodes,
        failed_edges=tuple(payload.get("failed_edges", ())),
    )
