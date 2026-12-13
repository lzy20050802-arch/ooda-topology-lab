"""Validation helpers for the Step80 prospective fixed fault-router protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PROTOCOL_PATH = Path("configs/step80_fixed_fault_router_protocol_v1.json")
STEP61_SCALES = {6, 8, 9, 11, 15, 20}
EXPECTED_ROUTES = {
    "edge_failure": "local_rule",
    "follower_node_failure": "step58_1_fault_ml",
    "root_node_failure": "step61_fault_fusion",
}


def load_step80_protocol(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    payload = json.loads((root / PROTOCOL_PATH).read_text(encoding="utf-8"))
    design = payload["prospective_design"]
    nodes = tuple(int(value) for value in design["node_counts"])
    if nodes != (10, 12, 14, 16, 18) or set(nodes) & STEP61_SCALES:
        raise ValueError("Step80 prospective scales changed or overlap Step61")
    if design["scenario_count"] != 30 or design["scenario_seed_unit_count"] != 150:
        raise ValueError("Step80 prospective unit counts changed")
    if payload["fixed_router"]["route_by_failure_kind"] != EXPECTED_ROUTES:
        raise ValueError("Step80 fixed failure-kind route changed")
    budget = payload["budget"]
    if budget["strict_prefixes"] != [8, 16, 32] or not budget["root_round_robin_before_repeat"]:
        raise ValueError("Step80 strict budget or all-root ordering changed")
    boundaries = payload["boundaries"]
    if boundaries["roles_reassigned"] or boundaries["permanent_weighted_score_used"]:
        raise ValueError("Step80 physical or multiobjective boundary changed")
    return payload


def audit_source_coverage(project_root: str | Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    payload = load_step80_protocol(root)
    library = pd.read_parquet(root / payload["development_evidence"]["step72_normal_library"])
    nodes = payload["prospective_design"]["node_counts"]
    eligible = library.loc[
        library["node_count"].isin(nodes)
        & library["quality_layer"].eq("pareto_core")
        & library["configuration_tuple"].str.split(",").str[0].astype(int).ge(2)
    ]
    counts = eligible.groupby("node_count")["configuration_id"].nunique().to_dict()
    if set(counts) != set(nodes) or min(counts.values()) < 2:
        raise RuntimeError("Step72 lacks two eligible Step80 source configurations per scale")
    return {
        "eligible_configuration_counts": {str(key): int(value) for key, value in counts.items()},
        "all_scales_have_two_sources": True,
        "step61_scale_overlap": 0,
    }


def audit_route_selection(project_root: str | Path) -> dict[str, object]:
    """Reproduce the failure-kind route using Step61 development summaries only."""

    root = Path(project_root).resolve()
    payload = load_step80_protocol(root)
    eligible = {"local_rule", "step58_1_fault_ml", "step61_fault_fusion"}
    paths = {
        "edge_failure": "step61_edge_summary",
        "follower_node_failure": "step61_follower_summary",
        "root_node_failure": "step61_root_summary",
    }
    selected: dict[str, str] = {}
    means: dict[str, dict[str, float]] = {}
    for failure_kind, key in paths.items():
        frame = pd.read_parquet(root / payload["development_evidence"][key])
        values = (
            frame.loc[frame["method"].isin(eligible)]
            .groupby("method")["mean_union_front_coverage"]
            .mean()
            .sort_values(ascending=False, kind="stable")
        )
        selected[failure_kind] = str(values.index[0])
        means[failure_kind] = {str(name): float(value) for name, value in values.items()}
    if selected != EXPECTED_ROUTES:
        raise RuntimeError("Step80 routes do not reproduce the Step61 development rule")
    return {"selected_routes": selected, "scale_equal_method_means": means}


__all__ = [
    "EXPECTED_ROUTES",
    "PROTOCOL_PATH",
    "audit_route_selection",
    "audit_source_coverage",
    "load_step80_protocol",
]
