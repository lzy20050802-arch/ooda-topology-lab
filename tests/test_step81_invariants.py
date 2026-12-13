from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ooda_topology.reconfiguration.step80_strict import scenario_map
from ooda_topology.reconfiguration.step81_invariants import audit_candidate_invariants


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data/fault_sample.parquet"
SCENARIOS = ROOT / "results/tables/step80_m80_1_scenarios_v1.parquet"
OUT = ROOT / "results/step81_invariants_v1"


def test_step81_invariant_audit_is_complete_and_target_free() -> None:
    audit = json.loads((OUT / "invariant_audit.json").read_text(encoding="utf-8"))
    assert audit["complete"] is True
    assert audit["candidate_method_rows"] == 115_200
    assert audit["scenario_count"] == 30
    assert audit["method_queue_count"] == 1_200
    assert audit["exact_queue_size"] == 96
    assert audit["route_pair_rows"] == 3 * 10 * 5 * 96
    assert audit["root_b8_groups_checked"] == 10 * 5 * 8
    assert audit["delay_target_reads"] == 0
    assert audit["delay_target_computations"] == 0
    assert audit["performance_claim_established"] is False


def test_step81_invariant_checker_rejects_delay_target_column() -> None:
    candidates = pd.read_parquet(CANDIDATES).head(96).copy()
    scenario_frame = pd.read_parquet(SCENARIOS)
    candidates["tau_margin"] = 1.0
    with pytest.raises(ValueError, match="Delay target"):
        audit_candidate_invariants(candidates, scenario_map(scenario_frame))
