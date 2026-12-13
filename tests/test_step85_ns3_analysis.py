from __future__ import annotations

from pathlib import Path

from ooda_topology.reconfiguration.step85_ns3_analysis import analyze_ns3_measurements


ROOT = Path(__file__).resolve().parents[1]


def test_step85_ns3_analysis_uses_scenario_as_primary_unit() -> None:
    result = analyze_ns3_measurements(ROOT)
    scenario_method = result["scenario_method"]
    comparison = result["comparison"]
    audit = result["audit"]
    assert len(scenario_method) == 60
    assert len(comparison) == 18
    assert set(comparison["scenario_count"]) == {15}
    assert audit["primary_unit"].startswith("scenario")
    assert audit["physical_radio"] is False
