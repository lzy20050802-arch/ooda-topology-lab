"""Scenario-level analysis for frozen Step85 ns-3 Wi-Fi measurements."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


METRICS: tuple[tuple[str, bool], ...] = (
    ("root_sequence_delivery_rate_mean", True),
    ("root_sequence_delivery_rate_min", True),
    ("p95_first_arrival_latency_ms", False),
    ("deadline_success_rate", True),
    ("logical_forwarded_hop_packets", False),
    ("flowmonitor_mean_delay_ms", False),
)
BASELINE = "fixed_fault_router"


def _bootstrap_interval(values: np.ndarray, seed: int = 8503, draws: int = 10_000) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(draws, values.size))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def analyze_ns3_measurements(root: Path) -> dict[str, pd.DataFrame | dict[str, object]]:
    """Aggregate channel seeds within scenario and compare every method with fixed routing."""

    measurements = pd.read_parquet(root / "results/step85_m85_2_ns3_experiment_v1/ns3_measurements.parquet")
    expected_methods = {
        "fixed_fault_router",
        "C3_HDF_OODA_STATIC",
        "C3_HDA_OODA_ADAPTIVE",
        "legal_random_reconfiguration",
    }
    if len(measurements) != 600 or set(measurements["method"]) != expected_methods:
        raise ValueError("Step85 ns-3 measurement identity contract changed")
    if measurements["scenario_id"].nunique() != 15 or measurements["seed"].nunique() != 10:
        raise ValueError("Step85 ns-3 scenario or seed contract changed")
    if measurements[list(metric for metric, _ in METRICS)].isna().any().any():
        raise ValueError("Step85 ns-3 primary metrics contain missing values")

    aggregation = {metric: "mean" for metric, _ in METRICS}
    aggregation.update({"original_node_count": "first", "failure_kind": "first", "topology_id": "first"})
    scenario_method = (
        measurements.groupby(["scenario_id", "method"], as_index=False).agg(aggregation).sort_values(
            ["scenario_id", "method"]
        )
    )
    summary = scenario_method.groupby("method", as_index=False).agg({metric: "mean" for metric, _ in METRICS})

    comparisons: list[dict[str, object]] = []
    fixed = scenario_method.loc[scenario_method["method"] == BASELINE].set_index("scenario_id")
    for metric_index, (metric, higher_is_better) in enumerate(METRICS):
        for method in sorted(expected_methods - {BASELINE}):
            candidate = scenario_method.loc[scenario_method["method"] == method].set_index("scenario_id")
            paired = candidate[[metric]].join(fixed[[metric]], lsuffix="_candidate", rsuffix="_fixed")
            if len(paired) != 15:
                raise ValueError("Step85 ns-3 paired scenario identity contract changed")
            raw_delta = paired[f"{metric}_candidate"].to_numpy() - paired[f"{metric}_fixed"].to_numpy()
            improvement = raw_delta if higher_is_better else -raw_delta
            lower, upper = _bootstrap_interval(improvement, seed=8503 + metric_index)
            comparisons.append(
                {
                    "metric": metric,
                    "higher_is_better": higher_is_better,
                    "method": method,
                    "baseline": BASELINE,
                    "mean_improvement_vs_fixed": float(improvement.mean()),
                    "bootstrap_ci95_lower": lower,
                    "bootstrap_ci95_upper": upper,
                    "wins": int((improvement > 1e-12).sum()),
                    "ties": int((np.abs(improvement) <= 1e-12).sum()),
                    "losses": int((improvement < -1e-12).sum()),
                    "scenario_count": len(improvement),
                }
            )
    comparison = pd.DataFrame(comparisons).sort_values(["metric", "method"]).reset_index(drop=True)
    audit = {
        "version": "step85-m85.3-ns3-analysis-audit-1.0.0",
        "complete": True,
        "measurement_rows": len(measurements),
        "scenario_method_rows": len(scenario_method),
        "scenario_count": 15,
        "channel_seed_count": 10,
        "bootstrap_draws": 10_000,
        "primary_unit": "scenario after averaging repeated channel seeds",
        "flowmonitor_scope": "auxiliary first-hop-observed diagnostic; primary reliability uses root sequence delivery",
        "physical_radio": False,
        "hardware_in_loop": False,
        "historical_algorithm_blind_test_claim": False,
    }
    return {"scenario_method": scenario_method, "summary": summary, "comparison": comparison, "audit": audit}


__all__ = ["BASELINE", "METRICS", "analyze_ns3_measurements"]
