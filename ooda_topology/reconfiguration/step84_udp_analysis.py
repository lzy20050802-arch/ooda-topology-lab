"""Analysis of the Step84 real localhost UDP experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


METHODS = ("fixed_fault_router", "C3_HDF_OODA_STATIC", "C3_HDA_OODA_ADAPTIVE")
METRICS = ("network_packet_delivery_rate", "p95_end_to_end_latency_ms", "deadline_success_rate")


def _bootstrap(values: np.ndarray, seed: int = 8404, resamples: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for index in range(resamples):
        draws[index] = rng.choice(values, len(values), replace=True).mean()
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def analyze_udp_measurements(project_root: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(project_root).resolve()
    measurements = pd.read_parquet(root / "results/step84_udp_experiment_v1/udp_measurements.parquet")
    scenario_method = measurements.groupby(["scenario_id", "node_count", "failure_kind", "method"], as_index=False)[list(METRICS) + ["observed_udp_packets", "wall_seconds"]].mean()
    baseline = scenario_method.loc[scenario_method["method"].eq("fixed_fault_router")].set_index(["scenario_id", "node_count", "failure_kind"])
    rows = []
    for method in METHODS[1:]:
        comparator = scenario_method.loc[scenario_method["method"].eq(method)].set_index(["scenario_id", "node_count", "failure_kind"])
        for metric in METRICS:
            difference = (comparator[metric] - baseline[metric]).dropna().to_numpy(float)
            lower, upper = _bootstrap(difference)
            rows.append({
                "reference_method": "fixed_fault_router",
                "comparator_method": method,
                "metric": metric,
                "mean_comparator_minus_fixed": float(difference.mean()),
                "median_comparator_minus_fixed": float(np.median(difference)),
                "ci95_lower": lower,
                "ci95_upper": upper,
                "scenario_count": len(difference),
                "positive_count": int((difference > 0).sum()),
                "negative_count": int((difference < 0).sum()),
                "tie_count": int((difference == 0).sum()),
            })
    comparison = pd.DataFrame(rows)
    summary = scenario_method.groupby("method", as_index=False)[list(METRICS) + ["observed_udp_packets", "wall_seconds"]].mean()
    scale = scenario_method.groupby(["node_count", "method"], as_index=False)[list(METRICS)].mean()
    failure = scenario_method.groupby(["failure_kind", "method"], as_index=False)[list(METRICS)].mean()
    return {"scenario_method": scenario_method, "summary": summary, "comparison": comparison, "scale": scale, "failure": failure}


__all__ = ["analyze_udp_measurements"]
