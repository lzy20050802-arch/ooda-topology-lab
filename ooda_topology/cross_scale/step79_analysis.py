"""Fixed-contract strict analysis for the Step79 cross-m experiment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

from ooda_topology.cross_scale.step79_cross_m import benchmark_constraints


METHODS: Final[tuple[str, ...]] = (
    "proposed_constraint_aware_cross_m",
    "rule_only_cross_m",
    "legal_random_cross_m",
    "spectral_cross_m",
    "warm_nsga2_cross_m",
)
PER_M_PREFIXES: Final[tuple[int, ...]] = (4, 8, 16)
TOTAL_PREFIXES: Final[tuple[int, ...]] = (12, 24, 48)
REFERENCE_4D: Final[tuple[float, ...]] = (1.1, 1.1, 1.1, 1.1)
CONFIG_SEED_KEYS: Final[tuple[str, ...]] = (
    "node_count",
    "configuration_id",
    "configuration_tuple",
    "seed",
)


def _nondominated(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=float)
    keep = np.ones(len(values), dtype=bool)
    for index, point in enumerate(values):
        if any(
            np.less_equal(other, point).all() and np.less(other, point).any()
            for other_index, other in enumerate(values)
            if other_index != index
        ):
            keep[index] = False
    return values[keep]


def hypervolume_minimized(points: np.ndarray, reference: Sequence[float]) -> float:
    """Exact recursive hypervolume for modest minimization fronts."""

    values = np.asarray(points, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(ref) or not len(values):
        raise ValueError("points must be a non-empty matrix aligned with reference")
    if not np.isfinite(values).all() or not np.isfinite(ref).all():
        raise ValueError("hypervolume inputs must be finite")
    values = values[np.all(values < ref, axis=1)]
    if not len(values):
        return 0.0
    values = np.unique(_nondominated(values), axis=0)

    def recurse(current: np.ndarray, current_ref: np.ndarray) -> float:
        if current.shape[1] == 1:
            return max(0.0, float(current_ref[0] - current[:, 0].min()))
        coordinates = np.unique(current[:, 0])
        total = 0.0
        for index, coordinate in enumerate(coordinates):
            upper = coordinates[index + 1] if index + 1 < len(coordinates) else current_ref[0]
            width = float(upper - coordinate)
            if width <= 0:
                continue
            active = current[current[:, 0] <= coordinate, 1:]
            total += width * recurse(active, current_ref[1:])
        return total

    return recurse(values, ref)


def normalized_four_costs(frame: pd.DataFrame, node_count: int) -> np.ndarray:
    return np.column_stack(
        (
            frame["edge_budget"].to_numpy(float) / (2.0 * node_count),
            1.0 - frame["single_edge_failure_retention_R1"].to_numpy(float),
            frame["strict_settling_time_T_0.02_math"].to_numpy(float) / (node_count / 2.0),
            frame["worst_case_error_energy_J_wc"].to_numpy(float)
            / (3.0 * node_count / 20.0),
        )
    )


def _feasible_mask(frame: pd.DataFrame, scenario: str, node_count: int) -> pd.Series:
    if scenario not in benchmark_constraints(node_count):
        raise ValueError(f"unknown Step79 constraint scenario: {scenario}")
    mask = pd.Series(True, index=frame.index)
    if scenario in {"R", "ALL"}:
        mask &= frame["single_edge_failure_retention_R1"].ge(0.5)
    if scenario in {"T", "ALL"}:
        mask &= frame["strict_settling_time_T_0.02_math"].le(node_count / 2.0)
    if scenario in {"J", "ALL"}:
        mask &= frame["worst_case_error_energy_J_wc"].le(3.0 * node_count / 20.0)
    return mask


def _auc(values: Sequence[float]) -> float:
    if len(values) != 3:
        raise ValueError("Step79 AUC requires B12/B24/B48 values")
    return float(np.trapezoid(values, np.asarray(TOTAL_PREFIXES, dtype=float)) / 36.0)


def build_cross_m_anytime(
    strict: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build fixed-reference HV and strict-feasibility curves across three m."""

    required = {
        *CONFIG_SEED_KEYS,
        "edge_budget",
        "method",
        "method_rank",
        "topology_id",
        "single_edge_failure_retention_R1",
        "strict_settling_time_T_0.02_math",
        "worst_case_error_energy_J_wc",
    }
    if not required <= set(strict):
        raise ValueError(f"Step79 strict table missing columns: {sorted(required - set(strict))}")
    checkpoint_rows: list[dict[str, object]] = []
    feasible_rows: list[dict[str, object]] = []
    group_keys = [*CONFIG_SEED_KEYS, "method"]
    for keys, group in strict.groupby(group_keys, sort=True):
        if group.groupby("edge_budget").size().tolist() != [16, 16, 16]:
            raise ValueError("Step79 cross-m group must contain three exact B16 queues")
        node_count = int(keys[0])
        base = dict(zip(group_keys, keys, strict=True))
        for per_m, total in zip(PER_M_PREFIXES, TOTAL_PREFIXES, strict=True):
            prefix = group.loc[group["method_rank"].le(per_m)]
            if len(prefix) != total:
                raise ValueError("Step79 nested cross-m prefix changed")
            checkpoint_rows.append(
                {
                    **base,
                    "strict_prefix_per_m": per_m,
                    "total_strict_budget": total,
                    "cross_m_four_objective_hypervolume": hypervolume_minimized(
                        normalized_four_costs(prefix, node_count), REFERENCE_4D
                    ),
                }
            )
            for scenario in ("R", "T", "J", "ALL"):
                feasible = _feasible_mask(prefix, scenario, node_count)
                feasible_rows.append(
                    {
                        **base,
                        "constraint_scenario": scenario,
                        "strict_prefix_per_m": per_m,
                        "total_strict_budget": total,
                        "strict_feasible_discovered": int(feasible.any()),
                        "strict_feasible_count": int(feasible.sum()),
                    }
                )
    checkpoints = pd.DataFrame(checkpoint_rows)
    feasible = pd.DataFrame(feasible_rows)
    summaries: list[dict[str, object]] = []
    for keys, group in checkpoints.groupby(group_keys, sort=True):
        ordered = group.sort_values("total_strict_budget")
        scenario = feasible
        for key, value in zip(group_keys, keys, strict=True):
            scenario = scenario.loc[scenario[key].eq(value)]
        scenario_auc = {
            name: _auc(
                scenario.loc[scenario["constraint_scenario"].eq(name)]
                .sort_values("total_strict_budget")["strict_feasible_discovered"]
                .to_numpy(float)
            )
            for name in ("R", "T", "J", "ALL")
        }
        summaries.append(
            {
                **dict(zip(group_keys, keys, strict=True)),
                "cross_m_hv_auc": _auc(
                    ordered["cross_m_four_objective_hypervolume"].to_numpy(float)
                ),
                **{f"feasible_discovery_auc_{name}": value for name, value in scenario_auc.items()},
                "feasible_discovery_auc_macro": float(np.mean(list(scenario_auc.values()))),
                "hv_B12": float(ordered.iloc[0]["cross_m_four_objective_hypervolume"]),
                "hv_B24": float(ordered.iloc[1]["cross_m_four_objective_hypervolume"]),
                "hv_B48": float(ordered.iloc[2]["cross_m_four_objective_hypervolume"]),
            }
        )
    return checkpoints, feasible, pd.DataFrame(summaries)


def _stratified_bootstrap(
    frame: pd.DataFrame,
    value: str,
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=float)
    strata = [part[value].to_numpy(float) for _, part in frame.groupby("node_count", sort=True)]
    for index in range(resamples):
        sampled = [rng.choice(values, size=len(values), replace=True) for values in strata]
        draws[index] = float(np.concatenate(sampled).mean())
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def confirmatory_inference(
    summary: pd.DataFrame,
    *,
    resamples: int = 10_000,
    seed: int = 79_001,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Run the two frozen proposed-vs-random paired condition analyses."""

    index = [*CONFIG_SEED_KEYS]
    feasible_columns = [f"feasible_discovery_auc_{name}" for name in ("R", "T", "J", "ALL")]
    pivot = summary.pivot(
        index=index,
        columns="method",
        values=[*feasible_columns, "cross_m_hv_auc"],
    )
    if pivot.isna().any().any() or len(pivot) != 110:
        raise ValueError("Step79 paired method summary is incomplete")
    wide = pivot.reset_index()
    feasible_seed_rows: list[dict[str, object]] = []
    for scenario, column in zip(("R", "T", "J", "ALL"), feasible_columns, strict=True):
        differences = wide[(column, METHODS[0])] - wide[(column, METHODS[2])]
        for position, difference in enumerate(differences.to_numpy(float)):
            feasible_seed_rows.append(
                {
                    "node_count": int(wide["node_count"].iloc[position]),
                    "configuration_id": str(wide["configuration_id"].iloc[position]),
                    "configuration_tuple": str(wide["configuration_tuple"].iloc[position]),
                    "seed": int(wide["seed"].iloc[position]),
                    "constraint_scenario": scenario,
                    "difference": difference,
                }
            )
    feasible_seed = pd.DataFrame(feasible_seed_rows)
    feasible_condition = feasible_seed.groupby(
        ["node_count", "configuration_id", "configuration_tuple", "constraint_scenario"],
        as_index=False,
        sort=True,
    ).mean(numeric_only=True)
    hv_seed = pd.DataFrame(
        {
            "node_count": wide["node_count"].to_numpy(),
            "configuration_id": wide["configuration_id"].to_numpy(),
            "configuration_tuple": wide["configuration_tuple"].to_numpy(),
            "seed": wide["seed"].to_numpy(),
            "difference": (
                wide[("cross_m_hv_auc", METHODS[0])]
                - wide[("cross_m_hv_auc", METHODS[2])]
            ).to_numpy(float),
        }
    )
    hv_condition = hv_seed.groupby(
        ["node_count", "configuration_id", "configuration_tuple"],
        as_index=False,
        sort=True,
    ).mean(numeric_only=True)
    condition_frames = {
        "feasible_difference": feasible_condition,
        "hv_difference": hv_condition,
    }
    results: dict[str, object] = {}
    for offset, (name, condition) in enumerate(condition_frames.items()):
        values = condition["difference"].to_numpy(float)
        lower, upper = _stratified_bootstrap(
            condition, "difference", resamples=resamples, seed=seed + offset
        )
        node_means = condition.groupby("node_count", sort=True)["difference"].mean()
        results[name] = {
            "mean_difference": float(values.mean()),
            "median_difference": float(np.median(values)),
            "ci95_lower": lower,
            "ci95_upper": upper,
            "condition_wins": int((values > 1e-15).sum()),
            "condition_ties": int((np.abs(values) <= 1e-15).sum()),
            "condition_losses": int((values < -1e-15).sum()),
            "positive_node_scale_count": int((node_means > 0).sum()),
        }
    gates = {
        "proposed_minus_legal_random_feasible_mean_positive": bool(
            results["feasible_difference"]["mean_difference"] > 0
        ),
        "proposed_minus_legal_random_feasible_ci95_lower_above_zero": bool(
            results["feasible_difference"]["ci95_lower"] > 0
        ),
        "proposed_minus_legal_random_hv_mean_positive": bool(
            results["hv_difference"]["mean_difference"] > 0
        ),
        "proposed_minus_legal_random_hv_ci95_lower_above_zero": bool(
            results["hv_difference"]["ci95_lower"] > 0
        ),
        "feasible_positive_node_scales_at_least_8": bool(
            results["feasible_difference"]["positive_node_scale_count"] >= 8
        ),
        "hv_positive_node_scales_at_least_8": bool(
            results["hv_difference"]["positive_node_scale_count"] >= 8
        ),
    }
    return (
        {
            "version": "step79-confirmatory-inference-1.0.0",
            "bootstrap_resamples": resamples,
            "bootstrap_seed": seed,
            "estimands": results,
            "confirmatory_gates": gates,
            "confirmatory_scientific_success": bool(all(gates.values())),
            "negative_results_retained": True,
        },
        feasible_condition,
        hv_condition,
    )


def pareto_contribution(strict: pd.DataFrame) -> pd.DataFrame:
    """Measure method membership on the B48 joint four-objective frontier."""

    rows: list[dict[str, object]] = []
    for keys, group in strict.groupby(list(CONFIG_SEED_KEYS), sort=True):
        node_count = int(keys[0])
        unique = group.drop_duplicates("topology_id").copy()
        costs = normalized_four_costs(unique, node_count)
        front_costs = _nondominated(costs)
        front_mask = np.asarray(
            [any(np.allclose(point, front) for front in front_costs) for point in costs]
        )
        front_ids = set(unique.loc[front_mask, "topology_id"])
        base = dict(zip(CONFIG_SEED_KEYS, keys, strict=True))
        for method in METHODS:
            method_ids = set(group.loc[group["method"].eq(method), "topology_id"])
            contributed = front_ids & method_ids
            rows.append(
                {
                    **base,
                    "method": method,
                    "joint_front_size": len(front_ids),
                    "method_front_contribution_count": len(contributed),
                    "method_front_contribution_fraction": len(contributed) / len(front_ids),
                }
            )
    return pd.DataFrame(rows)


def strict_constraint_diagnostics(strict: pd.DataFrame) -> pd.DataFrame:
    """Report first hit, joint-pool recall, and feasible regret without relaxation."""

    rows: list[dict[str, object]] = []
    for keys, group in strict.groupby(list(CONFIG_SEED_KEYS), sort=True):
        node_count = int(keys[0])
        budgets = sorted(group["edge_budget"].unique())
        if len(budgets) != 3:
            raise ValueError("Step79 diagnostics require exactly three m values")
        budget_position = {budget: index for index, budget in enumerate(budgets)}
        base = dict(zip(CONFIG_SEED_KEYS, keys, strict=True))
        for scenario in ("R", "T", "J", "ALL"):
            union_mask = _feasible_mask(group, scenario, node_count)
            union_feasible = group.loc[union_mask].drop_duplicates("topology_id")
            union_ids = set(union_feasible["topology_id"])
            for method in METHODS:
                method_frame = group.loc[group["method"].eq(method)].copy()
                feasible_mask = _feasible_mask(method_frame, scenario, node_count)
                feasible = method_frame.loc[feasible_mask]
                first = min(
                    (
                        (int(row.method_rank) - 1) * 3
                        + budget_position[int(row.edge_budget)]
                        + 1
                        for row in feasible.itertuples()
                    ),
                    default=None,
                )
                method_ids = set(feasible["topology_id"])
                representative = (
                    feasible.sort_values(
                        [
                            "edge_budget",
                            "single_edge_failure_retention_R1",
                            "strict_settling_time_T_0.02_math",
                            "worst_case_error_energy_J_wc",
                            "topology_id",
                        ],
                        ascending=[True, False, True, True, True],
                        kind="stable",
                    ).iloc[0]
                    if len(feasible)
                    else None
                )
                rows.append(
                    {
                        **base,
                        "constraint_scenario": scenario,
                        "method": method,
                        "status": "strict_feasible" if representative is not None else "budget_bounded_infeasible",
                        "first_feasible_round_robin_evaluation": first,
                        "joint_pool_feasible_unique_count": len(union_ids),
                        "method_feasible_unique_count": len(method_ids),
                        "joint_pool_feasible_recall": (
                            len(method_ids & union_ids) / len(union_ids) if union_ids else float("nan")
                        ),
                        "edge_regret_to_joint_feasible_ideal": (
                            float(representative["edge_budget"] - union_feasible["edge_budget"].min())
                            if representative is not None
                            else float("nan")
                        ),
                        "r1_regret_to_joint_feasible_ideal": (
                            float(
                                union_feasible["single_edge_failure_retention_R1"].max()
                                - representative["single_edge_failure_retention_R1"]
                            )
                            if representative is not None
                            else float("nan")
                        ),
                        "T_regret_to_joint_feasible_ideal": (
                            float(
                                representative["strict_settling_time_T_0.02_math"]
                                - union_feasible["strict_settling_time_T_0.02_math"].min()
                            )
                            if representative is not None
                            else float("nan")
                        ),
                        "J_regret_to_joint_feasible_ideal": (
                            float(
                                representative["worst_case_error_energy_J_wc"]
                                - union_feasible["worst_case_error_energy_J_wc"].min()
                            )
                            if representative is not None
                            else float("nan")
                        ),
                    }
                )
    return pd.DataFrame(rows)


__all__ = [
    "METHODS",
    "REFERENCE_4D",
    "build_cross_m_anytime",
    "confirmatory_inference",
    "hypervolume_minimized",
    "normalized_four_costs",
    "pareto_contribution",
    "strict_constraint_diagnostics",
]
