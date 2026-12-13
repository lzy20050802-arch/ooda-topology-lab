"""Recompute published comparisons without importing the generating code."""

import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import expm, solve_continuous_lyapunov, svdvals

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check(condition, context):
    if not condition:
        raise ValueError(f"Failed: {context}")


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def reachable(nodes, edges):
    seen = {"OBS1"}
    while True:
        old = len(seen)
        seen.update(v for u, v in edges if u in seen)
        if len(seen) == old:
            return seen == nodes


def structural(edges, n, m):
    nodes = {v for e in edges for v in e}
    check(
        len(edges) == len(set(edges)) == m
        and len(nodes) == n
        and reachable(nodes, edges),
        "invalid graph",
    )
    return sum(reachable(nodes, edges[:i] + edges[i + 1 :]) for i in range(m))


def dynamics(edges, t, j):
    names = sorted({v for e in edges for v in e} - {"OBS1"})
    idx = {v: i for i, v in enumerate(names)}
    L = np.zeros((len(names), len(names)))
    for u, v in edges:
        if v == "OBS1":
            continue
        L[idx[v], idx[v]] += 1
        if u != "OBS1":
            L[idx[v], idx[u]] -= 1
    P = solve_continuous_lyapunov(L.T, np.eye(len(names)))
    energy = np.linalg.eigvalsh((P + P.T) / 2)[-1]
    crossing = svdvals(expm(-L * t))[0]
    check(
        abs(energy - j) < 1e-7 and abs(crossing - 0.02) < 1e-6,
        "energy or threshold residual",
    )


def qualifies(k, m, t, j, threshold):
    a, b = threshold["minimum_r1"]
    return (
        k * b >= m * a and t <= threshold["maximum_t"] and j <= threshold["maximum_j"]
    )


def audit():
    if (ROOT / "SHA256SUMS").exists():
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, path = line.split("  ", 1)
            check(
                hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
            )
    for path, meta in json.loads((DATA / "provenance.json").read_text()).items():
        check(
            hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == meta["sha256"],
            path,
        )
    thresholds = json.loads((DATA / "tasks.json").read_text())
    small = pd.read_parquet(DATA / "exact456.parquet")
    check(
        small.groupby("node_count").size().to_dict() == {4: 21, 5: 1809, 6: 216959},
        "small archive",
    )
    seven = pd.read_parquet(DATA / "pareto7.parquet")
    front = seven[seven.is_node_size_global_pareto]
    check(
        len(front) == 229 and set(front.topology_id) == set(read("front7").topology_id),
        "n=7",
    )
    check(read("signatures7").topology_count.sum() == len(front), "signatures")
    eight = read("front8")
    check(
        len(eight) == eight.candidate_id.nunique() == 2100
        and eight.is_candidate_cohort_pareto.sum() == 19,
        "n=8",
    )
    transfer = read("transfer")
    check(
        transfer.pooled_replication.sum() == 9
        and transfer.strict_cross_edge_replication.sum() == 0,
        "transfer",
    )
    print("n=4..6: 218789 | n=7: 229 global rows | n=8: 19/2100 cohort front")
    runs = read("tasks").query("cohort == 'frozen_validation'").copy()
    members = read("members").query("cohort == 'frozen_validation'").copy()
    keys = ["n", "config", "m", "seed", "task", "method"]
    check(not runs.duplicated(keys).any() and len(runs) == 1104, "task unit IDs")
    cache = {}
    for x in members.itertuples():
        edges = tuple(map(tuple, ast.literal_eval(x.edges)))
        if edges not in cache:
            cache[edges] = structural(edges, x.n, x.m)
        k = cache[edges]
        check(
            k == x.survive_count
            and abs(k / x.m - x.R1) < 1e-10
            and qualifies(k, x.m, x.T, x.J, thresholds[x.task]) == x.task_feasible,
            x.topology_id,
        )
    aggregated = members.groupby(keys).task_feasible.agg(["any", "size"]).sort_index()
    units = runs.set_index(keys).sort_index()
    check(
        units.found.equals(aggregated["any"])
        and (units.strict_evaluations == aggregated["size"]).all(),
        "unit outcomes",
    )
    counts = runs.groupby(["task", "method"]).found.sum().unstack()
    check(
        counts[["balanced_cycle_first", "task_redundancy_v1"]].values.tolist()
        == [[38, 38], [54, 62], [4, 4]],
        "Step92",
    )
    print(counts[["balanced_cycle_first", "task_redundancy_v1"]].to_string())
    records = json.loads((DATA / "replication.json").read_text())["records"]
    check(
        len(records) == len({(x["condition_index"], x["seed"]) for x in records}) == 36,
        "pairs",
    )
    rows = []
    for rec in records:
        cond = rec["condition"]
        n, m = cond["node_count"], cond["edge_budget"]
        target = {10: 4, 21: 6}[n]
        for method, result in rec["methods"].items():
            passed = 0
            check(
                len(result["strict_rows"]) == result["strict_evaluations"],
                "evaluation count",
            )
            for x in result["strict_rows"]:
                edges = tuple(map(tuple, x["edges"]))
                k = structural(edges, n, m)
                check(
                    x["strictly_verified"]
                    and k == x["survive_count"]
                    and abs(k / m - x["R1"]) < 1e-10,
                    "R1",
                )
                t, j = x["T_0.02_math"], x["J_wc"]
                dynamics(edges, t, j)
                ok = qualifies(k, m, t, j, thresholds["fast_low_error"])
                check(ok == x["task_qualified"], "task label")
                passed += ok
            check(passed == result["qualified_count"], "qualified count")
            rows.append((n, m, method, passed, int(passed >= target)))
    cols = [
        "node_count",
        "edge_budget",
        "method",
        "qualified_outputs",
        "K_attained_runs",
    ]
    totals = pd.DataFrame(rows, columns=cols).groupby(cols[:3]).sum().sort_index()
    check(
        totals.equals(read("routes").set_index(cols[:3])[cols[3:]].sort_index()),
        "route table",
    )
    print(totals.groupby("method").sum().to_string())
    check(
        read("ablation").groupby("method").qualified_count.sum()["simple_cycle"] == 123,
        "ablation",
    )
    cache_rows = read("cache")
    check(
        len(cache_rows) == 6
        and cache_rows.strict_rows_equal.all()
        and cache_rows.candidate_ids_equal.all(),
        "cache equality",
    )
    comparison = read("predictor11").groupby("method").joint_front_coverage.mean()
    print("Step59 joint-front coverage", comparison.round(5).to_dict())
    print(
        "Step106 qualified slots",
        read("ablation").groupby("method").qualified_count.sum().to_dict(),
    )
    print(
        "M109.4b slots",
        read("prospective").groupby("method").qualified_total_out_of_80.sum().to_dict(),
    )
    print("PASS")


if __name__ == "__main__":
    audit()
