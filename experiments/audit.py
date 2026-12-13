"""Independently check the measurements and derive the public summary from raw rows.

Run from the repository root with python -m experiments.audit. No timed
experiment is re-executed. Pass --write to refresh a versioned summary.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from math import comb, isclose
from pathlib import Path
from statistics import median

import networkx as nx
import pandas as pd

from ooda_topology.core import normalize_edges
from ooda_topology.reconfiguration.protocol import build_candidate
from topolab.common import TASKS, configuration
from topolab.cuts import verify_minimum
from topolab.recovery import scenarios
from topolab.numerics import enclose
from verify import dynamics, qualifies, structural
from .outages import archive, bfs_reference, sample_graph, shared_fields
from .shared import BASE, PLAN, digest, write
from .check_hardening import audit_hardening
from .check_families import audit_families
from .capacity import audit_capacity


def expect(ok, note):
    if not ok:
        raise ValueError(f"Audit mismatch: {note}")


def load(folder, name):
    data = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    for path, h in data.get("sources", {}).items():
        expect(sha256((BASE / path).read_bytes()).hexdigest() == h, path)
    if name not in ("sweep", "hardening", "families"):
        expect(
            data["plan"] == PLAN["repair" if name == "recovery" else name],
            name + " plan",
        )
    return data


def _check_generated(run):
    config = configuration(run["roles"])
    m = run["m"]
    rows = run["rows"]
    expect(len({r["topology_id"] for r in rows}) == len(rows), "repeated labelled ID")
    for row in rows:
        edges = normalize_edges(config, row["edges"])
        expect(all(v != "OBS1" for _, v in edges), "incoming root arc")
        safe = structural(list(edges), config.node_count, m)
        t, j = row["T_0.02_math"], row["J_wc"]
        expect(
            safe == row["survive_count"]
            and row["R1"] == safe / m
            and row["strictly_verified"],
            "R1",
        )
        expect(
            qualifies(safe, m, t, j, TASKS[run["task"]]) == row["task_qualified"],
            "task",
        )
        dynamics(edges, t, j)
        if row.get("certificate"):
            proof = row["certificate"]
            ref = bfs_reference(config.canonical_nodes, edges, "OBS1")
            expect(
                ref["pair_safe"] == proof["pair_safe"]
                and proof["pair_safe"] / comb(m, 2) == proof["R2"],
                "R2",
            )
            expect(
                proof["reaches_all_bounds"]
                == (safe == min(m, 2 * (m - config.node_count + 1)))
                and abs(j - 0.5) < 1e-8
                and abs(t - proof["T"]) < 1e-6,
                "joint bounds",
            )


def generation(data):
    plan = data["plan"]
    grouped = defaultdict(list)
    expected = Counter(
        (tuple(c["roles"]), m, method, seed)
        for c in plan["conditions"]
        for m in c["edges"]
        for method in plan["methods"]
        for seed in plan["seeds"]
    )
    actual = Counter(
        (tuple(r["roles"]), r["m"], r["method"], r["seed"]) for r in data["runs"]
    )
    expect(expected == actual, "incomplete paired design")
    for run in data["runs"]:
        _check_generated(run)
        c = next(c for c in plan["conditions"] if c["roles"] == run["roles"])
        expect(
            len(run["rows"]) <= run["target"] == c["target"]
            and run["cap"] == c["cap"]
            and run["task"] == plan["task"]
            and run["elapsed_ns"] > 0,
            "generation protocol",
        )
        grouped[sum(run["roles"]), run["m"], run["method"]].append(run)

    def stats(runs):
        rows = [y for r in runs for y in r["rows"] if y["task_qualified"]]
        return dict(
            runs=len(runs),
            targets=sum(r["target"] for r in runs),
            complete=sum(
                sum(y["task_qualified"] for y in r["rows"]) == r["target"] for r in runs
            ),
            qualified=len(rows),
            distinct=len({y["topology_id"] for y in rows}),
            evaluations=sum(len(r["rows"]) for r in runs),
            all_bounds=sum(
                abs(y["J_wc"] - 0.5) < 1e-8
                and abs(y["T_0.02_math"] - 3.9120230054) < 1e-6
                and y["survive_count"]
                == min(r["m"], 2 * (r["m"] - sum(r["roles"]) + 1))
                for r in runs
                for y in r["rows"]
            ),
        )

    by_condition = []
    for n, m in sorted({(n, m) for n, m, _ in grouped}):
        methods = {}
        for method in plan["methods"]:
            runs = grouped[n, m, method]
            elapsed = [r["elapsed_ns"] / 1e6 for r in runs]
            methods[method] = dict(
                **stats(runs),
                median_ms=median(elapsed),
                min_ms=min(elapsed),
                max_ms=max(elapsed),
            )
        anchor = methods["indexed"]["median_ms"]
        by_condition.append(
            dict(
                n=n,
                m=m,
                methods=methods,
                speedups={
                    method: r["median_ms"] / anchor
                    for method, r in methods.items()
                    if method != "indexed"
                },
            )
        )
    return dict(
        overall={
            method: stats([r for r in data["runs"] if r["method"] == method])
            for method in plan["methods"]
        },
        conditions=by_condition,
    )


def repair(data):
    cases = scenarios()
    methods = data["plan"]["methods"]
    expect(
        Counter((r["scenario_id"], r["method"]) for r in data["runs"])
        == Counter((case, method) for case in cases for method in methods),
        "repair design",
    )
    grouped = defaultdict(list)
    checked = 0
    enclosures = []
    for record in data["runs"]:
        s = cases[record["scenario_id"]]
        roots = s.viable_root_candidates
        rows = record["rows"]
        expect(
            len(rows) <= data["plan"]["strict_cap"]
            and [r["root"] for r in rows[: len(roots)]] == list(roots),
            "root coverage",
        )
        expect(len({r["topology_id"] for r in rows}) == len(rows), "duplicated repair")
        proofs = {p["root"]: p for p in record["proofs"]}
        for index, r in enumerate(rows):
            c = build_candidate(s, r["root"], r["edges"])
            expect(
                c.reconstruction_cost == r["cost"]
                and c.topology_id == r["topology_id"]
                and list(map(list, c.deleted_edges)) == r["remove"]
                and list(map(list, c.added_edges)) == r["add"],
                "edits",
            )
            expect(
                all(v != c.root_node for _, v in c.reconstructed_edges), "root cleaning"
            )
            # OBS1 is absent during root handover. Rename the selected root for
            # the independent historical verifier, preserving all other labels.
            translated = [
                tuple("OBS1" if v == c.root_node else v for v in e)
                for e in c.reconstructed_edges
            ]
            safe = structural(translated, len(s.surviving_nodes), r["m"])
            expect(
                r["strict"] and safe == r["safe"] and safe / r["m"] == r["R1"],
                "repair R1",
            )
            bounds = enclose(
                s.surviving_nodes, c.reconstructed_edges, c.root_node, r["T"], r["J"]
            )
            enclosures.append(bounds)
            for task in TASKS.values():
                decisions = {
                    qualifies(safe, r["m"], t, r["J"], task)
                    for t in (bounds.lower, bounds.upper, r["T"])
                }
                expect(len(decisions) == 1, "settling decision not resolved")
            expected = [
                t for t in TASKS if qualifies(safe, r["m"], r["T"], r["J"], TASKS[t])
            ]
            expect(expected == r["qualifies"], "repair thresholds")
            if record["method"] == "cut_repair" and index < len(roots):
                expect(verify_minimum(c, proofs[c.root_node]), "cut certificate")
                arborescence = nx.DiGraph()
                old = set(s.working_edges)
                for edge in s.available_edges:
                    if edge[1] != c.root_node:
                        arborescence.add_edge(*edge, weight=int(edge not in old))
                tree = nx.minimum_spanning_arborescence(arborescence)
                independent = sum(e[1] == c.root_node for e in old) + tree.size(
                    weight="weight"
                )
                expect(independent == r["cost"], "Edmonds vs cut lower bound")
                checked += 1
        expect(
            record["best_observed_cost"] == min(r["cost"] for r in rows),
            "repair minimum",
        )
        if record["method"] == "cut_repair":
            expect(
                record["best_observed_cost"] == record["minimum_cost"],
                "joint root minimum",
            )
        for task in TASKS:
            options = [r for r in rows if task in r["qualifies"]]
            chosen = record["best_by_task"][task]
            expect(
                (not options and chosen is None)
                or (
                    options
                    and chosen
                    and chosen["cost"] == min(r["cost"] for r in options)
                    and any(
                        r["topology_id"] == chosen["topology_id"]
                        and r["cost"] == chosen["cost"]
                        for r in options
                    )
                ),
                "best task candidate",
            )
        grouped[record["method"]].append(record)

    def stats(group):
        costs = [r["best_observed_cost"] for r in group]
        return dict(
            count=len(costs),
            total=sum(costs),
            median=median(costs),
            root_total=sum(
                r["best_observed_cost"]
                for r in group
                if r["kind"] == "root_node_failure"
            ),
            evaluations=sum(len(r["rows"]) for r in group),
            task_hits={
                t: sum(r["best_by_task"][t] is not None for r in group) for t in TASKS
            },
            median_ms=median(r["elapsed_ns"] for r in group) / 1e6,
        )

    return dict(
        roots_checked=checked,
        numerics=dict(
            count=len(enclosures),
            tail=Counter(v.tail for v in enclosures),
            max_interval=max(v.upper - v.lower for v in enclosures),
            max_upper_gap=max(v.original_upper - v.lower for v in enclosures),
            max_energy_error=max(v.energy_error for v in enclosures),
            original_residual_over_1e_minus_6=sum(
                abs(v.original_norm - 0.02) > 1e-6 for v in enclosures
            ),
            min_threshold_distance=min(
                abs(v.original_upper - p["maximum_t"])
                for v in enclosures
                for p in TASKS.values()
            ),
            changed_task_decisions=0,
        ),
        methods={k: stats(v) for k, v in grouped.items()},
        costs={
            key: {
                p: next(
                    r["best_observed_cost"]
                    for r in grouped[p]
                    if r["scenario_id"] == key
                )
                for p in methods
            }
            for key in cases
        },
    )


def failures(data):
    inputs = archive()
    expect(
        Counter(r["id"] for r in data["checks"]) == Counter(inputs.keys()),
        "outage inputs",
    )
    for r in data["checks"]:
        nodes, edges, safe = inputs[r["id"]]
        oracle = bfs_reference(nodes, edges, "OBS1")
        expect(
            oracle["single_safe"] == safe == r["single_safe"]
            and oracle["pair_safe"] == r["pair_safe"]
            and oracle["minimal_pair_count"] == r["minimal_pairs"]
            and digest(oracle) == r["digest"]
            and comb(len(edges), 2) == r["pair_count"],
            "outage reference",
        )
    timings = []
    for r in data["timings"]:
        inputs = sample_graph(r["n"], r["m"])
        times = r["times_ns"]
        expect(
            digest(inputs) == r["input_sha256"]
            and shared_fields(bfs_reference(*inputs)) == r["reference"],
            "stress input",
        )
        expect(
            all(
                len(t) == data["plan"]["timing_repeats"] and min(t) > 0
                for t in times.values()
            ),
            "repeats",
        )
        base, bit = (median(times[n]) / 1e6 for n in ("bfs", "bits"))
        timings.append(
            dict(n=r["n"], m=r["m"], bfs_ms=base, bits_ms=bit, speedup=base / bit)
        )
    return dict(
        distinct=len(data["checks"]),
        pairs=sum(r["pair_count"] for r in data["checks"]),
        minimal=sum(r["minimal_pairs"] for r in data["checks"]),
        timings=timings,
    )


def sweep(data):
    rows = data["runs"]
    counts = Counter()
    by_task = defaultdict(Counter)
    by_n = defaultdict(Counter)
    small = pd.read_parquet(BASE / "data" / "exact456.parquet")
    unique = set()
    for r in rows:
        n = sum(r["roles"])
        unit = (tuple(r["roles"]), r["m"], r["task"])
        expect(unit not in unique, "repeated sweep condition")
        unique.add(unit)
        _check_generated(r)
        prior = r["without_sinks"]
        if prior["rows"] is not None:
            _check_generated(dict(r, rows=prior["rows"]))
        expect(
            r["qualified"] == sum(x["task_qualified"] for x in r["rows"])
            and len(r["rows"]) == r["evaluations"] <= r["strict_budget"],
            "sweep",
        )
        if r["status"] == "infeasible_r1_bound":
            bound = Fraction(2 * (r["m"] - n + 1), r["m"])
            expect(bound < Fraction(*TASKS[r["task"]]["minimum_r1"]), "bound")
            label = "ruled_out"
        elif r["qualified"] == r["target"]:
            label = "complete"
        elif n == 4:
            eligible = small[(small.node_count == n) & (small.edge_budget == r["m"])]
            # With four singleton roles no layer-preserving label permutations exist.
            spec = TASKS[r["task"]]
            eligible = eligible[
                (
                    eligible.single_edge_failure_retention_R1
                    >= float(Fraction(*spec["minimum_r1"]))
                )
                & (eligible.settling_time <= spec["maximum_t"])
                & (eligible.worst_case_error_energy <= spec["maximum_j"])
            ]
            expect(len(eligible) < r["target"], "four-node exclusion")
            label = "catalogue_short"
        else:
            label = "unresolved"
        counts[label] += 1
        by_task[r["task"]][label] += 1
        by_n[str(n)][label] += 1
    return dict(
        cases=len(rows),
        counts=dict(counts),
        by_task=by_task,
        by_n=by_n,
        before=sum(r["without_sinks"]["qualified"] == r["target"] for r in rows),
        improved=sum(
            r["without_sinks"]["qualified"] < r["target"] == r["qualified"]
            for r in rows
        ),
        regressed=sum(
            r["qualified"] < r["target"] == r["without_sinks"]["qualified"]
            for r in rows
        ),
    )


def audit(folder):
    raw = {
        name: load(folder, name)
        for name in (
            "generation",
            "recovery",
            "outages",
            "sweep",
            "hardening",
            "families",
        )
    }
    return dict(
        generation=generation(raw["generation"]),
        capacity=audit_capacity(),
        recovery=repair(raw["recovery"]),
        hardening=audit_hardening(raw["hardening"]),
        families=audit_families(raw["families"], raw["generation"], _check_generated),
        outages=failures(raw["outages"]),
        sweep=sweep(raw["sweep"]),
        raw_sha256={
            key: sha256((folder / f"{key}.json").read_bytes()).hexdigest()
            for key in raw
        },
    )


def verify_summary(result, recorded):
    """Compare the snapshot, allowing platform roundoff in the energy residual."""
    expected = deepcopy(recorded)
    actual_numerics = result["recovery"]["numerics"]
    expected_numerics = expected["recovery"]["numerics"]
    actual_error = actual_numerics["max_energy_error"]
    expected_error = expected_numerics["max_energy_error"]
    expect(
        0 <= actual_error < 1e-7
        and 0 <= expected_error < 1e-7
        and isclose(actual_error, expected_error, rel_tol=0.0, abs_tol=1e-12),
        "summary recovery energy residual",
    )
    expected_numerics["max_energy_error"] = actual_error
    expect(digest(result) == digest(expected), "summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE / "benchmarks")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = audit(args.input)
    path = args.input / "summary.json"
    if args.write:
        write(path, result)
    else:
        verify_summary(result, json.loads(path.read_text(encoding="utf-8")))
    print("Verified", json.dumps(result["sweep"]["counts"], sort_keys=True))
