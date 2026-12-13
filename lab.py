"""Standalone command line for the two generation protocols and archive."""

import argparse
import json
from pathlib import Path
import csv
from fractions import Fraction

from router import DATA, generate, task_profile, GenerationCondition, OODAConfiguration
from ooda_topology.cross_scale.task_redundancy_service_v1_1 import generate_task_library


def query(edges, limit):
    with (DATA / "front7.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if int(r["edge_count"]) == edges]
    rows.sort(
        key=lambda r: (
            -Fraction(int(r["single_edge_survive_count"]), edges),
            float(r["settling_time_math_eps_0_02"]),
            float(r["worst_case_error_energy"]),
            r["topology_id"],
        )
    )
    return dict(
        scope="global front export filtered by edge count",
        matches=len(rows),
        rows=[
            dict(
                id=r["topology_id"],
                configuration=r["configuration_id"],
                edges=json.loads(r["canonical_edges_json"]),
                R1=float(r["single_edge_survival_rate"]),
                T=float(r["settling_time_math_eps_0_02"]),
                J=float(r["worst_case_error_energy"]),
            )
            for r in rows[:limit]
        ],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="mode", required=True)
    for name in ("route", "generate", "query7"):
        p = subs.add_parser(name)
        p.add_argument("--output", type=Path)
        p.add_argument("--edges", type=int, required=True)
        if name == "query7":
            p.add_argument("--limit", type=int, default=1)
            continue
        p.add_argument("--seed", type=int, default=110100)
        p.add_argument(
            "--task",
            choices=["fast_low_error", "balanced", "robust"],
            default="fast_low_error",
        )
        if name == "route":
            p.add_argument("--nodes", type=int, choices=[10, 21], default=10)
        else:
            p.add_argument(
                "--roles",
                type=int,
                nargs=4,
                required=True,
                metavar=("OBS", "ORI", "DEC", "ACT"),
            )
            p.add_argument("--strict", type=int, default=4)
            p.add_argument("--cap", type=int, default=12)
    a = cli.parse_args()
    try:
        if a.output and a.output.exists():
            cli.error("Output exists. Choose a new filename.")
        if a.mode == "query7":
            if a.limit < 1 or a.edges < 1:
                cli.error("Positive integers required")
            result = query(a.edges, a.limit)
        elif a.mode == "route":
            result = generate(
                dict(node_count=a.nodes, edge_budget=a.edges, task=a.task, seed=a.seed)
            )
        else:
            if min(a.roles) < 1 or not 4 <= sum(a.roles) <= 20:
                cli.error("Require four positive counts and 4..20 nodes")
            cond = GenerationCondition(
                sum(a.roles), OODAConfiguration(*a.roles), a.edges
            )
            spec = json.loads((DATA / "tasks.json").read_text(encoding="utf8"))[a.task]
            result = generate_task_library(
                cond,
                task_profile=task_profile(dict(task=a.task, thresholds=spec)),
                candidate_cap=a.cap,
                strict_budget=a.strict,
                seed=a.seed,
            )
    except (ValueError, TypeError) as e:
        cli.error(str(e))
    txt = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if a.output:
        with a.output.open("x", encoding="utf8") as f:
            f.write(txt + "\n")
        print(a.output)
    else:
        print(txt)


if __name__ == "__main__":
    main()
