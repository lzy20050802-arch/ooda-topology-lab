"""Compare three methods on the same fifteen historical scenario inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns
from .shared import BASE, PLAN, environment, source_hashes, trial, write
from topolab.recovery import recover, scenarios


def compare(s, method, plan):
    start = perf_counter_ns()
    result = recover(s, budget=plan["strict_cap"], method=method, seed=plan["seed"])
    result["elapsed_ns"] = perf_counter_ns() - start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "outputs" / "bench")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    plan = PLAN["repair"]
    sources = source_hashes(
        [
            "topolab/cuts.py",
            "topolab/recovery.py",
            "topolab/task_repair.py",
            "topolab/common.py",
            "data/scenarios.json",
            "data/tasks.json",
            "experiments/recovery.py",
            "ooda_topology/**/*.py",
        ]
    )
    env = environment()
    runs = []
    for i, (label, s) in enumerate(scenarios().items()):
        if args.quick and i >= 3:
            break
        methods = plan["methods"]
        pos = i % len(methods)
        for method in methods[pos:] + methods[:pos]:
            row = trial(
                args.out / "repair-trials",
                label + "_" + method,
                lambda: compare(s, method, plan),
                fields=[label, method, env],
                sources=sources,
            )
            runs.append(row)
        print(
            label,
            [(r["method"], r["best_observed_cost"], len(r["rows"])) for r in runs[-3:]],
            flush=True,
        )
    name = "recovery-quick" if args.quick else "recovery"
    write(
        args.out / (name + ".json"),
        dict(environment=env, plan=plan, sources=sources, runs=runs),
    )


if __name__ == "__main__":
    main()
