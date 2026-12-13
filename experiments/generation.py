"""Clock the three callable pipelines in paired, rotating order."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns
from .shared import BASE, PLAN, environment, source_hashes, trial, write
from topolab.common import configuration, profile
from topolab.generation import generate
from ooda_topology.cross_scale.budgeted_library import run_strict_library
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.simple_constructive import build_simple_pool
from router import generate as legacy


def run(method, roles, m, target, cap, task, seed):
    start = perf_counter_ns()
    if method == "legacy":
        result = legacy(
            dict(node_count=sum(roles), edge_budget=m, task=task, seed=seed)
        )
        assert result["candidate_budget"] == cap and result["strict_budget"] == target
        route, rows = result["route"], result["strict_rows"]
    elif method == "cycle":
        condition = GenerationCondition(sum(roles), configuration(roles), m)
        pool = build_simple_pool(
            condition, method="balanced_cycle_first", count=cap, seed=seed
        )
        result = run_strict_library(
            condition,
            pool.candidates,
            profile(task),
            target_k=target,
            strict_budget=target,
            wall_clock_budget_seconds=120,
        )
        route, rows = pool.method, result.strict_rows
    elif method == "indexed":
        result = generate(
            roles, m, target=target, cap=cap, strict=target, task=task, seed=seed
        )
        route, rows = result["plan"]["engine"], result["strict_rows"]
    else:
        raise ValueError(method)
    elapsed_ns = perf_counter_ns() - start
    if not all(r["strictly_verified"] for r in rows) or len(rows) > target:
        raise ValueError("Invalid strict prefix")
    return dict(
        method=method,
        roles=roles,
        m=m,
        target=target,
        cap=cap,
        task=task,
        seed=seed,
        elapsed_ns=elapsed_ns,
        route=route,
        rows=list(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "outputs" / "bench")
    parser.add_argument(
        "--quick", action="store_true", help="indexed method only, one seed"
    )
    args = parser.parse_args()
    plan = PLAN["generation"]
    sources = source_hashes(
        [
            "topolab/" + f + ".py"
            for f in ("generation", "balanced", "construction", "common", "sinks")
        ]
        + [
            "experiments/generation.py",
            "router.py",
            "data/tasks.json",
            "data/components.json",
            "ooda_topology/**/*.py",
        ]
    )
    env = environment()
    runs = []
    for condition in plan["conditions"]:
        roles = condition["roles"]
        for m in condition["edges"]:
            for index, seed in enumerate(
                plan["seeds"][:1] if args.quick else plan["seeds"]
            ):
                methods = plan["methods"]
                offset = index % len(methods)
                for method in (
                    ["indexed"] if args.quick else methods[offset:] + methods[:offset]
                ):
                    fields = (
                        method,
                        roles,
                        m,
                        condition["target"],
                        condition["cap"],
                        plan["task"],
                        seed,
                    )
                    label = f"{sum(roles):02d}_{m:03d}_{seed}_{method}"
                    row = trial(
                        args.out / "generation-trials",
                        label,
                        lambda: run(*fields),
                        fields=[fields, env],
                        sources=sources,
                    )
                    runs.append(row)
            print(
                f"completed n={sum(roles)}, m={m}, cumulative runs={len(runs)}",
                flush=True,
            )
    name = "generation-quick" if args.quick else "generation"
    write(
        args.out / (name + ".json"),
        dict(environment=env, runs=runs, plan=plan, sources=sources),
    )


if __name__ == "__main__":
    main()
