"""Boundary probes across task presets, nonuniform roles and two generator backends."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

from .shared import BASE, environment, source_hashes, trial, write
from topolab.common import TASKS, configuration
from ooda_topology.core import generate_allowed_edges
from topolab.generation import generate

# Distinguish three causes for incomplete delivery: a mathematical exclusion,
# a producer outside the balanced family, and a small reachable catalogue.
ROLES = [
    (1, 1, 1, 1),
    (2, 2, 2, 2),
    (3, 2, 2, 2),
    (4, 3, 3, 3),
    (3, 8, 2, 2),
    (6, 6, 6, 6),
    (8, 8, 8, 8),
    (16, 20, 6, 6),
    (16, 16, 16, 16),
    (18, 18, 18, 18),
]
SEED = 121399


def probe(roles, m, task):
    r = generate(roles, m, task=task, target=3, cap=4, strict=3, seed=SEED)
    plan = r.get("plan", {})
    previous = (
        generate(
            roles, m, task=task, target=3, cap=4, strict=3, seed=SEED, use_sinks=False
        )
        if plan.get("sink_candidates")
        else r
    )
    return dict(
        without_sinks=dict(
            status=previous["status"],
            qualified=previous["qualified_count"],
            rows=previous["strict_rows"] if previous is not r else None,
        ),
        roles=roles,
        m=m,
        task=task,
        seed=SEED,
        strict_budget=3,
        target=3,
        cap=4,
        status=r["status"],
        qualified=r["qualified_count"],
        evaluations=r["strict_evaluations"],
        engine=plan.get("engine"),
        best_support=plan.get("best_balanced_support"),
        rows=r["strict_rows"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "outputs" / "bench")
    args = parser.parse_args()
    sources = source_hashes(
        [
            "topolab/" + f + ".py"
            for f in ("generation", "balanced", "construction", "common", "sinks")
        ]
        + ["data/tasks.json", "experiments/sweep.py", "ooda_topology/**/*.py"]
    )
    runs = []
    env = environment()
    for roles in ROLES:
        q = sum(roles) - 1
        for fraction in (Fraction(5, 4), Fraction(3, 2), Fraction(2), Fraction(5, 2)):
            m = min(
                int(fraction * q), len(generate_allowed_edges(configuration(roles)))
            )
            # Avoid counting rounded duplicates for the smallest scale.
            for task in TASKS:
                key = (roles, m, task)
                if any((tuple(x["roles"]), x["m"], x["task"]) == key for x in runs):
                    continue
                row = trial(
                    args.out / "sweep-trials",
                    f"{sum(roles)}_{m}_{task}",
                    lambda: probe(*key),
                    fields=[key, env],
                    sources=sources,
                )
                runs.append(row)
        print("Finished", roles, len(runs), flush=True)
    write(args.out / "sweep.json", dict(environment=env, runs=runs, sources=sources))


if __name__ == "__main__":
    main()
