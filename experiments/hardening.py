"""Task-specific experiments, separate from the multi-objective recovery comparison."""

from __future__ import annotations

import argparse
from hashlib import sha256
from math import ceil
from pathlib import Path
from time import perf_counter_ns

from ooda_topology.core import generate_allowed_edges
from ooda_topology.reconfiguration.protocol import FaultScenario
from topolab.common import configuration
from topolab.hardening import METHODS, harden
from topolab.recovery import scenarios
from .shared import BASE, environment, source_hashes, trial, write

DESIGN = dict(
    study="retention-curve-v1",
    historical="15 Step88 cases",
    extra="10 deterministic synthetic graphs with three failures each",
    configurations=[
        [3, 3, 3, 2],
        [4, 2, 4, 3],
        [3, 5, 3, 4],
        [4, 5, 5, 3],
        [5, 4, 6, 4],
    ],
    extra_percent=[35, 75],
    salt="retention-v1-121361",
    methods=list(METHODS),
    strict_cap=8,
    max_cost=16,
    objective="first strictly robust witness in ascending cost order",
    thresholds="data/tasks.json",
)


def synthetic():
    """Build inputs from a hash-ordered layer-respecting tree plus extra arcs."""
    for roles in DESIGN["configurations"]:
        config = configuration(roles)
        nodes = list(config.canonical_nodes)
        for extra in DESIGN["extra_percent"]:
            name = f"synthetic_{len(nodes)}_{extra}"

            def rank(value):
                return sha256(f"{DESIGN['salt']}|{name}|{value}".encode()).digest()

            # Same-layer predecessors may also be parents. The root stays first.
            sequence = ["OBS1"]
            for group in config.nodes_by_layer.values():
                sequence.extend(sorted((v for v in group if v != "OBS1"), key=rank))
            tree = {
                (min(sequence[:i], key=lambda u: rank((u, v))), v)
                for i, v in enumerate(sequence)
                if i
            }
            options = {
                e for e in generate_allowed_edges(config) if e[1] != "OBS1"
            } - tree
            edges = tree | set(
                sorted(options, key=rank)[: ceil(len(tree) * extra / 100)]
            )
            edge = min(tree, key=lambda e: rank(("edge", e)))
            follower = min(nodes[1:], key=lambda v: rank(("follower", v)))
            for kind, failure in (
                ("edge", dict(failed_edges=[edge])),
                ("follower", dict(failed_nodes=[follower])),
                ("root", dict(failed_nodes=["OBS1"])),
            ):
                yield FaultScenario(
                    name + "_" + kind, config, tuple(sorted(edges)), **failure
                )


def cases():
    return {**scenarios(), **{s.scenario_id: s for s in synthetic()}}


def measure(s, method):
    start = perf_counter_ns()
    result = harden(
        s, method=method, max_cost=DESIGN["max_cost"], budget=DESIGN["strict_cap"]
    )
    result["elapsed_ns"] = perf_counter_ns() - start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "outputs" / "bench")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    env = environment()
    sources = source_hashes(
        [
            "topolab/retention.py",
            "topolab/hardening.py",
            "topolab/cuts.py",
            "topolab/recovery.py",
            "topolab/common.py",
            "data/scenarios.json",
            "data/tasks.json",
            "experiments/hardening.py",
            "ooda_topology/**/*.py",
        ]
    )
    runs = []
    curves = {}
    for i, (name, s) in enumerate(cases().items()):
        if args.quick and i not in (5, 15):
            continue
        order = i % len(METHODS)
        result = {}
        for method in METHODS[order:] + METHODS[:order]:
            run = trial(
                args.out / "hardening-trials",
                name + "_" + method,
                lambda: measure(s, method),
                fields=[name, method, env, DESIGN],
                sources=sources,
            )
            curve = run.pop("curve")
            if curves.setdefault(name, curve) != curve:
                raise ValueError("Curve changed across methods")
            runs.append(dict(scenario_id=name, **run))
            result[method] = run["best_cost"]
        print(name, result, flush=True)
    filename = "hardening-quick" if args.quick else "hardening"
    write(
        args.out / (filename + ".json"),
        dict(environment=env, plan=DESIGN, sources=sources, runs=runs, curves=curves),
    )


if __name__ == "__main__":
    main()
