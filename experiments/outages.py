"""Independent removal-by-removal reference and paired structural benchmark."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
from random import Random
from time import perf_counter_ns

from ooda_topology.core import generate_allowed_edges
from topolab.common import configuration
from topolab.outages import outages
from .shared import BASE, PLAN, digest, environment, write


def bfs_reference(nodes, edges, root):
    """Re-use the adjacency list, traversing once for every distinct deletion set."""
    pos = {v: i for i, v in enumerate(nodes)}
    adj = [[] for _ in nodes]
    for i, (u, v) in enumerate(edges):
        adj[pos[u]].append((pos[v], i))
    m = len(edges)
    origin = pos[root]

    def disconnected(a, b, loss):
        seen = [False] * len(nodes)
        seen[origin] = True
        walk = [origin]
        for u in walk:
            for v, index in adj[u]:
                if not seen[v] and index != a and index != b:
                    walk.append(v)
                    seen[v] = True
        if len(walk) == len(nodes):
            return False
        for i, reached in enumerate(seen):
            if not reached:
                loss[i] += 1
        return True

    first = [0] * len(nodes)
    second = [0] * len(nodes)
    critical = {i for i in range(m) if disconnected(i, -1, first)}
    lost = 0
    counts = [0] * m
    for i, j in combinations(range(m), 2):
        if disconnected(i, j, second):
            lost += 1
            if i not in critical and j not in critical:
                counts[i] += 1
                counts[j] += 1
    return dict(
        single_safe=m - len(critical),
        pair_safe=comb(m, 2) - lost,
        minimal_pair_count=sum(counts) // 2,
        pair_participation=counts,
        node_outages={
            v: dict(single=first[i], double=second[i])
            for i, v in enumerate(nodes)
            if v != root
        },
    )


def shared_fields(result):
    return {
        k: result[k]
        for k in (
            "single_safe",
            "pair_safe",
            "minimal_pair_count",
            "pair_participation",
            "node_outages",
        )
    }


def archive():
    data = json.loads((BASE / "data" / "replication.json").read_text(encoding="utf-8"))
    seen = {}
    for rec in data["records"]:
        config = configuration(rec["condition"]["configuration"])
        for method in rec["methods"].values():
            for row in method["strict_rows"]:
                key = row["topology_id"]
                inputs = config.canonical_nodes, row["edges"], row["survive_count"]
                if key in seen and seen[key] != inputs:
                    raise ValueError("Conflicting archived graph ID")
                seen[key] = inputs
    return seen


def sample_graph(n, m):
    """Seeded legal graph with a forward spanning chain and random extra links."""
    sizes = [n // 4] * 4
    sizes[-1] += n % 4
    c = configuration(sizes)
    nodes = c.canonical_nodes
    chain = list(zip(nodes, nodes[1:]))
    options = sorted(set(generate_allowed_edges(c)) - set(chain))
    return (
        nodes,
        chain + Random(n * 10000 + m).sample(options, m - len(chain)),
        c.root_node,
    )


def run(quick=False):
    plan = PLAN["outages"]
    graphs = archive()
    checks = []
    for key, (nodes, edges, safe) in sorted(graphs.items())[: 8 if quick else None]:
        reference = bfs_reference(nodes, edges, "OBS1")
        bit = outages(nodes, edges, "OBS1")
        if reference != shared_fields(bit) or safe != bit["single_safe"]:
            raise RuntimeError(f"Disagreement for {key}")
        checks.append(
            dict(
                id=key,
                n=len(nodes),
                m=len(edges),
                single_safe=safe,
                pair_safe=bit["pair_safe"],
                pair_count=bit["pair_count"],
                minimal_pairs=bit["minimal_pair_count"],
                digest=digest(reference),
            )
        )
    timings = []
    for n, m in plan["stress_graphs"][: 1 if quick else None]:
        inputs = sample_graph(n, m)
        times = {"bfs": [], "bits": []}
        outputs = {}
        for i in range(1 if quick else plan["timing_repeats"]):
            funcs = [("bits", outages), ("bfs", bfs_reference)]
            for name, fn in funcs if i % 2 == 0 else reversed(funcs):
                t = perf_counter_ns()
                result = fn(*inputs)
                times[name].append(perf_counter_ns() - t)
                outputs[name] = shared_fields(result)
            if outputs["bits"] != outputs["bfs"]:
                raise RuntimeError(f"Stress graph disagreement n={n}")
        timings.append(
            dict(
                n=n,
                m=m,
                times_ns=times,
                reference=outputs["bfs"],
                input_sha256=digest(inputs),
            )
        )
    return dict(environment=environment(), checks=checks, timings=timings, plan=plan)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE / "outputs" / "bench")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    data = run(args.quick)
    write(args.out / ("outages-quick.json" if args.quick else "outages.json"), data)
    print("Matched archive graphs", len(data["checks"]))
