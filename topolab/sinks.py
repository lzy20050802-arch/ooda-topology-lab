"""Residual construction for small layers where balanced graphs run out.

Reserve a few late vertices as sinks. The other vertices form a balanced core.
Allocate remaining arcs as evenly as possible to sinks. Prefer different source
components per receiver. Only arc counts and connectivity guide the proposals.
"""

from __future__ import annotations

from collections import Counter
from itertools import chain
from random import Random

from .balanced import Groups, strata, unrank


def _candidate_plans(groups: Groups, k: int):
    # A suffix of role order may receive from any earlier direct follower.
    # Keeping that invariant avoids a hidden bipartite matching subproblem.
    total = sum(map(len, groups))
    for sink_count in range(1, min(4, total - 1, k) + 1):
        cut = total - sink_count
        sizes = []
        for group in groups:
            sizes.append(max(0, min(len(group), cut)))
            cut -= len(group)
        core = tuple(group[:s] for group, s in zip(groups, sizes))
        for residual in range(
            sink_count, min(k, (total - sink_count) * sink_count) + 1
        ):
            for (covered, h), count in strata(core, k - residual).items():
                # Single-edge survival has priority. For equal coverage,
                # concentrate fewer sinks on larger balanced source regions.
                priority = (-covered - sink_count, sink_count, h, -residual)
                yield priority, tuple(sizes), residual, covered, h, count


def _attach(core, sinks, inner, remaining: int, rng: Random):
    from networkx import Graph, connected_components

    graph = Graph()
    graph.add_nodes_from(chain.from_iterable(core))
    graph.add_edges_from(inner)
    component = {v: tuple(sorted(s)) for s in connected_components(graph) for v in s}
    used = Counter()
    linked = []
    degree, extra = divmod(remaining, len(sinks))
    for i, v in enumerate(sinks):
        choices = list(chain.from_iterable(core))
        for _ in range(degree + int(i >= len(sinks) - extra)):
            # The squared norm of a consensus average over a component of
            # size b is 1/b. Spread repeated contributions before reusing it.
            u = min(
                choices,
                key=lambda x: (
                    (2 * used[component[x]] + 1) / len(component[x]),
                    rng.random(),
                ),
            )
            choices.remove(u)
            used[component[u]] += 1
            linked.append((u, v))
    return tuple(linked)


def sink_proposals(groups: Groups, k: int, *, seed: int, limit: int):
    if not limit or k <= 0:
        return
    rng = Random(seed)
    plans = sorted(_candidate_plans(groups, k))
    if not plans:
        return
    for attempt in range(limit):
        _, sizes, residual, covered, h, count = plans[
            min(attempt // max(4, limit // 4), len(plans) - 1)
        ]
        core = []
        sinks = []
        for group, size in zip(groups, sizes):
            order = rng.sample(group, len(group))
            core.append(tuple(order[:size]))
            sinks.extend(order[size:])
        rng.shuffle(sinks)
        core = tuple(core)
        inner = unrank(core, k - residual, covered, rng.randrange(count), pair_cuts=h)
        yield inner + _attach(core, sinks, inner, residual, rng)
