"""Maximum support without a size-limited counting index.

A balanced layer on s vertices can have 0 or 2..s(s-1) arcs except s(s-1)-1.
At any possible size t the upper bound min(s,t) on support is attained.
When t is even, use reciprocal pairs starting with an undirected edge cover.
When t is odd, use a directed triangle followed by pairs outside its edges.
The complement of a balanced digraph is balanced, excluding the one-arc gap
at both ends. Dynamic programming allocates t across the four layers.
"""

from __future__ import annotations

from itertools import combinations
from random import Random

from ooda_topology.core import Edge

from .balanced import Groups


def possible_sizes(size: int, limit: int) -> tuple[int, ...]:
    capacity = size * (size - 1)
    return (0, *(t for t in range(2, min(capacity, limit) + 1) if t != capacity - 1))


def best_support(sizes: tuple[int, ...], surplus: int):
    """Return best support and a decoder for optimal allocations, not graph counts."""
    if surplus < 0 or surplus > sum(s * (s - 1) for s in sizes):
        return None, None
    tables = [{0: (0, 1)}]
    choices = [possible_sizes(s, surplus) for s in sizes]
    for s, options in reversed(list(zip(sizes, choices))):
        current = {}
        for t in options:
            extra = min(s, t)
            for prev, (score, count) in tables[-1].items():
                cost = t + prev
                if cost > surplus:
                    continue
                old, number = current.get(cost, (-1, 0))
                value = extra + score
                if value >= old:
                    current[cost] = value, count + (number if value == old else 0)
        tables.append(current)
    if surplus not in tables[-1]:
        return None, None

    def sample(rng: Random) -> tuple[int, ...]:
        remaining = surplus
        rank = rng.randrange(tables[-1][surplus][1])
        result = []
        for i, (s, options) in enumerate(zip(sizes, choices)):
            goal = tables[-1 - i][remaining][0]
            for t in options:
                suffix = tables[-2 - i].get(remaining - t)
                if suffix is None or min(t, s) + suffix[0] != goal:
                    continue
                if rank >= suffix[1]:
                    rank -= suffix[1]
                    continue
                result.append(t)
                remaining -= t
                break
            else:
                raise RuntimeError("Missing balanced allocation")
        return tuple(result)

    return tables[-1][surplus][0], sample


def realize_layer(group: tuple[str, ...], t: int, rng: Random) -> list[Edge]:
    """Construct a labelled maximum-support graph for a feasible arc count."""
    if not t:
        return []
    if t not in possible_sizes(len(group), t):
        raise ValueError("Impossible balanced layer edge count")
    vertices = rng.sample(group, min(t, len(group)))
    start = 3 if t % 2 else 0
    arcs = []
    if start:
        a, b, c = vertices[:3]
        arcs.extend(((a, b), (b, c), (c, a)))
    # Cover the remaining vertices by disjoint pairs plus at most one extra pair.
    pairs = [(vertices[i], vertices[i + 1]) for i in range(start, len(vertices) - 1, 2)]
    if (len(vertices) - start) % 2:
        pairs.append((vertices[0], vertices[-1]))
    needed = (t - start) // 2 - len(pairs)
    if needed:
        excluded = set(pairs) | set(combinations(vertices[:start], 2))
        options = [edge for edge in combinations(vertices, 2) if edge not in excluded]
        pairs.extend(rng.sample(options, needed))
    for a, b in pairs:
        arcs.extend(((a, b), (b, a)))
    return arcs


def realize(
    groups: Groups, allocation: tuple[int, ...], rng: Random
) -> tuple[Edge, ...]:
    return tuple(
        edge
        for group, t in zip(groups, allocation)
        for edge in realize_layer(group, t, rng)
    )
