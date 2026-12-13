"""Exact index for labelled balanced digraphs by arc count, support and pair cuts.

Vertex elimination remembers (out - in, min(in,2), pair_pending). The last bit
records a possible isolated reciprocal pair with an already eliminated vertex.
Sorting states preserves counts. Decoding always keeps the actual labels.
See docs/Generation.md for the derivation and limits.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import gcd
from typing import Iterator

from ooda_topology.core import Edge

INDEX_LIMIT = 7
State = tuple[tuple[int, int, bool], ...]
Groups = tuple[tuple[str, ...], ...]
Counts = dict[tuple[int, int, int], int]
EMPTY = (0, 0, False)


@lru_cache(maxsize=256)
def _options(neighbours: int, delta: int):
    """0 absent, 1 out, 2 in, 3 both relative to the eliminated node."""
    return tuple(
        (mask, sum(m.bit_count() for m in mask))
        for mask in product(range(4), repeat=neighbours)
        if mask.count(1) - mask.count(2) == -delta
    )


def _branches(state: State):
    (delta, arrival, pending), rest = state[0], state[1:]
    for mask, cost in _options(len(rest), delta):
        degree = arrival + mask.count(2) + mask.count(3)
        lone_pair = delta == arrival == 0 and cost == 2 and 3 in mask
        next_state = tuple(
            (
                d + (m == 2) - (m == 1),
                min(2, a + (m & 1)),
                (flag and not m) or (lone_pair and m == 3 and d == a == 0),
            )
            for (d, a, flag), m in zip(rest, mask)
        )
        if any(abs(d) >= len(rest) for d, _, _ in next_state):
            continue
        penalty = int(degree == 1) + int(pending and cost == 0)
        yield mask, cost, int(degree > 0), penalty, next_state


@lru_cache(maxsize=16384)
def _polynomial(state: State) -> Counts:
    """Number of completions by (arcs, vertices touched, minimal cut pairs)."""
    if not state:
        return {(0, 0, 0): 1}
    total: Counter = Counter()
    transitions = Counter(
        (k, c, h, tuple(sorted(rest))) for _, k, c, h, rest in _branches(state)
    )
    for (cost, active, penalty, rest), multiplicity in transitions.items():
        for (k, c, h), number in _polynomial(rest).items():
            total[k + cost, c + active, h + penalty] += multiplicity * number
    return dict(sorted(total.items()))


def layer_counts(size: int) -> dict[tuple[int, int], int]:
    if type(size) is not int or not 0 <= size <= INDEX_LIMIT:
        raise ValueError(f"Exact layer size must be in 0..{INDEX_LIMIT}")
    counts = Counter()
    for (k, c, _), n in _polynomial((EMPTY,) * size).items():
        counts[k, c] += n
    return dict(counts)


@lru_cache(maxsize=48)
def _suffix(sizes: tuple[int, ...]) -> Counts:
    if not sizes:
        return {(0, 0, 0): 1}
    if sizes[0] > INDEX_LIMIT:
        raise ValueError(
            f"Use constructive mode above {INDEX_LIMIT} vertices per layer"
        )
    combined = Counter()
    suffix = _suffix(sizes[1:])
    for (k, c, h), number in _polynomial((EMPTY,) * sizes[0]).items():
        for (j, d, w), tail in suffix.items():
            combined[k + j, c + d, h + w] += number * tail
    return dict(sorted(combined.items()))


def strata(groups: Groups, surplus: int) -> dict[tuple[int, int], int]:
    """Largest support first, then fewest minimal pair cuts."""
    counts = _suffix(tuple(map(len, groups)))
    cells = [((c, h), count) for (k, c, h), count in counts.items() if k == surplus]
    return dict(sorted(cells, key=lambda item: (-item[0][0], item[0][1])))


def histogram(groups: Groups, surplus: int) -> dict[int, int]:
    counts = Counter()
    for (c, h), n in strata(groups, surplus).items():
        counts[c] += n
    return dict(counts)


def _decode_layer(group: tuple[str, ...], k: int, c: int, h: int, rank: int):
    state = (EMPTY,) * len(group)
    edges = []
    while state:
        for mask, cost, active, penalty, rest in _branches(state):
            count = _polynomial(tuple(sorted(rest))).get(
                (k - cost, c - active, h - penalty), 0
            )
            if rank >= count:
                rank -= count
                continue
            for m, node in zip(mask, group[1:]):
                if m & 1:
                    edges.append((group[0], node))
                if m & 2:
                    edges.append((node, group[0]))
            k, c, h = k - cost, c - active, h - penalty
            state, group = rest, group[1:]
            break
        else:
            raise RuntimeError("Layer rank exceeds its coefficient")
    if k or c or h or rank:
        raise RuntimeError("Layer rank did not terminate")
    return edges


def unrank(
    groups: Groups,
    surplus: int,
    covered: int,
    rank: int,
    *,
    pair_cuts: int | None = None,
) -> tuple[Edge, ...]:
    """Decode a zero-based index, optionally pinned to a specific pair-cut count."""
    sizes = tuple(map(len, groups))
    if type(rank) is not int or rank < 0:
        raise ValueError("Expected nonnegative integer rank")
    if pair_cuts is None:
        for (c, h), n in strata(groups, surplus).items():
            if c != covered:
                continue
            if rank < n:
                pair_cuts = h
                break
            rank -= n
    if pair_cuts is None or rank >= _suffix(sizes).get(
        (surplus, covered, pair_cuts), 0
    ):
        raise ValueError("Rank outside the selected coverage group")
    edges = []
    for i, group in enumerate(groups):
        suffix = _suffix(sizes[i + 1 :])
        for (k, c, h), count in _polynomial((EMPTY,) * len(group)).items():
            remaining = suffix.get((surplus - k, covered - c, pair_cuts - h), 0)
            if rank >= count * remaining:
                rank -= count * remaining
                continue
            local_rank, rank = divmod(rank, remaining)
            edges.extend(_decode_layer(group, k, c, h, local_rank))
            surplus -= k
            covered -= c
            pair_cuts -= h
            break
        else:
            raise RuntimeError("Incomplete index")
    return tuple(edges)


def rank_order(total: int, seed: int, label: object, limit: int) -> Iterator[int]:
    """Visit a deterministic prefix of a permutation. No rejection sampling."""
    key = sha256(f"{seed}/{label}".encode()).digest()
    start = int.from_bytes(key[:16]) % total
    stride = int.from_bytes(key[16:]) % total or 1
    while gcd(stride, total) != 1:
        stride += 1
    for i in range(min(total, limit)):
        yield (start + i * stride) % total
