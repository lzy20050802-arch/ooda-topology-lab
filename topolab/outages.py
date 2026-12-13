"""Exact single and simultaneous double edge deletions by bit-parallel reachability.

Results concern structural reachability under uniform deletion sets. They are
not empirical packet-delivery probabilities. Bit positions encode failures,
not vertices. The graph itself stays in adjacency-list form.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from math import comb
from typing import Sequence

from .common import check_int, configuration

Edge = tuple[str, str]


def _propagate(adjacency, root: int, failed: list[int], width: int):
    """Least fixed point of reachability, one bit per independent scenario."""
    universe = (1 << width) - 1
    reached = [0] * len(adjacency)
    reached[root] = universe
    queue = deque([root])
    pending = {root}
    while queue:
        u = queue.popleft()
        pending.remove(u)
        for v, i in adjacency[u]:
            bits = reached[u] & ~(failed[i] | reached[v])
            if bits:
                reached[v] |= bits
                if v not in pending:
                    queue.append(v)
                    pending.add(v)
    lost = [universe ^ bits for bits in reached]
    union = 0
    for mask in lost:
        union |= mask
    return lost, union


def _pair_blocks(m: int, max_bits: int):
    """Lexicographic rows (i,j), i<j. Hold only whole rows up to max_bits."""
    start = 0
    while start < m - 1:
        offsets = [0]
        stop = start
        while stop < m - 1 and offsets[-1] + m - 1 - stop <= max_bits:
            offsets.append(offsets[-1] + m - 1 - stop)
            stop += 1
        if stop == start:
            raise ValueError("block_bits must hold at least one row")
        width = offsets[-1]
        masks = [0] * m
        column = 0
        pos = 0
        for i in range(start, m):
            # Previous rows contain this column one position after column i-1.
            masks[i] = column
            column <<= 1
            if i < stop:
                masks[i] |= ((1 << (m - 1 - i)) - 1) << pos
                column |= 1 << pos
                pos += m - 1 - i
        yield start, offsets, masks, width
        start = stop


def _indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _witness(nodes, edges, lost, bit, ids):
    return dict(
        indices=list(ids),
        failed_edges=[list(edges[i]) for i in ids],
        unreachable=[v for v, mask in zip(nodes, lost) if (mask >> bit) & 1],
    )


def outages(
    nodes: Sequence[str],
    edges: Sequence[Edge],
    root: str,
    *,
    block_bits: int = 65536,
    examples: int = 4,
) -> dict:
    """Compute R1, R2, outage counts and minimal two-edge cuts on a reachable graph.

    The edge order is preserved. A minimal pair disconnects the graph while
    both of its constituent single-edge deletions preserve it individually.
    """
    names = tuple(nodes)
    if not names or any(not isinstance(v, str) or not v for v in names):
        raise ValueError("Expected nonempty node names")
    pos = {v: i for i, v in enumerate(names)}
    if len(pos) != len(names) or root not in pos:
        raise ValueError("Duplicate nodes or missing root")
    m = len(edges)
    check_int(m, 2, 8192, "edges")
    check_int(block_bits, m - 1, 262144, "block_bits")
    check_int(examples, 0, 512, "examples")
    adjacency = [[] for _ in names]
    seen = set()
    for i, edge in enumerate(edges):
        if (
            not isinstance(edge, (list, tuple))
            or len(edge) != 2
            or not all(isinstance(v, str) for v in edge)
        ):
            raise ValueError("Expected edge pairs")
        u, v = edge
        if u not in pos or v not in pos or u == v or (u, v) in seen:
            raise ValueError("Unknown endpoint, loop, or duplicate arc")
        seen.add((u, v))
        adjacency[pos[u]].append((pos[v], i))

    # The extra high bit is an intact graph, validating the denominator.
    lost, unsafe = _propagate(adjacency, pos[root], [1 << i for i in range(m)], m + 1)
    if unsafe >> m:
        raise ValueError("Original graph must be root-reachable")
    critical = list(_indices(unsafe))
    one = [_witness(names, edges, lost, i, (i,)) for i in critical]
    safe = m - len(critical)
    lost_one = [mask.bit_count() for mask in lost]
    node_pair = [0] * len(names)
    pair_cuts = [0] * m
    failed_pairs = 0
    minimal = 0
    witnesses = []

    for start, offsets, failures, width in _pair_blocks(m, block_bits):
        lost, unsafe = _propagate(adjacency, pos[root], failures, width)
        failed_pairs += unsafe.bit_count()
        for index, mask in enumerate(lost):
            node_pair[index] += mask.bit_count()
        # Remove supersets of already critical singletons.
        for i in critical:
            unsafe &= ~failures[i]
        minimal += unsafe.bit_count()
        if not unsafe:
            continue
        for i in range(start, m):
            pair_cuts[i] += (unsafe & failures[i]).bit_count()
        for bit in _indices(unsafe):
            if len(witnesses) >= examples:
                break
            row = bisect_right(offsets, bit) - 1
            i = start + row
            j = i + 1 + bit - offsets[row]
            witnesses.append(_witness(names, edges, lost, bit, (i, j)))
    pairs = comb(m, 2)
    if comb(safe, 2) - minimal != pairs - failed_pairs or sum(pair_cuts) != 2 * minimal:
        raise RuntimeError("Nonmonotone reachability or inconsistent pair accounting")
    return dict(
        nodes=list(names),
        root=root,
        edges=[list(e) for e in edges],
        edge_count=m,
        single_safe=safe,
        R1=safe / m,
        pair_count=pairs,
        pair_safe=pairs - failed_pairs,
        R2=(pairs - failed_pairs) / pairs,
        critical_singles=one,
        minimal_pair_count=minimal,
        minimal_pair_examples=witnesses,
        pair_participation=pair_cuts,
        node_outages={
            v: dict(single=lost_one[i], double=node_pair[i])
            for i, v in enumerate(names)
            if v != root
        },
    )


def analyze(roles, edges, *, examples: int = 4):
    """OODA entry point. Validate roles and add the original strict T/J metrics."""
    from ooda_topology.core import normalize_edges
    from ooda_topology.search.performance_core_factorization import (
        edges_to_performance_core,
    )
    from ooda_topology.cross_scale.constructive_certificate import (
        evaluate_certified_or_strict,
    )

    config = configuration(roles)
    canonical = normalize_edges(config, edges)
    result = outages(
        config.canonical_nodes, canonical, config.root_node, examples=examples
    )
    root_incoming, code = edges_to_performance_core(config, canonical)
    value, backend = evaluate_certified_or_strict(
        "outage-analysis", code, config.node_count - 1
    )
    if result["single_safe"] != value.survive_count + root_incoming:
        raise RuntimeError("Strict and bit-parallel singleton counts disagree")
    result.update(
        roles=list(roles),
        T=value.settling_time,
        J=value.energy,
        backend=backend,
        settling_interval_width=value.settling_interval_width,
        lyapunov_residual=value.lyapunov_residual_relative,
    )
    return result
