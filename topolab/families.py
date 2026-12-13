"""One graph per role-preserving isomorphism class of balanced broadcasts.

The root stays fixed. The four layers are independent, so we enumerate and
quotient only small layers and unrank products of their orbits. No global
permutation search or graph hashes are used to establish equivalence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations
from math import log, prod

from ooda_topology.core import normalize_edges
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.simple_constructive import _structure
from ooda_topology.cross_scale.budgeted_library import run_strict_library
from .balanced import rank_order
from .common import TASKS, check_int, configuration, profile, qualifies
from .generation import certify

LIMIT = 5
ENGINE = "role_isomorphism"


def _groups(config):
    groups = tuple(
        tuple(v for v in layer if v != config.root_node)
        for layer in config.nodes_by_layer.values()
    )
    if max(map(len, groups)) > LIMIT:
        raise ValueError(
            "Family indexing supports at most 5 non-root vertices in each role"
        )
    return groups


def _balanced_arcs(size):
    """Decide all incidences at one vertex, then forget it."""

    def walk(i, delta, edges):
        if i == size:
            yield edges
            return
        future = range(i + 1, size)
        for out_degree in range(len(future) + 1):
            in_degree = delta[i] + out_degree
            if not 0 <= in_degree <= len(future):
                continue
            for out in combinations(future, out_degree):
                for inc in combinations(future, in_degree):
                    rest = list(delta)
                    for v in out:
                        rest[v] -= 1
                    for v in inc:
                        rest[v] += 1
                    if any(abs(rest[v]) > len(future) - 1 for v in future):
                        continue
                    arcs = tuple((i, v) for v in out) + tuple((v, i) for v in inc)
                    yield from walk(i + 1, rest, edges + arcs)

    yield from walk(0, [0] * size, ())


def _code(size, edges, permutation):
    return sum(1 << (size * permutation[u] + permutation[v]) for u, v in edges)


def _arcs(size, mask):
    return tuple(divmod(bit, size) for bit in range(size * size) if mask & (1 << bit))


def _level(edges):
    incoming = Counter(v for u, v in edges)
    pairs = sum(
        u < v and incoming[u] == incoming[v] == 1 and (v, u) in edges for u, v in edges
    )
    return len(edges), len(incoming), sum(d == 1 for d in incoming.values()) + pairs


@lru_cache(maxsize=LIMIT + 1)
def catalogue(size):
    """Map (arcs, coverage, minimal pair cuts) to (representative, orbit size)."""
    check_int(size, 0, LIMIT, "layer size")
    seen = set()
    result = defaultdict(list)
    identity = tuple(range(size))
    transforms = tuple(permutations(identity))
    for edges in _balanced_arcs(size):
        if _code(size, edges, identity) in seen:
            continue
        orbit = {_code(size, edges, p) for p in transforms}
        seen.update(orbit)
        result[_level(edges)].append((min(orbit), len(orbit)))
    return {key: tuple(sorted(values)) for key, values in sorted(result.items())}


def _name(sizes, codes):
    return ".".join(map(str, sizes)) + "/" + ".".join(f"{x:x}" for x in codes)


def family_key(roles, edges):
    """Canonical ID for a broadcast with internal arcs confined to their own layer."""
    config = configuration(roles)
    groups = _groups(config)
    normalized = normalize_edges(config, edges)
    root = config.root_node
    if sum(u == root for u, v in normalized) != config.node_count - 1 or any(
        v == root or (u != root and u[:3] != v[:3]) for u, v in normalized
    ):
        raise ValueError(
            "Expected a fixed-root broadcast with within-role internal arcs"
        )
    codes = []
    for group in groups:
        positions = {v: i for i, v in enumerate(group)}
        local = [(positions[u], positions[v]) for u, v in normalized if u in positions]
        size = len(group)
        codes.append(min(_code(size, local, p) for p in permutations(range(size))))
    return _name(tuple(map(len, groups)), codes)


@lru_cache(maxsize=64)
def counts(sizes):
    """Numbers of distinct structures and labelled graphs for each stratum."""
    if not sizes:
        return {(0, 0, 0): (1, 1)}
    suffix = counts(sizes[1:])
    total = defaultdict(lambda: [0, 0])
    for (k, c, h), reps in catalogue(sizes[0]).items():
        mult = sum(n for _, n in reps)
        for (j, d, w), (classes, labels) in suffix.items():
            cell = total[k + j, c + d, h + w]
            cell[0] += len(reps) * classes
            cell[1] += mult * labels
    return {key: tuple(value) for key, value in sorted(total.items())}


def decode(groups, level, rank):
    """Unrank one representative and report how many labelled graphs it stands for."""
    sizes = tuple(map(len, groups))
    amount = counts(sizes).get(level, (0, 0))[0]
    if type(rank) is not int or not 0 <= rank < amount:
        raise ValueError("Rank outside the structure stratum")
    codes = []
    multiplicities = []
    edges = []
    for pos, group in enumerate(groups):
        suffix = counts(sizes[pos + 1 :])
        for local, reps in catalogue(len(group)).items():
            rest = tuple(x - y for x, y in zip(level, local))
            length = suffix.get(rest, (0, 0))[0]
            if rank >= length * len(reps):
                rank -= length * len(reps)
                continue
            i, rank = divmod(rank, length)
            mask, orbit = reps[i]
            codes.append(mask)
            multiplicities.append(orbit)
            edges.extend((group[u], group[v]) for u, v in _arcs(len(group), mask))
            level = rest
            break
        else:
            raise RuntimeError("Inconsistent family count")
    return tuple(edges), _name(sizes, codes), prod(multiplicities)


def families(roles, edges: int, *, target=4, task="fast_low_error", seed=110100):
    """Request K distinct structural families. Shortages are explicit and class-specific."""
    config = configuration(roles)
    condition = GenerationCondition(config.node_count, config, edges)
    groups = _groups(config)
    sizes = tuple(map(len, groups))
    check_int(seed, 0, 2**31 - 1, "seed")
    check_int(target, 1, 64, "target")
    spec = profile(task)
    star = tuple((config.root_node, v) for group in groups for v in group)
    k = edges - len(star)
    levels = sorted(
        (
            (c, h, num, labels)
            for (j, c, h), (num, labels) in counts(sizes).items()
            if j == k and qualifies(k + c, edges, log(50), 0.5, task)
        ),
        key=lambda x: (-x[0], x[1]),
    )
    total = sum(num for c, h, num, labels in levels)
    plan = dict(
        engine=ENGINE,
        qualified_families=str(total),
        qualified_labels=str(sum(labels for c, h, num, labels in levels)),
        strata=[
            dict(covered=c, pair_cuts=h, families=str(num), labels=str(labels))
            for c, h, num, labels in levels
        ],
    )
    pool = []
    metadata = {}
    for c, h, num, _ in levels:
        for rank in rank_order(
            num, seed, (sizes, k, c, h, "family"), target - len(pool)
        ):
            ext, key, labels = decode(groups, (k, c, h), rank)
            item = _structure(
                condition, star + ext, method=ENGINE, seed=seed, attempt=len(pool)
            )
            pool.append(item)
            metadata[item.topology_id] = (key, labels)
        if len(pool) == target:
            break
    rows = []
    if pool:
        result = run_strict_library(
            condition,
            tuple(pool),
            spec,
            target_k=target,
            strict_budget=target,
            wall_clock_budget_seconds=120,
        )
        for row in result.strict_rows:
            proof = certify(condition, row["edges"])
            key, labels = metadata[row["topology_id"]]
            if (
                not proof
                or not row["strictly_verified"]
                or not row["task_qualified"]
                or proof["survive_count"] != row["survive_count"]
            ):
                raise RuntimeError("Family candidate failed the strict evaluation")
            rows.append(
                dict(
                    row,
                    certificate=proof,
                    proposed_by=ENGINE,
                    family_id=key,
                    multiplicity=str(labels),
                )
            )
    if len(rows) != min(total, target) or len({x["family_id"] for x in rows}) != len(
        rows
    ):
        raise RuntimeError("Unexpected number of independent families")
    return dict(
        roles=list(roles),
        edge_count=edges,
        task=task,
        thresholds=TASKS[task],
        seed=seed,
        target=target,
        cap=target,
        strict_budget=target,
        plan=plan,
        status="target_reached" if len(rows) == target else "balanced_family_shortage",
        strict_rows=rows,
        strict_evaluations=len(rows),
        qualified_count=len(rows),
        all_bounds_count=sum(x["certificate"]["reaches_all_bounds"] for x in rows),
    )
