"""Independent role-isomorphism audit for all four generation methods.

Reconstruct local types as sorted relabelled adjacency lists. Use the lexically
first tuple, independent of the generator's integer bit-mask ordering. Check
the number of balanced classes per edge count separately by Burnside's lemma.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial, log, prod

from topolab.balanced import strata
from topolab.common import configuration, qualifies
from topolab.families import catalogue, counts
from .shared import PLAN


def check(ok, label):
    if not ok:
        raise ValueError("Family audit failed: " + label)


def _fixed(size, p):
    """Balance and size polynomial for arc sets fixed by one permutation."""
    todo = {(u, v) for u in range(size) for v in range(size) if u != v}
    zero = (0,) * size
    poly = Counter({(0, zero): 1})
    while todo:
        u, v = min(todo)
        step = [0] * size
        k = 0
        while (u, v) in todo:
            todo.remove((u, v))
            k += 1
            step[u] += 1
            step[v] -= 1
            u, v = p[u], p[v]
        moved = Counter()
        for (a, prev), n in poly.items():
            moved[(a + k, tuple(x + y for x, y in zip(prev, step)))] += n
        poly.update(moved)
    return Counter({a: n for (a, imbalance), n in poly.items() if imbalance == zero})


@lru_cache(maxsize=6)
def burnside(size):
    counts = Counter()
    for p in permutations(range(size)):
        counts.update(_fixed(size, p))
    check(all(x % factorial(size) == 0 for x in counts.values()), "group size")
    return {k: v // factorial(size) for k, v in counts.items()}


@lru_cache(maxsize=8192)
def local_type(size, arcs):
    orbit = {
        tuple(sorted((p[u], p[v]) for u, v in arcs)) for p in permutations(range(size))
    }
    return min(orbit), len(orbit)


def identity(roles, edges):
    config = configuration(roles)
    root = config.root_node
    root_targets = {v for u, v in edges if u == root}
    internal = {(u, v) for u, v in edges if u != root}
    check(
        root_targets == set(config.canonical_nodes) - {root}
        and all(u[:3] == v[:3] and v != root for u, v in internal),
        "within-layer domain",
    )
    codes = []
    weights = []
    for group in config.nodes_by_layer.values():
        items = sorted(set(group) - {root})
        idx = {v: i for i, v in enumerate(items)}
        arcs = tuple(sorted((idx[u], idx[v]) for u, v in internal if u in idx))
        label, mult = local_type(len(idx), arcs)
        codes.append(label)
        weights.append(mult)
    return (tuple(roles), tuple(codes)), prod(weights)


def audit_families(data, generation, check_generated):
    sizes = {}
    for b in range(6):
        by_edges = Counter()
        for (k, c, h), reps in catalogue(b).items():
            by_edges[k] += len(reps)
        check(by_edges == burnside(b), "Burnside count")
        sizes[str(b)] = sum(by_edges.values())
    plan = PLAN["generation"]
    check(data["plan"] == plan, "conditions")
    units = Counter(
        (tuple(c["roles"]), m, seed, c["target"])
        for c in plan["conditions"]
        for m in c["edges"]
        for seed in plan["seeds"]
    )
    check(
        units
        == Counter(
            (tuple(r["roles"]), r["m"], r["seed"], r["target"]) for r in data["runs"]
        ),
        "paired design",
    )
    matched = {}
    reverse = {}
    pool = defaultdict(list)
    for r in data["runs"] + generation["runs"]:
        roles = r["roles"]
        m = r["m"]
        method = r["method"]
        if method == "families":
            check_generated(r)
            config = configuration(roles)
            groups = tuple(
                tuple(x for x in g if x != "OBS1")
                for g in config.nodes_by_layer.values()
            )
            totals = counts(tuple(map(len, groups)))
            k = m - sum(roles) + 1
            weighted = {
                (c, h): weight for (j, c, h), (_, weight) in totals.items() if j == k
            }
            check(weighted == strata(groups, k), "independent labelled counts")
            eligible = [
                (c, h, n, w)
                for (j, c, h), (n, w) in totals.items()
                if j == k and qualifies(k + c, m, log(50), 0.5, r["task"])
            ]
            ordered = sorted(eligible, key=lambda p: (-p[0], p[1]))
            check(
                r["plan"]["strata"]
                == [
                    dict(covered=c, pair_cuts=h, families=str(n), labels=str(w))
                    for c, h, n, w in ordered
                ],
                "capacity by level",
            )
            check(
                int(r["plan"]["qualified_families"]) == sum(x[2] for x in eligible)
                and int(r["plan"]["qualified_labels"]) == sum(x[3] for x in eligible),
                "capacity",
            )
            check(
                r["task"] == plan["task"]
                and r["target"]
                == r["strict_budget"]
                == r["qualified_count"]
                == len(r["rows"])
                and all(x["task_qualified"] for x in r["rows"]),
                "qualified",
            )
        families = set()
        labels = set()
        for x in r["rows"]:
            if not x["task_qualified"]:
                continue
            name, multiplicity = identity(roles, x["edges"])
            if method == "families":
                check(
                    multiplicity == int(x["multiplicity"])
                    and matched.setdefault(x["family_id"], name) == name
                    and reverse.setdefault(name, x["family_id"]) == x["family_id"],
                    "orbit identity",
                )
            families.add(name)
            labels.add(x["topology_id"])
        if method == "families":
            check(len(families) == len(r["rows"]), "structural duplicates in a batch")
        pool[sum(roles), m, method].append((families, labels, r))

    def stats(batch):
        return dict(
            runs=len(batch),
            complete=sum(len(x) == r["target"] for x, _, r in batch),
            qualified=sum(len(ids) for x, ids, r in batch),
            per_batch=sum(len(x) for x, ids, r in batch),
            classes=len(set().union(*(x for x, ids, r in batch))),
            labelled=len(set().union(*(ids for x, ids, r in batch))),
            all_bounds=sum(
                r["all_bounds_count"]
                for x, ids, r in batch
                if r["method"] == "families"
            ),
        )

    methods = [*plan["methods"], "families"]
    conditions = []
    for n, m in sorted({(n, m) for n, m, method in pool}):
        group = {method: stats(pool[n, m, method]) for method in methods}
        actual = pool[n, m, "families"][0][2]["plan"]
        conditions.append(
            dict(
                n=n,
                m=m,
                methods=group,
                first_level=actual["strata"][0],
                capacity=actual["qualified_families"],
            )
        )
    overall = {
        method: stats(
            [
                entry
                for (n, m, k), group in pool.items()
                if k == method
                for entry in group
            ]
        )
        for method in methods
    }
    for body in [overall] + [r["methods"] for r in conditions]:
        for key in plan["methods"]:
            del body[key]["all_bounds"]
    return dict(layer_classes=sizes, overall=overall, conditions=conditions)
