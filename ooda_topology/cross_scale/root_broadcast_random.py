"""Training-free random extra-edge baseline with guaranteed root reachability."""
from __future__ import annotations

from dataclasses import dataclass
import random

from ooda_topology.core import generate_allowed_edges
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.simple_constructive import _structure


@dataclass(frozen=True, slots=True)
class RootBroadcastRandomPool:
    candidates: tuple[GeneratedStructure, ...]
    attempted_proposals: int
    status: str


def build_root_broadcast_random_pool(
    condition: GenerationCondition,
    *,
    count: int,
    seed: int,
    attempt_limit: int | None = None,
) -> RootBroadcastRandomPool:
    """Sample follower extra-edge subsets; not uniform over all legal graphs.

    Every graph includes OBS1 -> all followers, has exactly ``m`` edges,
    and is OODA-legal and root-reachable. This is an explicit random
    constructive baseline, not historical-library knowledge.
    """
    if (type(count) is not int or not 1 <= count <= 256
            or type(seed) is not int or seed < 0
            or (attempt_limit is not None
                and (type(attempt_limit) is not int or attempt_limit < count))):
        raise ValueError("Invalid random baseline count, seed, or attempt limit")
    root = condition.configuration.root_node
    followers = tuple(node for node in condition.configuration.canonical_nodes if node != root)
    broadcast = tuple((root, node) for node in followers)
    extra = condition.edge_budget - len(broadcast)
    eligible = tuple(edge for edge in generate_allowed_edges(condition.configuration)
                     if edge[0] != root and edge[1] != root)
    if extra < 0 or extra > len(eligible):
        return RootBroadcastRandomPool((), 0, "infeasible_exact_edge_budget")
    rng = random.Random(seed)
    candidates: dict[str, GeneratedStructure] = {}
    limit = attempt_limit if attempt_limit is not None else max(1000, count * 200)
    attempts = 0
    while len(candidates) < count and attempts < limit:
        attempts += 1
        edges = (*broadcast, *rng.sample(eligible, extra))
        item = _structure(condition, edges, method="root_broadcast_random",
                          seed=seed, attempt=attempts)
        candidates.setdefault(item.topology_id, item)
    return RootBroadcastRandomPool(
        tuple(candidates.values()), attempts,
        "complete" if len(candidates) == count else "attempt_limit_reached",
    )


__all__ = ["RootBroadcastRandomPool", "build_root_broadcast_random_pool"]
