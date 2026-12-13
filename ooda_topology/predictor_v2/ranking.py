"""Multi-objective rankings without a permanent weighted quality score."""

from __future__ import annotations

from hashlib import sha256
from typing import Sequence

import numpy as np


def nondominated_fronts(costs: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """Return deterministic Pareto fronts for a modest candidate cohort."""

    values = np.asarray(costs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) == 0:
        raise ValueError("costs must have shape (candidate_count, 3).")
    if not bool(np.isfinite(values).all()):
        raise ValueError("Pareto costs must be finite.")
    remaining = np.ones(len(values), dtype=bool)
    fronts: list[tuple[int, ...]] = []
    while bool(remaining.any()):
        indices = np.flatnonzero(remaining)
        current: list[int] = []
        for index in indices:
            other = values[indices]
            dominated = np.any(
                np.all(other <= values[index], axis=1)
                & np.any(other < values[index], axis=1)
            )
            if not bool(dominated):
                current.append(int(index))
        if not current:
            raise RuntimeError("Pareto sorting failed to remove a front.")
        fronts.append(tuple(current))
        remaining[current] = False
    return tuple(fronts)


def _crowding(costs: np.ndarray, front: Sequence[int]) -> dict[int, float]:
    distance = {int(index): 0.0 for index in front}
    if len(front) <= 2:
        return {int(index): float("inf") for index in front}
    for objective in range(3):
        ordered = sorted(front, key=lambda index: (costs[index, objective], index))
        distance[int(ordered[0])] = float("inf")
        distance[int(ordered[-1])] = float("inf")
        low = float(costs[ordered[0], objective])
        high = float(costs[ordered[-1], objective])
        if high <= low:
            continue
        for position in range(1, len(ordered) - 1):
            index = int(ordered[position])
            distance[index] += float(
                (
                    costs[ordered[position + 1], objective]
                    - costs[ordered[position - 1], objective]
                )
                / (high - low)
            )
    return distance


def pareto_crowding_rank(
    topology_ids: Sequence[str], costs: np.ndarray
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Rank by predicted front then crowding, retaining the front label."""

    ids = tuple(topology_ids)
    if not ids or len(ids) != len(set(ids)) or len(ids) != len(costs):
        raise ValueError("Identities must be unique and aligned with costs.")
    ranked: list[str] = []
    layers: dict[str, int] = {}
    for layer, front in enumerate(nondominated_fronts(costs)):
        crowding = _crowding(costs, front)
        ordered = sorted(front, key=lambda index: (-crowding[index], ids[index]))
        for index in ordered:
            ranked.append(ids[index])
            layers[ids[index]] = layer
    return tuple(ranked), layers


def objective_round_robin_rank(
    topology_ids: Sequence[str], costs: np.ndarray
) -> tuple[str, ...]:
    """Fast large-table screening by three objective-specific queues."""

    ids = tuple(topology_ids)
    values = np.asarray(costs, dtype=np.float64)
    if values.shape != (len(ids), 3) or not ids or len(set(ids)) != len(ids):
        raise ValueError("Objective queues require aligned unique candidates.")
    queues = [
        sorted(range(len(ids)), key=lambda index: (values[index, objective], ids[index]))
        for objective in range(3)
    ]
    positions = [0, 0, 0]
    seen: set[str] = set()
    ranked: list[str] = []
    while len(ranked) < len(ids):
        for objective, queue in enumerate(queues):
            while positions[objective] < len(queue):
                topology_id = ids[queue[positions[objective]]]
                positions[objective] += 1
                if topology_id not in seen:
                    seen.add(topology_id)
                    ranked.append(topology_id)
                    break
    return tuple(ranked)


def interleave_unique(*rankings: Sequence[str]) -> tuple[str, ...]:
    """Quota-free deterministic fusion preserving each route's order."""

    if not rankings or any(not ranking for ranking in rankings):
        raise ValueError("Fusion rankings must be non-empty.")
    expected = set(rankings[0])
    if any(set(ranking) != expected or len(ranking) != len(expected) for ranking in rankings):
        raise ValueError("Fusion rankings must cover the same unique identities.")
    result: list[str] = []
    seen: set[str] = set()
    for position in range(len(expected)):
        for ranking in rankings:
            topology_id = ranking[position]
            if topology_id not in seen:
                seen.add(topology_id)
                result.append(topology_id)
    return tuple(result)


def deterministic_identity_rank(topology_ids: Sequence[str], *, seed: int) -> tuple[str, ...]:
    ids = tuple(topology_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Random baseline identities must be unique.")
    return tuple(
        sorted(
            ids,
            key=lambda value: (
                sha256(f"{seed}|{value}".encode("ascii")).digest(),
                value,
            ),
        )
    )


__all__ = [
    "deterministic_identity_rank",
    "interleave_unique",
    "nondominated_fronts",
    "objective_round_robin_rank",
    "pareto_crowding_rank",
]
