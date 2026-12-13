"""Root-incoming-free constrained NSGA-II for large-scale validation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import inf
from typing import Final

from ooda_topology.core import (
    build_topology_identity,
    generate_allowed_edges,
    is_root_reachable,
)
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.evolution import EvaluatedIndividual, nondominated_fronts
from ooda_topology.cross_scale.protocol import GenerationCondition, StrictObjectiveMetrics


ROOT_FREE_NSGA2_VERSION: Final[str] = "root-free-constrained-nsga2-1.0.0"
StrictStructureEvaluator = Callable[[GeneratedStructure], StrictObjectiveMetrics]
InitialPoolFactory = Callable[[str, int, int], tuple[GeneratedStructure, ...]]


@dataclass(frozen=True, slots=True)
class RootFreeNSGA2Result:
    condition: GenerationCondition
    seed: int
    strict_budget: int
    generated_candidate_count: int
    evaluated: tuple[EvaluatedIndividual, ...]
    archive: tuple[EvaluatedIndividual, ...]
    version: str = ROOT_FREE_NSGA2_VERSION


def _digest(*parts: object) -> bytes:
    return sha256("|".join(map(str, parts)).encode("utf-8")).digest()


def _crowding(front: Sequence[EvaluatedIndividual]) -> dict[str, float]:
    distances = {item.structure.topology_id: 0.0 for item in front}
    objectives = (
        lambda item: 1.0 - float(item.metrics.r1),
        lambda item: item.metrics.settling_time,
        lambda item: item.metrics.worst_case_error_energy,
    )
    for objective in objectives:
        ordered = sorted(
            front, key=lambda item: (objective(item), item.structure.topology_id)
        )
        distances[ordered[0].structure.topology_id] = inf
        distances[ordered[-1].structure.topology_id] = inf
        low = objective(ordered[0])
        high = objective(ordered[-1])
        if high <= low or len(ordered) <= 2:
            continue
        for index in range(1, len(ordered) - 1):
            topology_id = ordered[index].structure.topology_id
            distances[topology_id] += (
                objective(ordered[index + 1]) - objective(ordered[index - 1])
            ) / (high - low)
    return distances


def _environmental_selection(
    individuals: Sequence[EvaluatedIndividual], population_size: int
) -> tuple[EvaluatedIndividual, ...]:
    selected: list[EvaluatedIndividual] = []
    for front in nondominated_fronts(individuals):
        crowding = _crowding(front)
        ordered = sorted(
            front,
            key=lambda item: (
                -crowding[item.structure.topology_id],
                item.structure.topology_id,
            ),
        )
        selected.extend(ordered[: population_size - len(selected)])
        if len(selected) == population_size:
            break
    return tuple(selected)


def _mutate_one_edge(
    condition: GenerationCondition,
    parent: GeneratedStructure,
    *,
    seed: int,
    proposal_index: int,
) -> GeneratedStructure | None:
    root = condition.configuration.root_node
    parent_edges = set(parent.canonical_edges)
    removable = sorted(
        parent_edges,
        key=lambda edge: (_digest(seed, proposal_index, "remove", edge), edge),
    )
    addable = sorted(
        (
            edge
            for edge in generate_allowed_edges(condition.configuration)
            if edge[1] != root and edge not in parent_edges
        ),
        key=lambda edge: (_digest(seed, proposal_index, "add", edge), edge),
    )
    for removed in removable:
        for added in addable:
            edges = tuple((parent_edges - {removed}) | {added})
            if not is_root_reachable(condition.configuration, edges):
                continue
            identity = build_topology_identity(condition.configuration, edges)
            if any(target == root for _, target in identity.canonical_edges):
                raise RuntimeError("Root-free mutation introduced a root incoming edge.")
            return GeneratedStructure(
                topology_id=identity.topology_id,
                canonical_edges=identity.canonical_edges,
                route="rule_guided",
                seed=seed,
                attempt_index=proposal_index,
                explanation_tags=(
                    "nsga2_one_edge_exchange",
                    "root_incoming_excluded",
                ),
            )
    return None


def run_root_free_nsga2(
    condition: GenerationCondition,
    *,
    strict_budget: int,
    population_size: int,
    generation_candidate_budget: int,
    seed: int,
    evaluator: StrictStructureEvaluator,
    initial_pool_factory: InitialPoolFactory,
) -> RootFreeNSGA2Result:
    """Run deterministic elitist nondominated search under an exact strict budget."""

    if strict_budget < 2 or population_size < 2:
        raise ValueError("Strict budget and population size must be at least two.")
    population_size = min(population_size, strict_budget)
    if generation_candidate_budget < strict_budget:
        raise ValueError("Generation budget must cover every strict evaluation.")
    random_count = population_size // 2
    rule_count = population_size - random_count
    initial = (
        initial_pool_factory("legal_random", random_count, seed)
        + initial_pool_factory("rule_guided", rule_count, seed)
    )
    by_id = {item.topology_id: item for item in initial}
    if len(by_id) != population_size:
        raise RuntimeError("NSGA-II initialization did not produce unique identities.")
    evaluated: list[EvaluatedIndividual] = []
    for index, structure in enumerate(by_id.values()):
        evaluated.append(
            EvaluatedIndividual(
                structure=structure,
                metrics=evaluator(structure),
                evaluation_index=index,
                generation=0,
            )
        )
    seen = set(by_id)
    population = _environmental_selection(evaluated, population_size)
    proposal_index = 0
    generation = 1
    generated = len(seen)
    while len(evaluated) < strict_budget:
        target = min(population_size, strict_budget - len(evaluated))
        offspring: list[GeneratedStructure] = []
        while len(offspring) < target and generated < generation_candidate_budget:
            parent_index = int.from_bytes(
                _digest(seed, generation, proposal_index, "parent")[:8], "big"
            ) % len(population)
            child = _mutate_one_edge(
                condition,
                population[parent_index].structure,
                seed=seed,
                proposal_index=proposal_index,
            )
            proposal_index += 1
            generated += 1
            if child is None or child.topology_id in seen:
                continue
            seen.add(child.topology_id)
            offspring.append(child)
        if len(offspring) < target:
            for fallback_round in range(16):
                fill = initial_pool_factory(
                    "legal_random",
                    target,
                    seed + 10_003 * generation + fallback_round,
                )
                for child in fill:
                    generated += 1
                    if child.topology_id in seen:
                        continue
                    seen.add(child.topology_id)
                    offspring.append(child)
                    if len(offspring) == target:
                        break
                if len(offspring) == target:
                    break
        if len(offspring) != target:
            raise RuntimeError("Root-free NSGA-II exhausted its candidate budget.")
        new_items: list[EvaluatedIndividual] = []
        for child in offspring:
            item = EvaluatedIndividual(
                structure=child,
                metrics=evaluator(child),
                evaluation_index=len(evaluated) + len(new_items),
                generation=generation,
            )
            new_items.append(item)
        evaluated.extend(new_items)
        population = _environmental_selection(population + tuple(new_items), population_size)
        generation += 1
    archive = nondominated_fronts(evaluated)[0]
    return RootFreeNSGA2Result(
        condition=condition,
        seed=seed,
        strict_budget=strict_budget,
        generated_candidate_count=generated,
        evaluated=tuple(evaluated),
        archive=archive,
    )


__all__ = [
    "ROOT_FREE_NSGA2_VERSION",
    "RootFreeNSGA2Result",
    "run_root_free_nsga2",
]
