"""Budget-counted constrained binary NSGA-II baseline for Step55."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import inf
from typing import Final

from ooda_topology.analysis import TopologyObjectiveRecord, topology_dominates
from ooda_topology.core import (
    build_topology_identity,
    generate_allowed_edges,
    is_root_reachable,
)
from ooda_topology.cross_scale.baselines import GeneratedStructure, generate_candidate_batch
from ooda_topology.cross_scale.protocol import GenerationCondition, StrictObjectiveMetrics
from ooda_topology.cross_scale.replay import StrictEvaluatedCandidate


CONSTRAINED_NSGA2_VERSION: Final[str] = "constrained-binary-nsga2-1.0.1"
OFFSPRING_PROPOSAL_FACTOR: Final[int] = 128
OFFSPRING_FALLBACK_ROUNDS: Final[int] = 8
StrictBatchEvaluator = Callable[
    [Sequence[GeneratedStructure]],
    Sequence[StrictEvaluatedCandidate],
]


@dataclass(frozen=True, slots=True)
class EvaluatedIndividual:
    structure: GeneratedStructure
    metrics: StrictObjectiveMetrics
    evaluation_index: int
    generation: int


@dataclass(frozen=True, slots=True)
class ConstrainedNSGA2Result:
    condition: GenerationCondition
    seed: int
    strict_budget: int
    population_size: int
    generated_unique_count: int
    evaluated: tuple[EvaluatedIndividual, ...]
    archive: tuple[EvaluatedIndividual, ...]
    version: str = CONSTRAINED_NSGA2_VERSION

    def __post_init__(self) -> None:
        if len(self.evaluated) != self.strict_budget:
            raise ValueError("NSGA-II must consume exactly its declared strict budget.")
        ids = tuple(item.structure.topology_id for item in self.evaluated)
        if len(ids) != len(set(ids)):
            raise ValueError("NSGA-II strict evaluations must be identity-unique.")
        archive_ids = {item.structure.topology_id for item in self.archive}
        if not archive_ids or not archive_ids.issubset(ids):
            raise ValueError("NSGA-II archive must be a non-empty evaluated subset.")


def _objective_record(individual: EvaluatedIndividual) -> TopologyObjectiveRecord:
    metrics = individual.metrics
    return TopologyObjectiveRecord(
        topology_id=individual.structure.topology_id,
        readable_id=individual.structure.topology_id,
        node_count=2,
        configuration_id="fixed-condition",
        edge_count=metrics.edge_count,
        survival_numerator=metrics.survival_numerator,
        survival_denominator=metrics.survival_denominator,
        settling_time=metrics.settling_time,
        worst_case_error_energy=metrics.worst_case_error_energy,
    )


def nondominated_fronts(
    individuals: Sequence[EvaluatedIndividual],
) -> tuple[tuple[EvaluatedIndividual, ...], ...]:
    """Return deterministic project-tolerance-aware nondominated fronts."""

    items = tuple(individuals)
    if not items:
        raise ValueError("individuals cannot be empty.")
    records = tuple(_objective_record(item) for item in items)
    dominates: list[list[int]] = [[] for _ in items]
    dominated_count = [0] * len(items)
    for left in range(len(items)):
        for right in range(left + 1, len(items)):
            if topology_dominates(records[left], records[right]):
                dominates[left].append(right)
                dominated_count[right] += 1
            elif topology_dominates(records[right], records[left]):
                dominates[right].append(left)
                dominated_count[left] += 1
    current = [index for index, count in enumerate(dominated_count) if count == 0]
    fronts: list[tuple[EvaluatedIndividual, ...]] = []
    while current:
        current.sort(key=lambda index: items[index].structure.topology_id)
        fronts.append(tuple(items[index] for index in current))
        following: list[int] = []
        for index in current:
            for dominated in dominates[index]:
                dominated_count[dominated] -= 1
                if dominated_count[dominated] == 0:
                    following.append(dominated)
        current = following
    if sum(map(len, fronts)) != len(items):
        raise RuntimeError("Nondominated sorting did not cover every individual.")
    return tuple(fronts)


def _crowding(front: Sequence[EvaluatedIndividual]) -> dict[str, float]:
    distances = {item.structure.topology_id: 0.0 for item in front}
    objectives = (
        lambda item: 1.0 - float(item.metrics.r1),
        lambda item: item.metrics.settling_time,
        lambda item: item.metrics.worst_case_error_energy,
    )
    for objective in objectives:
        ordered = sorted(
            front,
            key=lambda item: (objective(item), item.structure.topology_id),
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
    individuals: Sequence[EvaluatedIndividual],
    population_size: int,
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
        remaining = population_size - len(selected)
        selected.extend(ordered[:remaining])
        if len(selected) == population_size:
            break
    return tuple(selected)


def _stable_key(*parts: object) -> bytes:
    return sha256("|".join(map(str, parts)).encode("utf-8")).digest()


def _offspring_structure(
    condition: GenerationCondition,
    first: GeneratedStructure,
    second: GeneratedStructure,
    *,
    seed: int,
    proposal_index: int,
) -> GeneratedStructure | None:
    allowed = generate_allowed_edges(condition.configuration)
    first_set = set(first.canonical_edges)
    second_set = set(second.canonical_edges)
    for repair_index in range(128):
        ordered = sorted(
            enumerate(allowed),
            key=lambda item: (
                item[1] not in first_set.intersection(second_set),
                item[1] not in first_set.union(second_set),
                _stable_key(seed, proposal_index, repair_index, item[0]),
                item[0],
            ),
        )
        edges = tuple(edge for _, edge in ordered[: condition.edge_budget])
        try:
            identity = build_topology_identity(condition.configuration, edges)
        except ValueError:
            continue
        if not is_root_reachable(condition.configuration, identity.canonical_edges):
            continue
        return GeneratedStructure(
            topology_id=identity.topology_id,
            canonical_edges=identity.canonical_edges,
            route="rule_guided",
            seed=seed,
            attempt_index=proposal_index,
            explanation_tags=("nsga2_crossover", "fixed_cardinality_repair"),
        )
    return None


def _evaluate_batch(
    structures: Sequence[GeneratedStructure],
    evaluator: StrictBatchEvaluator,
    *,
    start_index: int,
    generation: int,
) -> tuple[EvaluatedIndividual, ...]:
    strict = tuple(evaluator(structures))
    expected = tuple(item.topology_id for item in structures)
    actual = tuple(item.topology_id for item in strict)
    if actual != expected:
        raise RuntimeError("Strict evaluator changed NSGA-II candidate order or coverage.")
    return tuple(
        EvaluatedIndividual(
            structure=structure,
            metrics=result.metrics,
            evaluation_index=start_index + index,
            generation=generation,
        )
        for index, (structure, result) in enumerate(zip(structures, strict, strict=True))
    )


def _deterministic_unseen_fill(
    condition: GenerationCondition,
    *,
    seen: set[str],
    target: int,
    generation_candidate_budget: int,
    seed: int,
    generation: int,
) -> tuple[GeneratedStructure, ...]:
    """Boundedly fill a stalled offspring batch from legal random proposals."""

    selected: list[GeneratedStructure] = []
    for fallback_round in range(OFFSPRING_FALLBACK_ROUNDS):
        batch = generate_candidate_batch(
            condition,
            route="legal_random",
            count=generation_candidate_budget,
            seed=seed + 1_000_003 * generation + fallback_round,
        )
        for candidate in batch.candidates:
            if candidate.topology_id in seen:
                continue
            seen.add(candidate.topology_id)
            selected.append(candidate)
            if len(selected) == target:
                return tuple(selected)
    raise RuntimeError(
        "NSGA-II could not obtain enough unseen legal candidates after bounded "
        "crossover and deterministic fallback proposals."
    )


def run_constrained_nsga2(
    condition: GenerationCondition,
    *,
    strict_budget: int,
    generation_candidate_budget: int,
    seed: int,
    evaluator: StrictBatchEvaluator,
    population_size: int = 20,
) -> ConstrainedNSGA2Result:
    """Run deterministic NSGA-II while charging every unique strict evaluation."""

    if type(strict_budget) is not int or strict_budget < 2:
        raise ValueError("strict_budget must be an integer of at least two.")
    if generation_candidate_budget < strict_budget:
        raise ValueError("generation_candidate_budget must cover the strict budget.")
    if type(population_size) is not int or population_size < 2:
        raise ValueError("population_size must be an integer of at least two.")
    population_size = min(population_size, strict_budget)
    random_count = population_size // 2
    rule_count = population_size - random_count
    initial = (
        generate_candidate_batch(
            condition,
            route="legal_random",
            count=random_count,
            seed=seed,
        ).candidates
        + generate_candidate_batch(
            condition,
            route="rule_guided",
            count=rule_count,
            seed=seed,
        ).candidates
    )
    unique_initial = {item.topology_id: item for item in initial}
    if len(unique_initial) < population_size:
        fill = generate_candidate_batch(
            condition,
            route="legal_random",
            count=population_size,
            seed=seed + 1,
        ).candidates
        unique_initial.update((item.topology_id, item) for item in fill)
    structures = tuple(unique_initial.values())[:population_size]
    evaluated = list(
        _evaluate_batch(structures, evaluator, start_index=0, generation=0)
    )
    population = _environmental_selection(evaluated, population_size)
    seen = {item.structure.topology_id for item in evaluated}
    proposal_index = 0
    generation = 1
    generated_unique_count = len(seen)
    while len(evaluated) < strict_budget:
        target = min(population_size, strict_budget - len(evaluated))
        offspring: list[GeneratedStructure] = []
        proposal_count = 0
        proposal_limit = max(256, OFFSPRING_PROPOSAL_FACTOR * target)
        while (
            len(offspring) < target
            and generated_unique_count < generation_candidate_budget
            and proposal_count < proposal_limit
        ):
            first = population[proposal_index % len(population)].structure
            second = population[
                int.from_bytes(_stable_key(seed, generation, proposal_index)[:8], "big")
                % len(population)
            ].structure
            child = _offspring_structure(
                condition,
                first,
                second,
                seed=seed,
                proposal_index=proposal_index,
            )
            proposal_index += 1
            proposal_count += 1
            if child is None or child.topology_id in seen:
                continue
            seen.add(child.topology_id)
            generated_unique_count += 1
            offspring.append(child)
        if len(offspring) < target:
            missing = target - len(offspring)
            remaining_budget = generation_candidate_budget - generated_unique_count
            if missing > remaining_budget:
                raise RuntimeError(
                    "NSGA-II exhausted its generation budget before strict budget."
                )
            fallback = _deterministic_unseen_fill(
                condition,
                seen=seen,
                target=missing,
                generation_candidate_budget=generation_candidate_budget,
                seed=seed,
                generation=generation,
            )
            offspring.extend(fallback)
            generated_unique_count += len(fallback)
        if len(offspring) != target:
            raise RuntimeError("NSGA-II exhausted its generation budget before strict budget.")
        new_evaluated = _evaluate_batch(
            offspring,
            evaluator,
            start_index=len(evaluated),
            generation=generation,
        )
        evaluated.extend(new_evaluated)
        population = _environmental_selection(population + new_evaluated, population_size)
        generation += 1
    archive = nondominated_fronts(evaluated)[0]
    return ConstrainedNSGA2Result(
        condition=condition,
        seed=seed,
        strict_budget=strict_budget,
        population_size=population_size,
        generated_unique_count=generated_unique_count,
        evaluated=tuple(evaluated),
        archive=archive,
    )


__all__ = [
    "CONSTRAINED_NSGA2_VERSION",
    "ConstrainedNSGA2Result",
    "EvaluatedIndividual",
    "StrictBatchEvaluator",
    "nondominated_fronts",
    "run_constrained_nsga2",
]
