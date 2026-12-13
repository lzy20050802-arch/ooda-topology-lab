"""Target-free local generation and ranking for Step61 fault reconfiguration.

The module is an adapter over the sealed Step56 protocol.  It never evaluates
strict dynamics: its only responsibilities are to generate structurally valid
local alternatives, standardize an active-root graph for the frozen Step58.1
predictor, and build deterministic multi-objective evaluation queues.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import random
from typing import Final, Iterable, Sequence

import numpy as np

from ooda_topology.core import Edge
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.protocol import (
    GenerationCondition,
    PredictedObjectiveMetrics,
)
from ooda_topology.predictor_v2.hybrid import PerObjectivePredictor
from ooda_topology.predictor_v2.pipeline import _feature_values
from ooda_topology.property_discovery.graph_features import (
    compute_scalar_topology_features,
)
from ooda_topology.reconfiguration.library_first import (
    _configuration_from_survivors,
    _standard_to_actual_mapping,
)
from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    ReconfigurationCandidate,
    build_candidate,
)


STEP61_CLOSED_LOOP_VERSION: Final[str] = "step61-closed-loop-1.0.0"
STEP61_POOL_SCHEMA_VERSION: Final[str] = "step61-local-pool-schema-1.0.0"
STEP61_RANKING_SCHEMA_VERSION: Final[str] = "step61-ranking-schema-1.0.0"

ROUTE_RULE: Final[str] = "local_rule"
ROUTE_ML: Final[str] = "step58_1_fault_ml"
ROUTE_FUSION: Final[str] = "step61_fault_fusion"
RANKING_ROUTES: Final[tuple[str, ...]] = (ROUTE_RULE, ROUTE_ML, ROUTE_FUSION)


def _digest(*parts: object) -> bytes:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return sha256(payload).digest()


def _reachable(
    nodes: Sequence[str], root_node: str, edges: Iterable[Edge]
) -> set[str]:
    outgoing = {node: [] for node in nodes}
    for source, target in edges:
        outgoing[source].append(target)
    visited = {root_node}
    queue = [root_node]
    for source in queue:
        for target in outgoing[source]:
            if target not in visited:
                visited.add(target)
                queue.append(target)
    return visited


def _repair_reachability(
    scenario: FaultScenario,
    root_node: str,
    edges: Iterable[Edge],
    *,
    seed: int,
    variant_index: int,
) -> tuple[Edge, ...] | None:
    """Add a deterministic minimum number of legal bridging edges."""

    selected = set(edges).intersection(scenario.available_edges)
    required = set(scenario.surviving_nodes)
    while True:
        reached = _reachable(scenario.surviving_nodes, root_node, selected)
        if reached == required:
            return tuple(sorted(selected))
        bridges = [
            edge
            for edge in scenario.available_edges
            if edge not in selected
            and edge[0] in reached
            and edge[1] not in reached
        ]
        if not bridges:
            return None
        bridge = min(
            bridges,
            key=lambda edge: (
                _digest(
                    scenario.scenario_id,
                    root_node,
                    seed,
                    variant_index,
                    "bridge",
                    edge,
                ),
                edge,
            ),
        )
        selected.add(bridge)


def _safe_candidate(
    scenario: FaultScenario,
    root_node: str,
    edges: Iterable[Edge],
    *,
    seed: int,
    variant_index: int,
) -> ReconfigurationCandidate | None:
    repaired = _repair_reachability(
        scenario,
        root_node,
        edges,
        seed=seed,
        variant_index=variant_index,
    )
    if repaired is None:
        return None
    try:
        return build_candidate(scenario, root_node, repaired)
    except ValueError:
        return None


def _root_candidates(
    scenario: FaultScenario,
    root_node: str,
    *,
    seed: int,
    requested_count: int,
    maximum_attempt_factor: int,
) -> tuple[tuple[ReconfigurationCandidate, ...], int]:
    available = tuple(scenario.available_edges)
    working = tuple(scenario.working_edges)
    ordered_available = tuple(
        sorted(
            available,
            key=lambda edge: (
                _digest(scenario.scenario_id, root_node, seed, "available", edge),
                edge,
            ),
        )
    )
    ordered_working = tuple(
        sorted(
            working,
            key=lambda edge: (
                _digest(scenario.scenario_id, root_node, seed, "working", edge),
                edge,
            ),
        )
    )
    selected: dict[str, ReconfigurationCandidate] = {}
    attempts = 0
    maximum_attempts = requested_count * maximum_attempt_factor

    def add(edges: Iterable[Edge]) -> None:
        nonlocal attempts
        if attempts >= maximum_attempts or len(selected) >= requested_count:
            return
        candidate = _safe_candidate(
            scenario,
            root_node,
            edges,
            seed=seed,
            variant_index=attempts,
        )
        attempts += 1
        if candidate is not None:
            selected.setdefault(candidate.topology_id, candidate)

    add(working)
    base = _repair_reachability(
        scenario,
        root_node,
        working,
        seed=seed,
        variant_index=-1,
    )
    if base is None:
        return (), attempts
    base_set = set(base)
    for edge in ordered_available:
        if len(selected) >= requested_count:
            break
        if edge not in base_set:
            add((*base, edge))
    for edge in ordered_working:
        if len(selected) >= requested_count:
            break
        add(item for item in base if item != edge)

    exchange_pairs = [
        (removed, added)
        for removed in ordered_working
        for added in ordered_available
        if added not in base_set and added != removed
    ]
    exchange_pairs.sort(
        key=lambda pair: (
            _digest(scenario.scenario_id, root_node, seed, "exchange", pair),
            pair,
        )
    )
    for removed, added in exchange_pairs:
        if len(selected) >= requested_count or attempts >= maximum_attempts:
            break
        add((*tuple(edge for edge in base if edge != removed), added))

    rng = random.Random(
        int.from_bytes(_digest(scenario.scenario_id, root_node, seed), "big")
    )
    while len(selected) < requested_count and attempts < maximum_attempts:
        proposal = set(base)
        delete_count = min(len(proposal), 1 + attempts % 2)
        add_count = 1 + (attempts // 2) % 3
        if proposal and delete_count:
            for edge in rng.sample(sorted(proposal), delete_count):
                proposal.remove(edge)
        remaining = [edge for edge in available if edge not in proposal]
        if remaining:
            proposal.update(rng.sample(remaining, min(add_count, len(remaining))))
        add(proposal)
    return tuple(selected.values()), attempts


@dataclass(frozen=True, slots=True)
class LocalCandidatePool:
    """One deterministic target-free local pool for a frozen fault scenario."""

    scenario: FaultScenario
    seed: int
    requested_count: int
    attempted_count: int
    candidates: tuple[ReconfigurationCandidate, ...]
    version: str = STEP61_CLOSED_LOOP_VERSION
    schema_version: str = STEP61_POOL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.scenario.is_reconfiguration_feasible:
            raise ValueError("A local pool requires a feasible fault scenario.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if type(self.requested_count) is not int or self.requested_count <= 0:
            raise ValueError("requested_count must be a positive integer.")
        if not self.candidates or len(self.candidates) > self.requested_count:
            raise ValueError("Local pool size is outside its declared budget.")
        identities = tuple(item.topology_id for item in self.candidates)
        if len(identities) != len(set(identities)):
            raise ValueError("Local pool identities must be unique.")
        represented = {item.root_node for item in self.candidates}
        if represented != set(self.scenario.viable_root_candidates):
            raise ValueError("Every viable Observe root must be represented.")

    @property
    def budget_complete(self) -> bool:
        return len(self.candidates) == self.requested_count

    def to_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "schema_version": self.schema_version,
            "scenario_id": self.scenario.scenario_id,
            "seed": self.seed,
            "requested_count": self.requested_count,
            "attempted_count": self.attempted_count,
            "candidate_count": len(self.candidates),
            "budget_complete": self.budget_complete,
            "viable_roots": list(self.scenario.viable_root_candidates),
            "represented_roots": sorted({item.root_node for item in self.candidates}),
            "strict_metrics_accessed": False,
            "topology_ids": [item.topology_id for item in self.candidates],
        }


def generate_local_candidate_pool(
    scenario: FaultScenario,
    *,
    candidate_budget: int,
    seed: int,
    maximum_attempt_factor: int = 100,
) -> LocalCandidatePool:
    """Generate local add/delete/exchange candidates without strict labels."""

    if not scenario.is_reconfiguration_feasible:
        raise ValueError("Cannot generate candidates for an infeasible scenario.")
    if type(candidate_budget) is not int or candidate_budget <= 0:
        raise ValueError("candidate_budget must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if type(maximum_attempt_factor) is not int or maximum_attempt_factor <= 0:
        raise ValueError("maximum_attempt_factor must be a positive integer.")
    roots = scenario.viable_root_candidates
    if candidate_budget < len(roots):
        raise ValueError("candidate_budget must cover every viable root.")
    per_root = (candidate_budget + len(roots) - 1) // len(roots)
    root_pools: list[tuple[ReconfigurationCandidate, ...]] = []
    attempts = 0
    for root_index, root_node in enumerate(roots):
        candidates, root_attempts = _root_candidates(
            scenario,
            root_node,
            seed=seed + root_index,
            requested_count=per_root,
            maximum_attempt_factor=maximum_attempt_factor,
        )
        if not candidates:
            raise RuntimeError(f"No valid local candidate was generated for {root_node}.")
        root_pools.append(candidates)
        attempts += root_attempts
    selected: dict[str, ReconfigurationCandidate] = {}
    for position in range(per_root):
        for candidates in root_pools:
            if position < len(candidates):
                candidate = candidates[position]
                selected.setdefault(candidate.topology_id, candidate)
                if len(selected) == candidate_budget:
                    break
        if len(selected) == candidate_budget:
            break
    return LocalCandidatePool(
        scenario=scenario,
        seed=seed,
        requested_count=candidate_budget,
        attempted_count=attempts,
        candidates=tuple(selected.values()),
    )


def standardize_candidate(
    candidate: ReconfigurationCandidate,
) -> tuple[GenerationCondition, GeneratedStructure]:
    """Map fixed-role survivor names and active root to the predictor convention."""

    scenario = candidate.scenario
    mapping = _standard_to_actual_mapping(scenario, candidate.root_node)
    actual_to_standard = {actual: standard for standard, actual in mapping.items()}
    standard_edges = tuple(
        sorted(
            (actual_to_standard[source], actual_to_standard[target])
            for source, target in candidate.reconstructed_edges
        )
    )
    configuration = _configuration_from_survivors(scenario)
    condition = GenerationCondition(
        node_count=len(scenario.surviving_nodes),
        configuration=configuration,
        edge_budget=len(standard_edges),
    )
    structure = GeneratedStructure(
        topology_id=candidate.topology_id,
        canonical_edges=standard_edges,
        route="rule_guided",
        seed=0,
        attempt_index=0,
        explanation_tags=("fault_role_preserving_standardization",),
    )
    return condition, structure


def _pareto_crowding_rank(
    topology_ids: Sequence[str], costs: np.ndarray
) -> tuple[tuple[str, ...], dict[str, int]]:
    ids = tuple(topology_ids)
    values = np.asarray(costs, dtype=np.float64)
    if (
        not ids
        or len(ids) != len(set(ids))
        or values.ndim != 2
        or values.shape[0] != len(ids)
        or values.shape[1] < 2
        or not bool(np.isfinite(values).all())
    ):
        raise ValueError("Fault ranking costs must be finite and identity-aligned.")
    remaining = set(range(len(ids)))
    ranked: list[str] = []
    layers: dict[str, int] = {}
    layer = 0
    while remaining:
        front = []
        for index in sorted(remaining):
            target = values[index]
            dominated = any(
                bool(np.all(values[other] <= target))
                and bool(np.any(values[other] < target))
                for other in remaining
                if other != index
            )
            if not dominated:
                front.append(index)
        if not front:
            raise RuntimeError("Fault Pareto ranking failed to remove a front.")
        crowding = {index: 0.0 for index in front}
        if len(front) <= 2:
            crowding = {index: float("inf") for index in front}
        else:
            for objective in range(values.shape[1]):
                ordered = sorted(
                    front, key=lambda index: (values[index, objective], ids[index])
                )
                crowding[ordered[0]] = float("inf")
                crowding[ordered[-1]] = float("inf")
                low = float(values[ordered[0], objective])
                high = float(values[ordered[-1], objective])
                if high > low:
                    for position in range(1, len(ordered) - 1):
                        index = ordered[position]
                        crowding[index] += float(
                            (
                                values[ordered[position + 1], objective]
                                - values[ordered[position - 1], objective]
                            )
                            / (high - low)
                        )
        for index in sorted(front, key=lambda item: (-crowding[item], ids[item])):
            ranked.append(ids[index])
            layers[ids[index]] = layer
        remaining.difference_update(front)
        layer += 1
    return tuple(ranked), layers


def _interleave(first: Sequence[str], second: Sequence[str]) -> tuple[str, ...]:
    if set(first) != set(second) or len(first) != len(set(first)):
        raise ValueError("Fusion rankings must cover identical unique identities.")
    result: list[str] = []
    seen: set[str] = set()
    for position in range(len(first)):
        for ranking in (first, second):
            topology_id = ranking[position]
            if topology_id not in seen:
                seen.add(topology_id)
                result.append(topology_id)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class RankedLocalCandidate:
    candidate: ReconfigurationCandidate
    predicted_metrics: PredictedObjectiveMetrics
    rule_rank: int
    ml_rank: int
    fusion_rank: int
    rule_pareto_layer: int
    ml_pareto_layer: int

    def to_row(self) -> dict[str, object]:
        return {
            **self.candidate.to_payload(),
            "predicted_r1": self.predicted_metrics.r1,
            "predicted_settling_time": self.predicted_metrics.settling_time,
            "predicted_worst_case_error_energy": (
                self.predicted_metrics.worst_case_error_energy
            ),
            "model_id": self.predicted_metrics.model_id,
            "rule_rank": self.rule_rank,
            "ml_rank": self.ml_rank,
            "fusion_rank": self.fusion_rank,
            "rule_pareto_layer": self.rule_pareto_layer,
            "ml_pareto_layer": self.ml_pareto_layer,
            "strict_metrics_computed": False,
            "schema_version": STEP61_RANKING_SCHEMA_VERSION,
        }


@dataclass(frozen=True, slots=True)
class LocalRankingResult:
    pool: LocalCandidatePool
    model_id: str
    candidates: tuple[RankedLocalCandidate, ...]
    route_rankings: tuple[tuple[str, tuple[str, ...]], ...]
    version: str = STEP61_CLOSED_LOOP_VERSION

    def ranking(self, route: str) -> tuple[str, ...]:
        try:
            return dict(self.route_rankings)[route]
        except KeyError as error:
            raise ValueError(f"Unknown Step61 ranking route: {route}") from error

    def strict_prefix(self, route: str, budget: int) -> tuple[str, ...]:
        if type(budget) is not int or budget <= 0:
            raise ValueError("strict budget must be a positive integer.")
        return self.ranking(route)[:budget]

    def to_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "schema_version": STEP61_RANKING_SCHEMA_VERSION,
            "scenario_id": self.pool.scenario.scenario_id,
            "model_id": self.model_id,
            "candidate_count": len(self.candidates),
            "routes": [route for route, _ in self.route_rankings],
            "strict_metrics_accessed": False,
            "weighted_composite_score_used": False,
        }


def rank_local_candidates(
    pool: LocalCandidatePool,
    *,
    model: PerObjectivePredictor,
) -> LocalRankingResult:
    """Rank a local pool with rule, ML, and fusion routes without strict labels."""

    features: list[np.ndarray] = []
    rule_costs: list[tuple[float, ...]] = []
    for candidate in pool.candidates:
        condition, structure = standardize_candidate(candidate)
        features.append(_feature_values(condition, structure, model.feature_names))
        scalar = compute_scalar_topology_features(
            condition.configuration, structure.canonical_edges
        )
        rule_costs.append(
            (
                float(candidate.reconstruction_cost),
                float(len(candidate.reconstructed_edges)),
                float(scalar["root_distance_max"]),
                float(scalar["grounded_inverse_frobenius_per_sqrt_follower"]),
                float(scalar["grounded_condition_number_2"]),
            )
        )
    predictions = model.predict(np.vstack(features))
    ids = tuple(item.topology_id for item in pool.candidates)
    rule_rank, rule_layers = _pareto_crowding_rank(ids, np.asarray(rule_costs))
    ml_costs = np.asarray(
        [
            (
                float(candidate.reconstruction_cost),
                float(len(candidate.reconstructed_edges)),
                1.0 - float(prediction.r1),
                float(prediction.settling_time),
                float(prediction.worst_case_error_energy),
            )
            for candidate, prediction in zip(
                pool.candidates, predictions, strict=True
            )
        ]
    )
    ml_rank, ml_layers = _pareto_crowding_rank(ids, ml_costs)
    fusion_rank = _interleave(rule_rank, ml_rank)
    rule_position = {value: index + 1 for index, value in enumerate(rule_rank)}
    ml_position = {value: index + 1 for index, value in enumerate(ml_rank)}
    fusion_position = {value: index + 1 for index, value in enumerate(fusion_rank)}
    ranked = tuple(
        RankedLocalCandidate(
            candidate=candidate,
            predicted_metrics=prediction,
            rule_rank=rule_position[candidate.topology_id],
            ml_rank=ml_position[candidate.topology_id],
            fusion_rank=fusion_position[candidate.topology_id],
            rule_pareto_layer=rule_layers[candidate.topology_id],
            ml_pareto_layer=ml_layers[candidate.topology_id],
        )
        for candidate, prediction in zip(pool.candidates, predictions, strict=True)
    )
    return LocalRankingResult(
        pool=pool,
        model_id=model.model_id,
        candidates=ranked,
        route_rankings=(
            (ROUTE_RULE, rule_rank),
            (ROUTE_ML, ml_rank),
            (ROUTE_FUSION, fusion_rank),
        ),
    )


def pool_contract_sha256(
    pool: LocalCandidatePool,
    *,
    model_id: str,
    protocol_sha256: str,
) -> str:
    """Return the checkpoint contract identity without strict outputs."""

    payload = {
        "version": STEP61_CLOSED_LOOP_VERSION,
        "pool": pool.to_payload(),
        "model_id": model_id,
        "protocol_sha256": protocol_sha256,
        "strict_evaluator_is_final_authority": True,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


__all__ = [
    "RANKING_ROUTES",
    "ROUTE_FUSION",
    "ROUTE_ML",
    "ROUTE_RULE",
    "STEP61_CLOSED_LOOP_VERSION",
    "STEP61_POOL_SCHEMA_VERSION",
    "STEP61_RANKING_SCHEMA_VERSION",
    "LocalCandidatePool",
    "LocalRankingResult",
    "RankedLocalCandidate",
    "generate_local_candidate_pool",
    "pool_contract_sha256",
    "rank_local_candidates",
    "standardize_candidate",
]
