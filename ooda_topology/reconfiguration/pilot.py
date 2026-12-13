"""Fair target-free pool materialization for the Step61 M61.2 pilot."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from typing import Final, Iterable, Mapping, Sequence

import numpy as np

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.protocol import EvaluationBudget, TaskProfile
from ooda_topology.predictor_v2.hybrid import PerObjectivePredictor
from ooda_topology.property_discovery.graph_features import (
    compute_scalar_topology_features,
)
from ooda_topology.reconfiguration.closed_loop import (
    ROUTE_FUSION,
    ROUTE_ML,
    ROUTE_RULE,
    _pareto_crowding_rank,
    _repair_reachability,
    generate_local_candidate_pool,
    rank_local_candidates,
    standardize_candidate,
)
from ooda_topology.reconfiguration.library_first import (
    METHOD_ADD_ONLY,
    METHOD_FROM_SCRATCH,
    METHOD_LIBRARY_FIRST,
    METHOD_NEAREST_LIBRARY,
    METHOD_RANDOM,
    _available_edges_for_root,
    _random_candidates,
    _structural_library_pool,
)
from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    ReconfigurationCandidate,
    ReconfigurationRequest,
    build_candidate,
)


STEP61_PILOT_POOL_VERSION: Final[str] = "step61-m61.2-pool-1.0.0"
PILOT_METHODS: Final[tuple[str, ...]] = (
    METHOD_LIBRARY_FIRST,
    METHOD_NEAREST_LIBRARY,
    METHOD_ADD_ONLY,
    METHOD_FROM_SCRATCH,
    METHOD_RANDOM,
    ROUTE_RULE,
    ROUTE_ML,
    ROUTE_FUSION,
)


def frozen_pilot_scenarios() -> tuple[FaultScenario, ...]:
    """Return the three M56.1 examples without accessing strict metrics."""

    configuration = OODAConfiguration(2, 2, 1, 1)
    edges = (
        ("OBS1", "OBS2"),
        ("OBS1", "ORI1"),
        ("OBS2", "ORI2"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )
    return (
        FaultScenario(
            "M56_2_INTEGRATION_EDGE",
            configuration,
            edges,
            failed_edges=(("ORI1", "DEC1"),),
        ),
        FaultScenario(
            "M56_2_INTEGRATION_FOLLOWER",
            configuration,
            edges,
            failed_nodes=("ORI2",),
        ),
        FaultScenario(
            "M56_2_INTEGRATION_ROOT",
            configuration,
            edges,
            failed_nodes=("OBS1",),
        ),
    )


@dataclass(frozen=True, slots=True)
class MethodCandidatePool:
    method: str
    scenario: FaultScenario
    seed: int
    candidate_budget: int
    candidates: tuple[ReconfigurationCandidate, ...]
    ranking: tuple[str, ...]
    source: str
    pool_exhausted: bool
    edge_budget_support: tuple[int, ...]
    version: str = STEP61_PILOT_POOL_VERSION

    def __post_init__(self) -> None:
        if self.method not in PILOT_METHODS:
            raise ValueError("Unknown Step61 pilot method.")
        if not self.candidates or len(self.candidates) > self.candidate_budget:
            raise ValueError("Method pool is empty or exceeds its candidate budget.")
        ids = tuple(item.topology_id for item in self.candidates)
        if len(ids) != len(set(ids)) or set(ids) != set(self.ranking):
            raise ValueError("Method pool identities and ranking are inconsistent.")
        if len(self.ranking) != len(ids):
            raise ValueError("Method ranking must contain every identity exactly once.")
        roots = {item.root_node for item in self.candidates}
        if roots != set(self.scenario.viable_root_candidates):
            raise ValueError("Method pool does not represent every viable root.")
        support = tuple(sorted({len(item.reconstructed_edges) for item in self.candidates}))
        if support != self.edge_budget_support:
            raise ValueError("edge_budget_support does not match the candidates.")

    def prefix(self, count: int) -> tuple[ReconfigurationCandidate, ...]:
        if type(count) is not int or count <= 0:
            raise ValueError("prefix count must be a positive integer.")
        by_id = {item.topology_id: item for item in self.candidates}
        return tuple(by_id[topology_id] for topology_id in self.ranking[:count])

    def to_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "method": self.method,
            "scenario_id": self.scenario.scenario_id,
            "seed": self.seed,
            "candidate_budget": self.candidate_budget,
            "candidate_count": len(self.candidates),
            "pool_exhausted": self.pool_exhausted,
            "source": self.source,
            "edge_budget_support": list(self.edge_budget_support),
            "viable_roots": list(self.scenario.viable_root_candidates),
            "represented_roots": sorted({item.root_node for item in self.candidates}),
            "strict_metrics_accessed": False,
            "ranking": list(self.ranking),
        }


def _unique(
    candidates: Iterable[ReconfigurationCandidate], *, limit: int
) -> tuple[ReconfigurationCandidate, ...]:
    selected: dict[str, ReconfigurationCandidate] = {}
    for candidate in candidates:
        selected.setdefault(candidate.topology_id, candidate)
        if len(selected) == limit:
            break
    return tuple(selected.values())


def _covers_roots(
    candidates: Sequence[ReconfigurationCandidate], scenario: FaultScenario
) -> bool:
    return {item.root_node for item in candidates} == set(
        scenario.viable_root_candidates
    )


def _ensure_root_coverage(
    candidates: Sequence[ReconfigurationCandidate],
    all_candidates: Sequence[ReconfigurationCandidate],
    scenario: FaultScenario,
    *,
    limit: int,
) -> tuple[ReconfigurationCandidate, ...]:
    selected = list(_unique(candidates, limit=limit))
    represented = {item.root_node for item in selected}
    missing = set(scenario.viable_root_candidates).difference(represented)
    for root in sorted(missing):
        replacement = next(
            (item for item in all_candidates if item.root_node == root), None
        )
        if replacement is None:
            raise RuntimeError(f"Method generated no candidate for viable root {root}.")
        if len(selected) == limit:
            removable = next(
                (
                    index
                    for index in range(len(selected) - 1, -1, -1)
                    if sum(item.root_node == selected[index].root_node for item in selected)
                    > 1
                ),
                None,
            )
            if removable is None:
                raise RuntimeError("Unable to reserve one candidate per viable root.")
            selected.pop(removable)
        if replacement.topology_id not in {item.topology_id for item in selected}:
            selected.append(replacement)
    if not _covers_roots(selected, scenario):
        raise RuntimeError("Root coverage repair failed.")
    return tuple(selected)


def _structural_rank(
    candidates: Sequence[ReconfigurationCandidate],
) -> tuple[str, ...]:
    costs: list[tuple[float, ...]] = []
    for candidate in candidates:
        condition, structure = standardize_candidate(candidate)
        scalar = compute_scalar_topology_features(
            condition.configuration, structure.canonical_edges
        )
        costs.append(
            (
                float(candidate.reconstruction_cost),
                float(len(candidate.reconstructed_edges)),
                float(scalar["root_distance_max"]),
                float(scalar["grounded_inverse_frobenius_per_sqrt_follower"]),
                float(scalar["grounded_condition_number_2"]),
            )
        )
    ranking, _ = _pareto_crowding_rank(
        tuple(item.topology_id for item in candidates), np.asarray(costs)
    )
    return ranking


def _add_only_candidates(
    scenario: FaultScenario, *, seed: int, candidate_budget: int
) -> tuple[ReconfigurationCandidate, ...]:
    per_root = (candidate_budget + len(scenario.viable_root_candidates) - 1) // len(
        scenario.viable_root_candidates
    )
    root_pools: list[tuple[ReconfigurationCandidate, ...]] = []
    for root_index, root_node in enumerate(scenario.viable_root_candidates):
        base = _repair_reachability(
            scenario,
            root_node,
            scenario.working_edges,
            seed=seed + root_index,
            variant_index=0,
        )
        if base is None:
            raise RuntimeError("Add-only route could not repair root reachability.")
        remaining = sorted(
            set(scenario.available_edges).difference(base),
            key=lambda edge: (
                sha256(
                    f"{scenario.scenario_id}|{root_node}|{seed}|{edge}".encode()
                ).digest(),
                edge,
            ),
        )
        selected: dict[str, ReconfigurationCandidate] = {}
        for size in range(len(remaining) + 1):
            for extras in combinations(remaining, size):
                candidate = build_candidate(scenario, root_node, (*base, *extras))
                if candidate.deleted_edges:
                    raise RuntimeError("Add-only generation deleted a working edge.")
                selected.setdefault(candidate.topology_id, candidate)
                if len(selected) == per_root:
                    break
            if len(selected) == per_root:
                break
        if not selected:
            raise RuntimeError("Add-only route generated an empty pool.")
        root_pools.append(tuple(selected.values()))
    interleaved: list[ReconfigurationCandidate] = []
    for position in range(per_root):
        interleaved.extend(
            pool[position] for pool in root_pools if position < len(pool)
        )
    return _unique(interleaved, limit=candidate_budget)


def _from_scratch_candidates(
    scenario: FaultScenario,
    *,
    seed: int,
    candidate_budget: int,
    edge_budget_support: Sequence[int],
) -> tuple[ReconfigurationCandidate, ...]:
    roots = scenario.viable_root_candidates
    tasks = [
        (root, budget)
        for root in roots
        for budget in sorted(set(int(value) for value in edge_budget_support))
        if len(scenario.surviving_nodes) - 1
        <= budget
        <= len(_available_edges_for_root(scenario, root))
    ]
    if not tasks:
        raise RuntimeError("No feasible from-scratch edge budget remains.")
    # Ask every edge-budget/root stratum for the full cap.  Small sparse strata
    # may contain fewer unique reachable graphs; over-requesting here lets the
    # deterministic interleave fill the shared cap from richer strata without
    # silently changing the edge-count support.
    per_task = candidate_budget
    task_pools: list[tuple[ReconfigurationCandidate, ...]] = []
    for task_index, (root, budget) in enumerate(tasks):
        task_pools.append(
            tuple(
                _random_candidates(
                    scenario,
                    root,
                    edge_budget=budget,
                    seed=seed + 1009 * task_index,
                    sample_count=per_task,
                )
            )
        )
    interleaved: list[ReconfigurationCandidate] = []
    for position in range(per_task):
        interleaved.extend(
            pool[position] for pool in task_pools if position < len(pool)
        )
    result = _unique(interleaved, limit=candidate_budget)
    if not result:
        raise RuntimeError("From-scratch route generated an empty pool.")
    return _ensure_root_coverage(result, interleaved, scenario, limit=candidate_budget)


def _method_pool(
    method: str,
    scenario: FaultScenario,
    seed: int,
    candidate_budget: int,
    candidates: Sequence[ReconfigurationCandidate],
    ranking: Sequence[str],
    source: str,
) -> MethodCandidatePool:
    limited = _ensure_root_coverage(
        tuple(candidates), tuple(candidates), scenario, limit=candidate_budget
    )
    allowed = {item.topology_id for item in limited}
    ordered = tuple(value for value in ranking if value in allowed)
    if set(ordered) != allowed:
        raise RuntimeError("Ranking did not cover the limited method pool.")
    return MethodCandidatePool(
        method=method,
        scenario=scenario,
        seed=seed,
        candidate_budget=candidate_budget,
        candidates=limited,
        ranking=ordered,
        source=source,
        pool_exhausted=len(limited) < candidate_budget,
        edge_budget_support=tuple(
            sorted({len(item.reconstructed_edges) for item in limited})
        ),
    )


def materialize_fair_method_pools(
    project_root: str | Path,
    scenario: FaultScenario,
    *,
    model: PerObjectivePredictor,
    seed: int,
    candidate_budget: int = 48,
) -> dict[str, MethodCandidatePool]:
    """Build every M61.2 method pool before accessing fault strict metrics."""

    root = Path(project_root).resolve()
    if not scenario.is_reconfiguration_feasible:
        raise ValueError("M61.2 pools require a feasible fault scenario.")
    budget = EvaluationBudget(
        generation_candidates=candidate_budget,
        ranked_candidates=min(24, candidate_budget),
        strict_evaluations=min(8, candidate_budget),
        seeds=(seed,),
    )
    request = ReconfigurationRequest(
        scenario=scenario,
        task_profile=TaskProfile(),
        budget=budget,
    )
    local_pool = generate_local_candidate_pool(
        scenario, candidate_budget=candidate_budget, seed=seed
    )
    local_ranking = rank_local_candidates(local_pool, model=model)
    pools: dict[str, MethodCandidatePool] = {}
    for method in (ROUTE_RULE, ROUTE_ML, ROUTE_FUSION):
        pools[method] = _method_pool(
            method,
            scenario,
            seed,
            candidate_budget,
            local_pool.candidates,
            local_ranking.ranking(method),
            "step61_shared_local_pool",
        )

    raw_library = _structural_library_pool(
        root, request, per_budget_limit=candidate_budget
    )
    library_all = _unique(
        (candidate for _, candidate in raw_library), limit=candidate_budget
    )
    if not library_all:
        raise RuntimeError("Step55 returned no mappable pilot library candidate.")
    library_order = tuple(item.topology_id for item in library_all)
    pools[METHOD_LIBRARY_FIRST] = _method_pool(
        METHOD_LIBRARY_FIRST,
        scenario,
        seed,
        candidate_budget,
        library_all,
        library_order,
        "sealed_step55_quality_order",
    )
    nearest_order = tuple(
        item.topology_id
        for item in sorted(
            library_all,
            key=lambda item: (
                item.reconstruction_cost,
                abs(len(item.reconstructed_edges) - len(scenario.working_edges)),
                item.topology_id,
            ),
        )
    )
    pools[METHOD_NEAREST_LIBRARY] = _method_pool(
        METHOD_NEAREST_LIBRARY,
        scenario,
        seed,
        candidate_budget,
        library_all,
        nearest_order,
        "sealed_step55_nearest_reconstruction_order",
    )

    add_only = _add_only_candidates(
        scenario, seed=seed, candidate_budget=candidate_budget
    )
    pools[METHOD_ADD_ONLY] = _method_pool(
        METHOD_ADD_ONLY,
        scenario,
        seed,
        candidate_budget,
        add_only,
        _structural_rank(add_only),
        "deterministic_working_edge_supersets",
    )

    local_support = tuple(
        sorted({len(item.reconstructed_edges) for item in local_pool.candidates})
    )
    scratch = _from_scratch_candidates(
        scenario,
        seed=seed + 17,
        candidate_budget=candidate_budget,
        edge_budget_support=local_support,
    )
    pools[METHOD_FROM_SCRATCH] = _method_pool(
        METHOD_FROM_SCRATCH,
        scenario,
        seed,
        candidate_budget,
        scratch,
        _structural_rank(scratch),
        "fresh_legal_graphs_matching_local_edge_count_support",
    )
    random_pool = _from_scratch_candidates(
        scenario,
        seed=seed + 31,
        candidate_budget=candidate_budget,
        edge_budget_support=local_support,
    )
    random_order = tuple(
        item.topology_id
        for item in sorted(
            random_pool,
            key=lambda item: (
                sha256(f"{seed}|{item.topology_id}".encode()).digest(),
                item.topology_id,
            ),
        )
    )
    pools[METHOD_RANDOM] = _method_pool(
        METHOD_RANDOM,
        scenario,
        seed,
        candidate_budget,
        random_pool,
        random_order,
        "fresh_legal_graphs_with_deterministic_random_order",
    )
    if tuple(pools) != PILOT_METHODS:
        pools = {method: pools[method] for method in PILOT_METHODS}
    return pools


def method_pool_contract_sha256(
    pools: Mapping[str, MethodCandidatePool],
    *,
    protocol_sha256: str,
    model_id: str,
) -> str:
    payload = {
        "version": STEP61_PILOT_POOL_VERSION,
        "protocol_sha256": protocol_sha256,
        "model_id": model_id,
        "pools": [pools[method].to_payload() for method in PILOT_METHODS],
        "strict_metrics_accessed": False,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


__all__ = [
    "PILOT_METHODS",
    "STEP61_PILOT_POOL_VERSION",
    "MethodCandidatePool",
    "frozen_pilot_scenarios",
    "materialize_fair_method_pools",
    "method_pool_contract_sha256",
]
