"""Target-free host and edge-failure preparation for Step61 M61.3."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Final, Literal, Mapping

import pandas as pd

from ooda_topology.core import Edge, OODAConfiguration, is_root_reachable
from ooda_topology.predictor_v2.hybrid import PerObjectivePredictor
from ooda_topology.reconfiguration.closed_loop import (
    ROUTE_FUSION,
    ROUTE_ML,
    ROUTE_RULE,
    _repair_reachability,
    generate_local_candidate_pool,
    rank_local_candidates,
)
from ooda_topology.reconfiguration.library_first import (
    METHOD_ADD_ONLY,
    METHOD_FROM_SCRATCH,
    METHOD_RANDOM,
    resolve_library_row_edges,
)
from ooda_topology.reconfiguration.pilot import (
    MethodCandidatePool,
    _add_only_candidates,
    _method_pool,
    _structural_rank,
    materialize_fair_method_pools,
)
from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    ReconfigurationCandidate,
    build_candidate,
)


STEP61_MULTISCALE_VERSION: Final[str] = "step61-m61.3-multiscale-1.0.0"
PROFILE_NAMES: Final[tuple[str, ...]] = (
    "balanced",
    "observe_heavy",
    "orient_heavy",
    "decide_act_heavy",
)
PROFILE_TARGETS: Final[dict[str, tuple[float, float, float, float]]] = {
    "balanced": (0.25, 0.25, 0.25, 0.25),
    "observe_heavy": (0.40, 0.20, 0.20, 0.20),
    "orient_heavy": (0.20, 0.40, 0.20, 0.20),
    "decide_act_heavy": (0.15, 0.20, 0.325, 0.325),
}
LOCAL_SCALE_METHODS: Final[tuple[str, ...]] = (
    METHOD_ADD_ONLY,
    METHOD_FROM_SCRATCH,
    METHOD_RANDOM,
    ROUTE_RULE,
    ROUTE_ML,
    ROUTE_FUSION,
)

FailureEdgeMode = Literal["critical", "redundant"]


@dataclass(frozen=True, slots=True)
class NormalHostTopology:
    node_count: int
    profile_name: str
    configuration_id: str
    configuration: OODAConfiguration
    source_topology_id: str
    source_claim_scope: str
    source_quality_layer: str
    source_identity_semantics: str
    canonical_edges: tuple[Edge, ...]

    def __post_init__(self) -> None:
        if self.profile_name not in PROFILE_NAMES:
            raise ValueError("Unknown frozen host profile.")
        if self.node_count != sum(self.configuration.configuration_tuple):
            raise ValueError("Host scale and OODA configuration differ.")
        if not is_root_reachable(self.configuration, self.canonical_edges):
            raise ValueError("Normal host must be root reachable.")
        if len(self.source_topology_id) != 64:
            raise ValueError("Host topology identity must be a full SHA-256.")

    def to_payload(self) -> dict[str, object]:
        return {
            "node_count": self.node_count,
            "profile_name": self.profile_name,
            "configuration_id": self.configuration_id,
            "configuration_tuple": list(self.configuration.configuration_tuple),
            "source_topology_id": self.source_topology_id,
            "source_claim_scope": self.source_claim_scope,
            "source_quality_layer": self.source_quality_layer,
            "source_identity_semantics": self.source_identity_semantics,
            "canonical_edges": [list(edge) for edge in self.canonical_edges],
        }


@dataclass(frozen=True, slots=True)
class FrozenEdgeFailure:
    host: NormalHostTopology
    mode: FailureEdgeMode
    failed_edge: Edge
    root_reach_loss: int
    requested_mode_available: bool
    scenario: FaultScenario

    def to_payload(self) -> dict[str, object]:
        return {
            **self.host.to_payload(),
            "failure_mode": self.mode,
            "failed_edge": list(self.failed_edge),
            "root_reach_loss": self.root_reach_loss,
            "requested_mode_available": self.requested_mode_available,
            "scenario": self.scenario.to_payload(),
            "strict_fault_metrics_accessed": False,
        }


def _configuration_tuple(value: object) -> tuple[int, int, int, int]:
    if isinstance(value, str):
        parsed = tuple(int(part.strip()) for part in value.split(","))
    elif isinstance(value, (tuple, list)):
        parsed = tuple(int(part) for part in value)
    else:
        raise ValueError(f"Unsupported configuration tuple: {value!r}")
    if len(parsed) != 4:
        raise ValueError("OODA configuration tuple must contain four counts.")
    return parsed  # type: ignore[return-value]


def _host_frame(project_root: Path, node_count: int) -> pd.DataFrame:
    if node_count in {6, 8, 9}:
        frame = pd.read_parquet(
            project_root
            / "data/topology_library/step55_unified_4_9_v1/layered_topologies.parquet"
        )
        return frame.loc[frame["node_count"] == node_count].copy()
    if node_count == 11:
        frame = pd.read_parquet(
            project_root
            / "data/topology_library/step59_eleven_best_found_formal_v1.parquet"
        )
        frame["node_count"] = 11
        return frame
    if node_count in {15, 20}:
        frame = pd.read_parquet(
            project_root
            / "data/topology_library/step60_large_scale_best_found_formal_v1.parquet"
        )
        return frame.loc[frame["node_count"] == node_count].copy()
    raise ValueError("M61.3 host scale must be one of 6, 8, 9, 11, 15, 20.")


def _profile_distance(
    configuration: tuple[int, int, int, int], target: tuple[float, ...]
) -> float:
    node_count = sum(configuration)
    return sum(
        abs(count / node_count - expected)
        for count, expected in zip(configuration, target, strict=True)
    )


def _representative_priority(row: pd.Series) -> int:
    if "is_task_representative" in row:
        value = row["is_task_representative"]
        return 0 if pd.notna(value) and bool(value) else 1
    presets = str(row.get("task_representative_presets", ""))
    return 0 if "balanced" in presets.split("|") else 1


def _select_row_for_configuration(group: pd.DataFrame) -> pd.Series:
    pareto = group.loc[group["quality_layer"] == "pareto_core"]
    eligible = pareto if not pareto.empty else group
    budgets = sorted(set(eligible["edge_budget"].astype(int)))
    median_budget = budgets[(len(budgets) - 1) // 2]
    at_budget = eligible.loc[eligible["edge_budget"] == median_budget].copy()
    at_budget["_representative_priority"] = at_budget.apply(
        _representative_priority, axis=1
    )
    return at_budget.sort_values(
        ["_representative_priority", "topology_id"], kind="stable"
    ).iloc[0]


def _edges_from_row(
    project_root: Path, node_count: int, row: pd.Series
) -> tuple[Edge, ...]:
    value = row.get("canonical_edges_json")
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        return tuple((str(edge[0]), str(edge[1])) for edge in parsed)
    if node_count <= 9:
        return resolve_library_row_edges(project_root, row)
    raise RuntimeError("A large-scale host row has no canonical edge list.")


def select_normal_hosts(
    project_root: str | Path, node_count: int
) -> tuple[NormalHostTopology, ...]:
    """Select four role-ratio-diverse hosts without fault strict metrics."""

    root = Path(project_root).resolve()
    frame = _host_frame(root, node_count)
    configurations = {
        str(configuration_id): _configuration_tuple(group.iloc[0]["configuration_tuple"])
        for configuration_id, group in frame.groupby("configuration_id", sort=True)
    }
    selected_ids: set[str] = set()
    hosts: list[NormalHostTopology] = []
    for profile in PROFILE_NAMES:
        available = [
            configuration_id
            for configuration_id in configurations
            if configuration_id not in selected_ids
        ]
        if not available:
            raise RuntimeError("Not enough distinct configurations for frozen profiles.")
        configuration_id = min(
            available,
            key=lambda value: (
                _profile_distance(configurations[value], PROFILE_TARGETS[profile]),
                value,
            ),
        )
        selected_ids.add(configuration_id)
        row = _select_row_for_configuration(
            frame.loc[frame["configuration_id"] == configuration_id]
        )
        configuration = OODAConfiguration(*configurations[configuration_id])
        identity_semantics = str(
            row.get(
                "identity_semantics",
                "step55_or_step59_role_canonical_unlabeled_identity",
            )
        )
        if identity_semantics == "nan":
            identity_semantics = "step55_or_step59_role_canonical_unlabeled_identity"
        hosts.append(
            NormalHostTopology(
                node_count=node_count,
                profile_name=profile,
                configuration_id=configuration_id,
                configuration=configuration,
                source_topology_id=str(row["topology_id"]),
                source_claim_scope=str(row.get("claim_scope", "")),
                source_quality_layer=str(row["quality_layer"]),
                source_identity_semantics=identity_semantics,
                canonical_edges=_edges_from_row(root, node_count, row),
            )
        )
    return tuple(hosts)


def _reachable_count(
    configuration: OODAConfiguration, edges: tuple[Edge, ...]
) -> int:
    nodes = configuration.canonical_nodes
    outgoing = {node: [] for node in nodes}
    for source, target in edges:
        outgoing[source].append(target)
    visited = {configuration.root_node}
    queue = [configuration.root_node]
    for source in queue:
        for target in outgoing[source]:
            if target not in visited:
                visited.add(target)
                queue.append(target)
    return len(visited)


def freeze_edge_failure(
    host: NormalHostTopology, mode: FailureEdgeMode
) -> FrozenEdgeFailure:
    """Choose a critical or redundant host edge using structure only."""

    if mode not in {"critical", "redundant"}:
        raise ValueError("Unknown edge-failure mode.")
    losses = {
        edge: host.node_count
        - _reachable_count(
            host.configuration,
            tuple(item for item in host.canonical_edges if item != edge),
        )
        for edge in host.canonical_edges
    }
    feasible_scenarios: dict[Edge, FaultScenario] = {}
    for edge in host.canonical_edges:
        scenario = FaultScenario(
            scenario_id=(
                f"M61_3_N{host.node_count}_{host.profile_name.upper()}_"
                f"{mode.upper()}_{host.source_topology_id[:12]}"
            ),
            original_configuration=host.configuration,
            original_edges=host.canonical_edges,
            failed_edges=(edge,),
        )
        if scenario.is_reconfiguration_feasible:
            feasible_scenarios[edge] = scenario
    if not feasible_scenarios:
        raise RuntimeError("The selected host has no reconfigurable edge failure.")
    matching = [
        edge
        for edge in feasible_scenarios
        if (loss := losses[edge]) >= 0
        if (mode == "critical" and loss > 0)
        or (mode == "redundant" and loss == 0)
    ]
    requested_available = bool(matching)
    eligible = matching or list(feasible_scenarios)
    if mode == "critical":
        failed = min(
            eligible,
            key=lambda edge: (
                -losses[edge],
                sha256(f"{host.source_topology_id}|critical|{edge}".encode()).digest(),
                edge,
            ),
        )
    else:
        failed = min(
            eligible,
            key=lambda edge: (
                losses[edge],
                sha256(f"{host.source_topology_id}|redundant|{edge}".encode()).digest(),
                edge,
            ),
        )
    scenario = feasible_scenarios[failed]
    return FrozenEdgeFailure(
        host=host,
        mode=mode,
        failed_edge=failed,
        root_reach_loss=losses[failed],
        requested_mode_available=requested_available,
        scenario=scenario,
    )


def multiscale_edge_failure_scenarios(
    project_root: str | Path,
) -> tuple[FrozenEdgeFailure, ...]:
    result: list[FrozenEdgeFailure] = []
    for node_count in (6, 8, 9, 11, 15, 20):
        for index, host in enumerate(select_normal_hosts(project_root, node_count)):
            mode: FailureEdgeMode = "critical" if index % 2 == 0 else "redundant"
            result.append(freeze_edge_failure(host, mode))
    return tuple(result)


def _constructive_from_scratch_candidates(
    scenario: FaultScenario,
    *,
    seed: int,
    candidate_budget: int,
    edge_budget_support: tuple[int, ...],
) -> tuple[ReconfigurationCandidate, ...]:
    """Construct reachable fresh graphs without rejection at large scale."""

    selected: dict[str, ReconfigurationCandidate] = {}
    tasks = [
        (root, edge_budget)
        for root in scenario.viable_root_candidates
        for edge_budget in edge_budget_support
        if len(scenario.surviving_nodes) - 1 <= edge_budget
    ]
    for task_index, (root_node, edge_budget) in enumerate(tasks):
        available = tuple(
            edge for edge in scenario.available_edges if edge[1] != root_node
        )
        if edge_budget > len(available):
            continue
        for attempt in range(candidate_budget * 100):
            tree = _repair_reachability(
                scenario,
                root_node,
                (),
                seed=seed + 1009 * task_index,
                variant_index=attempt,
            )
            if tree is None or len(tree) > edge_budget:
                continue
            tree_set = set(tree)
            extras = sorted(
                (edge for edge in available if edge not in tree_set),
                key=lambda edge: (
                    sha256(
                        f"{scenario.scenario_id}|{seed}|{task_index}|"
                        f"{attempt}|{edge}".encode()
                    ).digest(),
                    edge,
                ),
            )[: edge_budget - len(tree)]
            if len(tree) + len(extras) != edge_budget:
                continue
            candidate = build_candidate(scenario, root_node, (*tree, *extras))
            selected.setdefault(candidate.topology_id, candidate)
            if len(selected) == candidate_budget:
                return tuple(selected.values())
    return tuple(selected.values())


def materialize_scale_method_pools(
    project_root: str | Path,
    scenario: FaultScenario,
    *,
    model: PerObjectivePredictor,
    seed: int,
    candidate_budget: int = 48,
) -> tuple[dict[str, MethodCandidatePool], dict[str, str]]:
    """Materialize 8 methods through n9 and 6 local methods above n9."""

    node_count = len(scenario.surviving_nodes)
    if node_count <= 9:
        try:
            return (
                materialize_fair_method_pools(
                    project_root,
                    scenario,
                    model=model,
                    seed=seed,
                    candidate_budget=candidate_budget,
                ),
                {},
            )
        except RuntimeError as error:
            if str(error) != "Step55 returned no mappable pilot library candidate.":
                raise
            library_status = "library_pool_empty_under_fault"
    else:
        library_status = "library_unavailable_at_scale"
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
    scratch = _constructive_from_scratch_candidates(
        scenario,
        seed=seed + 17,
        candidate_budget=candidate_budget,
        edge_budget_support=local_support,
    )
    if not scratch:
        raise RuntimeError("Large-scale constructive from-scratch pool is empty.")
    pools[METHOD_FROM_SCRATCH] = _method_pool(
        METHOD_FROM_SCRATCH,
        scenario,
        seed,
        candidate_budget,
        scratch,
        _structural_rank(scratch),
        "fresh_legal_graphs_matching_local_edge_count_support",
    )
    random_pool = _constructive_from_scratch_candidates(
        scenario,
        seed=seed + 31,
        candidate_budget=candidate_budget,
        edge_budget_support=local_support,
    )
    if not random_pool:
        raise RuntimeError("Large-scale constructive random pool is empty.")
    random_ranking = tuple(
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
        random_ranking,
        "fresh_legal_graphs_with_deterministic_random_order",
    )
    ordered = {method: pools[method] for method in LOCAL_SCALE_METHODS}
    unavailable = {
        "library_first": library_status,
        "nearest_library_topology": library_status,
    }
    return ordered, unavailable


def scale_pool_contract_sha256(
    pools: Mapping[str, MethodCandidatePool],
    unavailable: Mapping[str, str],
    *,
    protocol_sha256: str,
    model_id: str,
) -> str:
    payload = {
        "version": STEP61_MULTISCALE_VERSION,
        "protocol_sha256": protocol_sha256,
        "model_id": model_id,
        "pools": [pools[method].to_payload() for method in pools],
        "unavailable_methods": dict(unavailable),
        "strict_fault_metrics_accessed": False,
    }
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


__all__ = [
    "LOCAL_SCALE_METHODS",
    "PROFILE_NAMES",
    "STEP61_MULTISCALE_VERSION",
    "FrozenEdgeFailure",
    "NormalHostTopology",
    "freeze_edge_failure",
    "materialize_scale_method_pools",
    "multiscale_edge_failure_scenarios",
    "scale_pool_contract_sha256",
    "select_normal_hosts",
]
