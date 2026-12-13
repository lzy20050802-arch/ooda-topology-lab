"""Target-free scenario and candidate preparation for Step80 M80.1."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Final, Mapping, Sequence

import pandas as pd

from ooda_topology.core import Edge, OODAConfiguration, layer_of_node
from ooda_topology.predictor_v2.hybrid import PerObjectivePredictor
from ooda_topology.reconfiguration.closed_loop import (
    ROUTE_FUSION,
    ROUTE_ML,
    ROUTE_RULE,
)
from ooda_topology.reconfiguration.library_first import (
    METHOD_ADD_ONLY,
    METHOD_FROM_SCRATCH,
    METHOD_NEAREST_LIBRARY,
    METHOD_RANDOM,
)
from ooda_topology.reconfiguration.multiscale import materialize_scale_method_pools
from ooda_topology.reconfiguration.pilot import MethodCandidatePool
from ooda_topology.reconfiguration.protocol import (
    FailureKind,
    FaultScenario,
    ReconfigurationCandidate,
)
from ooda_topology.reconfiguration.root_handover_multiscale import (
    FrozenRootHandover,
    _large_scale_root_coverage_fallback,
    materialize_root_handover_method_pools,
)
from ooda_topology.reconfiguration.step80_protocol import (
    EXPECTED_ROUTES,
    load_step80_protocol,
)


STEP80_CANDIDATE_VERSION: Final[str] = "step80-m80.1-candidates-1.0.0"
FIXED_ROUTER: Final[str] = "fixed_fault_router"
STEP80_METHODS: Final[tuple[str, ...]] = (
    FIXED_ROUTER,
    ROUTE_RULE,
    ROUTE_ML,
    ROUTE_FUSION,
    METHOD_RANDOM,
    METHOD_ADD_ONLY,
    METHOD_NEAREST_LIBRARY,
    METHOD_FROM_SCRATCH,
)


def _configuration_tuple(value: object) -> tuple[int, int, int, int]:
    if isinstance(value, str):
        parsed = tuple(int(part.strip()) for part in value.split(","))
    elif isinstance(value, (tuple, list)):
        parsed = tuple(int(part) for part in value)
    else:
        raise ValueError(f"Unsupported configuration tuple: {value!r}")
    if len(parsed) != 4:
        raise ValueError("OODA configuration tuple must contain four counts")
    return parsed  # type: ignore[return-value]


def _edges(value: object) -> tuple[Edge, ...]:
    parsed = json.loads(str(value)) if isinstance(value, str) else value
    if not isinstance(parsed, (tuple, list)):
        raise ValueError("canonical_edges_json must contain an edge list")
    return tuple((str(edge[0]), str(edge[1])) for edge in parsed)


@dataclass(frozen=True, slots=True)
class Step80Host:
    node_count: int
    configuration_id: str
    configuration: OODAConfiguration
    source_topology_id: str
    source_claim_scope: str
    canonical_edges: tuple[Edge, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "node_count": self.node_count,
            "configuration_id": self.configuration_id,
            "configuration_tuple": list(self.configuration.configuration_tuple),
            "source_topology_id": self.source_topology_id,
            "source_claim_scope": self.source_claim_scope,
            "canonical_edges": [list(edge) for edge in self.canonical_edges],
        }


@dataclass(frozen=True, slots=True)
class Step80Scenario:
    host: Step80Host
    scenario: FaultScenario
    failed_item: str

    def to_payload(self) -> dict[str, object]:
        return {
            **self.host.to_payload(),
            "failure_kind": self.scenario.failure_kind.value,
            "failed_item": self.failed_item,
            "scenario": self.scenario.to_payload(),
            "strict_fault_metrics_accessed": False,
        }


@dataclass(frozen=True, slots=True)
class Step80MethodPool:
    method: str
    scenario: FaultScenario
    seed: int
    candidate_budget: int
    candidates: tuple[ReconfigurationCandidate, ...]
    ranking: tuple[str, ...]
    source: str
    pool_exhausted: bool
    edge_budget_support: tuple[int, ...]
    version: str = STEP80_CANDIDATE_VERSION

    def __post_init__(self) -> None:
        if self.method not in STEP80_METHODS:
            raise ValueError("Unknown Step80 method")
        identities = tuple(item.topology_id for item in self.candidates)
        if not identities or len(identities) > self.candidate_budget:
            raise ValueError("Step80 pool is empty or exceeds its budget")
        if len(identities) != len(set(identities)) or set(identities) != set(self.ranking):
            raise ValueError("Step80 pool identities and ranking differ")
        if {item.root_node for item in self.candidates} != set(self.scenario.viable_root_candidates):
            raise ValueError("Step80 pool omits at least one viable root")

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


def select_step80_hosts(project_root: str | Path) -> tuple[Step80Host, ...]:
    """Select two Step72 hosts per scale using only frozen structural fields."""

    root = Path(project_root).resolve()
    protocol = load_step80_protocol(root)
    library = pd.read_parquet(
        root / protocol["development_evidence"]["step72_normal_library"]
    )
    hosts: list[Step80Host] = []
    for node_count in protocol["prospective_design"]["node_counts"]:
        scale = library.loc[
            library["node_count"].eq(node_count)
            & library["quality_layer"].eq("pareto_core")
            & library["configuration_tuple"].str.split(",").str[0].astype(int).ge(2)
        ].copy()
        configuration_ids = sorted(scale["configuration_id"].astype(str).unique())
        for configuration_id in (configuration_ids[0], configuration_ids[-1]):
            group = scale.loc[scale["configuration_id"].eq(configuration_id)].copy()
            row = group.sort_values(
                [
                    "edge_budget",
                    "settling_time",
                    "worst_case_error_energy",
                    "topology_id",
                ],
                kind="stable",
            ).iloc[0]
            counts = _configuration_tuple(row["configuration_tuple"])
            hosts.append(
                Step80Host(
                    node_count=int(node_count),
                    configuration_id=configuration_id,
                    configuration=OODAConfiguration(*counts),
                    source_topology_id=str(row["topology_id"]),
                    source_claim_scope=str(row["claim_scope"]),
                    canonical_edges=_edges(row["canonical_edges_json"]),
                )
            )
    if len(hosts) != 10 or len({item.source_topology_id for item in hosts}) != 10:
        raise RuntimeError("Step80 source selection did not produce ten unique hosts")
    return tuple(hosts)


def _follower_to_fail(configuration: OODAConfiguration) -> str:
    counts = dict(zip(("OBS", "ORI", "DEC", "ACT"), configuration.configuration_tuple, strict=True))
    for role in ("ACT", "DEC", "ORI", "OBS"):
        if counts[role] >= 2:
            return next(
                node
                for node in configuration.canonical_nodes
                if layer_of_node(configuration, node) == role
                and node != configuration.root_node
            )
    raise RuntimeError("No non-extinguishing follower failure is available")


def materialize_step80_scenarios(project_root: str | Path) -> tuple[Step80Scenario, ...]:
    result: list[Step80Scenario] = []
    for host in select_step80_hosts(project_root):
        prefix = f"M80_1_N{host.node_count}_{host.configuration_id}_{host.source_topology_id[:12]}"
        root = host.configuration.root_node
        root_edges = sorted(edge for edge in host.canonical_edges if edge[0] == root)
        if not root_edges:
            raise RuntimeError("Selected Step80 host has no root-outgoing edge")
        edge = root_edges[0]
        edge_scenario = FaultScenario(
            f"{prefix}_EDGE", host.configuration, host.canonical_edges, failed_edges=(edge,)
        )
        follower = _follower_to_fail(host.configuration)
        follower_scenario = FaultScenario(
            f"{prefix}_FOLLOWER",
            host.configuration,
            host.canonical_edges,
            failed_nodes=(follower,),
        )
        root_scenario = FaultScenario(
            f"{prefix}_ROOT",
            host.configuration,
            host.canonical_edges,
            failed_nodes=(root,),
        )
        result.extend(
            (
                Step80Scenario(host, edge_scenario, json.dumps(list(edge), separators=(",", ":"))),
                Step80Scenario(host, follower_scenario, follower),
                Step80Scenario(host, root_scenario, root),
            )
        )
    if len(result) != 30 or not all(item.scenario.is_reconfiguration_feasible for item in result):
        raise RuntimeError("Step80 must contain exactly thirty feasible scenarios")
    return tuple(result)


def root_round_robin_ranking(
    pool: MethodCandidatePool | Step80MethodPool,
    ranking: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Preserve within-root order while exposing every viable root before repeats."""

    order = tuple(ranking or pool.ranking)
    by_id = {item.topology_id: item for item in pool.candidates}
    if set(order) != set(by_id) or len(order) != len(by_id):
        raise ValueError("Ranking must cover the pool exactly once")
    roots = pool.scenario.viable_root_candidates
    buckets = {root: [] for root in roots}
    for topology_id in order:
        buckets[by_id[topology_id].root_node].append(topology_id)
    output: list[str] = []
    for position in range(max(len(values) for values in buckets.values())):
        for root in roots:
            if position < len(buckets[root]):
                output.append(buckets[root][position])
    return tuple(output)


def _nearest_library_ranking(
    project_root: Path,
    scenario: Step80Scenario,
    pool: MethodCandidatePool | Step80MethodPool,
) -> tuple[str, ...]:
    protocol = load_step80_protocol(project_root)
    library = pd.read_parquet(
        project_root / protocol["development_evidence"]["step72_normal_library"],
        filters=[
            ("node_count", "==", scenario.host.node_count),
            ("configuration_id", "==", scenario.host.configuration_id),
        ],
    )
    references = []
    available = set(scenario.scenario.available_edges)
    for value in library["canonical_edges_json"]:
        references.append(set(_edges(value)).intersection(available))
    if not references:
        raise RuntimeError("No same-configuration Step72 reference topology exists")
    ranked = sorted(
        pool.candidates,
        key=lambda item: (
            min(len(set(item.reconstructed_edges).symmetric_difference(ref)) for ref in references),
            item.reconstruction_cost,
            abs(len(item.reconstructed_edges) - len(scenario.scenario.working_edges)),
            item.topology_id,
        ),
    )
    return tuple(item.topology_id for item in ranked)


def _copy_pool(
    method: str,
    source: MethodCandidatePool | Step80MethodPool,
    ranking: Sequence[str],
    source_label: str,
) -> Step80MethodPool:
    ordered = root_round_robin_ranking(source, ranking)
    return Step80MethodPool(
        method=method,
        scenario=source.scenario,
        seed=source.seed,
        candidate_budget=source.candidate_budget,
        candidates=source.candidates,
        ranking=ordered,
        source=source_label,
        pool_exhausted=source.pool_exhausted,
        edge_budget_support=source.edge_budget_support,
        version=STEP80_CANDIDATE_VERSION,
    )


def materialize_step80_method_pools(
    project_root: str | Path,
    frozen: Step80Scenario,
    *,
    model: PerObjectivePredictor,
    seed: int,
    candidate_budget: int = 96,
) -> dict[str, Step80MethodPool]:
    """Build eight frozen methods without reading any Step80 strict target."""

    root = Path(project_root).resolve()
    if frozen.scenario.failure_kind is FailureKind.ROOT_NODE:
        handover = FrozenRootHandover(  # type: ignore[arg-type]
            host=frozen.host, scenario=frozen.scenario
        )
        try:
            base, _ = materialize_root_handover_method_pools(
                root,
                handover,
                model=model,
                seed=seed,
                candidate_budget=candidate_budget,
            )
        except RuntimeError as error:
            if "generated no candidate for viable root" not in str(error):
                raise
            base, _ = _large_scale_root_coverage_fallback(
                handover,
                model=model,
                seed=seed,
                candidate_budget=candidate_budget,
            )
    else:
        base, _ = materialize_scale_method_pools(
            root,
            frozen.scenario,
            model=model,
            seed=seed,
            candidate_budget=candidate_budget,
        )
    normalized = {
        method: _copy_pool(method, pool, pool.ranking, pool.source)
        for method, pool in base.items()
    }
    local = base[ROUTE_RULE]
    normalized[METHOD_NEAREST_LIBRARY] = _copy_pool(
        METHOD_NEAREST_LIBRARY,
        local,
        _nearest_library_ranking(root, frozen, local),
        "step72_same_configuration_nearest_structure_ranking_of_shared_legal_pool",
    )
    routed = EXPECTED_ROUTES[frozen.scenario.failure_kind.value]
    routed_pool = normalized[routed]
    normalized[FIXED_ROUTER] = _copy_pool(
        FIXED_ROUTER,
        routed_pool,
        routed_pool.ranking,
        f"frozen_failure_kind_route_to:{routed}",
    )
    return {method: normalized[method] for method in STEP80_METHODS}


def step80_pool_contract_sha256(
    pools: Mapping[str, Step80MethodPool],
    *,
    protocol_sha256: str,
    model_id: str,
) -> str:
    payload = {
        "version": STEP80_CANDIDATE_VERSION,
        "protocol_sha256": protocol_sha256,
        "model_id": model_id,
        "pools": [pools[method].to_payload() for method in STEP80_METHODS],
        "strict_metrics_accessed": False,
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


__all__ = [
    "FIXED_ROUTER",
    "STEP80_CANDIDATE_VERSION",
    "STEP80_METHODS",
    "Step80Host",
    "Step80MethodPool",
    "Step80Scenario",
    "materialize_step80_method_pools",
    "materialize_step80_scenarios",
    "root_round_robin_ranking",
    "select_step80_hosts",
    "step80_pool_contract_sha256",
]
