"""Target-free multiscale root-handover preparation for Step61 M61.5."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
from typing import Final

from ooda_topology.core import OODAConfiguration
from ooda_topology.predictor_v2.hybrid import PerObjectivePredictor
from ooda_topology.reconfiguration.multiscale import (
    LOCAL_SCALE_METHODS,
    PROFILE_NAMES,
    PROFILE_TARGETS,
    NormalHostTopology,
    _configuration_tuple,
    _edges_from_row,
    _host_frame,
    _profile_distance,
    _select_row_for_configuration,
    materialize_scale_method_pools,
    scale_pool_contract_sha256,
)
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
)
from ooda_topology.reconfiguration.pilot import (
    MethodCandidatePool,
    _add_only_candidates,
    _method_pool,
    _structural_rank,
)
from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    ReconfigurationCandidate,
    build_candidate,
)


STEP61_ROOT_HANDOVER_VERSION: Final[str] = "step61-m61.5-root-handover-1.0.0"


@dataclass(frozen=True, slots=True)
class FrozenRootHandover:
    """One root failure with immutable roles and all viable Observe roots exposed."""

    host: NormalHostTopology
    scenario: FaultScenario

    def __post_init__(self) -> None:
        if self.scenario.failed_nodes != (self.host.configuration.root_node,):
            raise ValueError("Root handover must fail exactly the original OBS1 root.")
        if not self.scenario.is_reconfiguration_feasible:
            raise ValueError("Frozen root-handover scenario must be feasible.")
        if self.scenario.viable_root_candidates != self.scenario.candidate_roots:
            raise ValueError("Every surviving Observe root must be structurally viable.")

    def to_payload(self) -> dict[str, object]:
        return {
            **self.host.to_payload(),
            "failed_node": self.host.configuration.root_node,
            "surviving_observe_roots": list(self.scenario.candidate_roots),
            "viable_root_candidates": list(self.scenario.viable_root_candidates),
            "scenario": self.scenario.to_payload(),
            "roles_reassigned": False,
            "strict_fault_metrics_accessed": False,
        }


def select_root_handover_hosts(
    project_root: str | Path, node_count: int
) -> tuple[NormalHostTopology, ...]:
    """Select up to four distinct hosts with at least two Observe aircraft."""

    root = Path(project_root).resolve()
    frame = _host_frame(root, node_count)
    configurations = {
        str(configuration_id): _configuration_tuple(
            group.iloc[0]["configuration_tuple"]
        )
        for configuration_id, group in frame.groupby("configuration_id", sort=True)
        if _configuration_tuple(group.iloc[0]["configuration_tuple"])[0] >= 2
    }
    selection_count = min(len(PROFILE_NAMES), len(configurations))
    if selection_count == 0:
        raise RuntimeError("Scale has no configuration with a surviving Observe root.")
    assignment = min(
        (
            (
                sum(
                    _profile_distance(
                        configurations[configuration_id], PROFILE_TARGETS[profile]
                    )
                    for configuration_id, profile in zip(
                        configuration_ids, profiles, strict=True
                    )
                ),
                configuration_ids,
                profiles,
            )
            for configuration_ids in combinations(
                sorted(configurations), selection_count
            )
            for profiles in permutations(PROFILE_NAMES, selection_count)
        ),
        key=lambda item: item,
    )
    hosts: list[NormalHostTopology] = []
    for configuration_id, profile in zip(
        assignment[1], assignment[2], strict=True
    ):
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
            identity_semantics = (
                "step55_or_step59_role_canonical_unlabeled_identity"
            )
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


def freeze_root_handover(host: NormalHostTopology) -> FrozenRootHandover:
    """Freeze OBS1 failure without inspecting any post-fault strict metric."""

    scenario = FaultScenario(
        scenario_id=(
            f"M61_5_N{host.node_count}_{host.profile_name.upper()}_"
            f"ROOT_{host.source_topology_id[:12]}"
        ),
        original_configuration=host.configuration,
        original_edges=host.canonical_edges,
        failed_nodes=(host.configuration.root_node,),
    )
    return FrozenRootHandover(host=host, scenario=scenario)


def multiscale_root_handover_scenarios(
    project_root: str | Path,
) -> tuple[FrozenRootHandover, ...]:
    result = []
    for node_count in (6, 8, 9, 11, 15, 20):
        for host in select_root_handover_hosts(project_root, node_count):
            result.append(freeze_root_handover(host))
    return tuple(result)


def _root_aware_constructive_candidates(
    scenario: FaultScenario,
    *,
    seed: int,
    candidate_budget: int,
    edge_budget_support: tuple[int, ...],
) -> tuple[ReconfigurationCandidate, ...]:
    """Construct a deterministic quota for every viable handover root.

    The M61.3 constructive baseline fills a single shared cap and can exhaust it
    before reaching later roots.  That behavior is valid for a fixed-root fault,
    but M61.5 requires every surviving Observe root to remain an optimization
    variable.  This adapter changes only groups for which the shared-cap builder
    fails the explicit root-coverage gate.
    """

    roots = tuple(scenario.viable_root_candidates)
    if candidate_budget < len(roots):
        raise ValueError("candidate_budget must cover every viable root.")
    base, remainder = divmod(candidate_budget, len(roots))
    quotas = {
        root: base + int(index < remainder) for index, root in enumerate(roots)
    }
    selected: dict[str, ReconfigurationCandidate] = {}
    for root_index, root_node in enumerate(roots):
        root_selected: dict[str, ReconfigurationCandidate] = {}
        supports = tuple(
            edge_budget
            for edge_budget in edge_budget_support
            if len(scenario.surviving_nodes) - 1 <= edge_budget
        )
        for support_index, edge_budget in enumerate(supports):
            available = tuple(
                edge for edge in scenario.available_edges if edge[1] != root_node
            )
            if edge_budget > len(available):
                continue
            for attempt in range(candidate_budget * 100):
                variant_seed = seed + 1009 * root_index + 97 * support_index
                tree = _repair_reachability(
                    scenario,
                    root_node,
                    (),
                    seed=variant_seed,
                    variant_index=attempt,
                )
                if tree is None or len(tree) > edge_budget:
                    continue
                tree_set = set(tree)
                extras = sorted(
                    (edge for edge in available if edge not in tree_set),
                    key=lambda edge: (
                        sha256(
                            f"{scenario.scenario_id}|{seed}|{root_node}|"
                            f"{support_index}|{attempt}|{edge}".encode()
                        ).digest(),
                        edge,
                    ),
                )[: edge_budget - len(tree)]
                if len(tree) + len(extras) != edge_budget:
                    continue
                candidate = build_candidate(
                    scenario, root_node, (*tree, *extras)
                )
                root_selected.setdefault(candidate.topology_id, candidate)
                if len(root_selected) == quotas[root_node]:
                    break
            if len(root_selected) == quotas[root_node]:
                break
        if not root_selected:
            raise RuntimeError(
                f"Root-aware constructive baseline generated no candidate for {root_node}."
            )
        selected.update(root_selected)
    return tuple(selected.values())


def _large_scale_root_coverage_fallback(
    handover: FrozenRootHandover,
    *,
    model: PerObjectivePredictor,
    seed: int,
    candidate_budget: int,
) -> tuple[dict[str, MethodCandidatePool], dict[str, str]]:
    """Rebuild the six large-scale pools with root-aware scratch baselines."""

    scenario = handover.scenario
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
    scratch = _root_aware_constructive_candidates(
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
        "root_aware_fresh_legal_graphs_matching_local_edge_count_support",
    )
    random_pool = _root_aware_constructive_candidates(
        scenario,
        seed=seed + 31,
        candidate_budget=candidate_budget,
        edge_budget_support=local_support,
    )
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
        "root_aware_fresh_legal_graphs_with_deterministic_random_order",
    )
    return (
        {method: pools[method] for method in LOCAL_SCALE_METHODS},
        {
            "library_first": "library_unavailable_at_scale",
            "nearest_library_topology": "library_unavailable_at_scale",
        },
    )


def materialize_root_handover_method_pools(
    project_root: str | Path,
    handover: FrozenRootHandover,
    *,
    model: PerObjectivePredictor,
    seed: int,
    candidate_budget: int = 24,
) -> tuple[dict[str, MethodCandidatePool], dict[str, str]]:
    """Build fair pools; every available pool represents every viable root."""

    try:
        pools, unavailable = materialize_scale_method_pools(
            project_root,
            handover.scenario,
            model=model,
            seed=seed,
            candidate_budget=candidate_budget,
        )
    except RuntimeError as error:
        if (
            len(handover.scenario.surviving_nodes) <= 9
            or "generated no candidate for viable root" not in str(error)
        ):
            raise
        pools, unavailable = _large_scale_root_coverage_fallback(
            handover,
            model=model,
            seed=seed,
            candidate_budget=candidate_budget,
        )
    expected = set(handover.scenario.viable_root_candidates)
    for method, pool in pools.items():
        represented = {candidate.root_node for candidate in pool.candidates}
        if represented != expected:
            raise RuntimeError(
                f"Method {method} did not represent every viable Observe root."
            )
    return pools, unavailable


def root_handover_pool_contract_sha256(
    pools: dict[str, MethodCandidatePool],
    unavailable: dict[str, str],
    *,
    protocol_sha256: str,
    model_id: str,
) -> str:
    return scale_pool_contract_sha256(
        pools,
        unavailable,
        protocol_sha256=protocol_sha256,
        model_id=f"{STEP61_ROOT_HANDOVER_VERSION}|{model_id}",
    )


__all__ = [
    "STEP61_ROOT_HANDOVER_VERSION",
    "FrozenRootHandover",
    "freeze_root_handover",
    "materialize_root_handover_method_pools",
    "multiscale_root_handover_scenarios",
    "root_handover_pool_contract_sha256",
    "select_root_handover_hosts",
]
