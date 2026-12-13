"""Role-coloured follower components extracted from small OODA topologies.

This is an experimental, provenance-preserving knowledge bank. Component
certificates describe the isolated root-star block; they do not certify an
assembled graph, which must still pass the common strict evaluator.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from fractions import Fraction
from math import log
from typing import Iterable, Mapping, Sequence

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.constructive_certificate import evaluate_certified_or_strict
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskPreset, TaskProfile
from ooda_topology.cross_scale.simple_constructive import _key, _structure
from ooda_topology.search.performance_core_factorization import universal_core_edges

VERSION = "role-coloured-component-bank-0.1.0"
_ROLE_ORDER = ("OBS", "ORI", "DEC", "ACT")


@dataclass(frozen=True, slots=True)
class RoleComponent:
    component_id: str
    roles: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    node_count: int
    extra_edge_count: int
    redundant_receivers: int
    local_edge_count: int
    local_survive_count: int
    local_r1_numerator: int
    certificate_follower_count: int
    certificate_settling_time: float
    certificate_energy: float
    certificate_backend: str

    def to_payload(self) -> dict[str, object]:
        result = asdict(self)
        result["roles"] = list(self.roles)
        result["edges"] = [list(edge) for edge in self.edges]
        return result


@dataclass(frozen=True, slots=True)
class ComponentAssemblyPool:
    candidates: tuple[GeneratedStructure, ...]
    ranking: tuple[str, ...]
    explored_compositions: int
    source_component_ids: tuple[str, ...]
    predicted_metrics: tuple[dict[str, object], ...]
    status: str


def _role(node: str) -> str:
    for role in _ROLE_ORDER:
        if node.startswith(role) and node[len(role):].isdigit():
            return role
    raise ValueError(f"Unknown OODA node label: {node!r}")


def _component_identity(roles: tuple[str, ...], edges: tuple[tuple[int, int], ...]) -> str:
    identity = json.dumps({"version": VERSION, "roles": roles, "edges": edges},
                          separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(identity.encode("ascii")).hexdigest()


def _canonical_component(
    nodes: Sequence[str], edges: Sequence[tuple[str, str]]
) -> tuple[tuple[str, ...], tuple[tuple[int, int], ...]]:
    """Canonicalize only permutations within the same OODA role."""
    role_by_node = {node: _role(node) for node in nodes}
    role_groups = [tuple(sorted(node for node in nodes if role_by_node[node] == role))
                   for role in _ROLE_ORDER]
    role_groups = [group for group in role_groups if group]
    best: tuple[tuple[str, ...], tuple[tuple[int, int], ...]] | None = None
    for choices in itertools.product(*(itertools.permutations(group) for group in role_groups)):
        ordered = tuple(node for group in choices for node in group)
        positions = {node: index for index, node in enumerate(ordered)}
        encoded_edges = tuple(sorted((positions[source], positions[target]) for source, target in edges))
        roles = tuple(role_by_node[node] for node in ordered)
        candidate = (roles, encoded_edges)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("A role component must contain at least one follower")
    return best


def extract_role_components(
    configuration: OODAConfiguration,
    edges: Sequence[tuple[str, str]],
    *,
    allowed_sizes: tuple[int, ...] = (2, 3),
) -> tuple[tuple[tuple[str, ...], tuple[tuple[int, int], ...]], ...]:
    """Return weak follower components after removing the root broadcast star.

    Root-star edges are required exactly once for each follower. Edges into the
    root, duplicate edges, and role-illegal edges are rejected. Isolated
    followers are omitted because their block is the trivial identity matrix.
    """
    nodes = configuration.canonical_nodes
    root = configuration.root_node
    node_set = set(nodes)
    if len(set(edges)) != len(edges):
        raise ValueError("Duplicate topology edges")
    star = {(root, node) for node in nodes if node != root}
    if not star.issubset(edges):
        raise ValueError("Every follower must have its root broadcast edge")
    layer = {node: index for index, role in enumerate(_ROLE_ORDER)
             for node in configuration.nodes_by_layer[role]}
    extras: list[tuple[str, str]] = []
    for source, target in edges:
        if source not in node_set or target not in node_set or source == target:
            raise ValueError("Unknown node or self-loop")
        if target == root or layer[source] > layer[target]:
            raise ValueError("Edge violates root-free OODA direction")
        if source != root:
            extras.append((source, target))
    followers = tuple(node for node in nodes if node != root)
    adjacency: dict[str, set[str]] = {node: set() for node in followers}
    for source, target in extras:
        adjacency[source].add(target)
        adjacency[target].add(source)
    unseen = set(followers)
    result = []
    while unseen:
        start = min(unseen)
        queue = deque([start])
        unseen.remove(start)
        component = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbour in sorted(adjacency[current] & unseen):
                unseen.remove(neighbour)
                queue.append(neighbour)
        if len(component) not in allowed_sizes:
            continue
        members = set(component)
        local_edges = tuple(edge for edge in extras if edge[0] in members and edge[1] in members)
        result.append(_canonical_component(component, local_edges))
    return tuple(sorted(result))


def certify_role_component(
    roles: Sequence[str], edges: Sequence[tuple[int, int]]
) -> RoleComponent:
    """Strictly certify one root-star component in an independent core.

    Two-node blocks are padded by one isolated root-fed follower so the frozen
    evaluator's minimum core size is met. The added identity block cannot raise
    T or J: every root-star block has the all-ones mode with T >= ln(50) and
    J >= 1/2. The padding edge is excluded from the component R1 denominator.
    """
    roles_tuple = tuple(roles)
    n = len(roles_tuple)
    if n not in (2, 3) or any(role not in _ROLE_ORDER for role in roles_tuple):
        raise ValueError("Only two- or three-follower OODA role blocks are supported")
    if tuple(sorted(roles_tuple, key=_ROLE_ORDER.index)) != roles_tuple:
        raise ValueError("Roles must use canonical OODA order")
    if len(set(edges)) != len(edges) or any(
        type(i) is not int or type(j) is not int or i < 0 or j < 0 or i >= n or j >= n or i == j
        for i, j in edges
    ):
        raise ValueError("Invalid component edge encoding")
    if any(_ROLE_ORDER.index(roles_tuple[i]) > _ROLE_ORDER.index(roles_tuple[j]) for i, j in edges):
        raise ValueError("Component edge violates OODA role direction")
    undirected = [set() for _ in range(n)]
    for source, target in edges:
        undirected[source].add(target)
        undirected[target].add(source)
    reached = {0}
    pending = [0]
    while pending:
        current = pending.pop()
        for neighbour in undirected[current] - reached:
            reached.add(neighbour)
            pending.append(neighbour)
    if len(reached) != n:
        raise ValueError("Role component must be weakly connected")
    edge_tuple = tuple(sorted(edges))
    component_id = _component_identity(roles_tuple, edge_tuple)
    q = 3
    catalogue = universal_core_edges(q)
    position = {edge: index for index, edge in enumerate(catalogue)}
    core_edges = [(0, i) for i in range(1, q + 1)]
    core_edges.extend((i + 1, j + 1) for i, j in edge_tuple)
    code = 0
    for edge in core_edges:
        code |= 1 << position[edge]
    record, backend = evaluate_certified_or_strict(component_id, code, q)
    indegree = [0] * n
    for _, target in edge_tuple:
        indegree[target] += 1
    h = sum(value > 0 for value in indegree)
    # The padded node has a root edge that is a bridge; it contributes neither
    # to block edge count nor to block survival count.
    local_edge_count = n + len(edge_tuple)
    local_survive_count = record.survive_count
    expected_survivals = len(edge_tuple) + h
    if local_survive_count != expected_survivals:
        raise RuntimeError("Strict core certificate disagrees with the exact local R1 identity")
    payload = RoleComponent(
        component_id=component_id, roles=roles_tuple, edges=edge_tuple, node_count=n,
        extra_edge_count=len(edge_tuple), redundant_receivers=h,
        local_edge_count=local_edge_count, local_survive_count=local_survive_count,
        local_r1_numerator=expected_survivals,
        certificate_follower_count=q,
        certificate_settling_time=record.settling_time,
        certificate_energy=record.energy,
        certificate_backend=backend,
    )
    return payload


def component_from_payload(record: Mapping[str, object]) -> RoleComponent:
    """Load a manifest-bound certificate record with inexpensive integrity checks.

    The bank builder performs the strict numeric evaluation. This loader checks
    content identity, exact local R1 arithmetic and certificate scope so a
    long-lived generator can reuse that work without re-evaluating every block
    on each query. The bank artifact and its builder/module hashes must be
    verified by the caller before using this function.
    """
    roles = tuple(str(role) for role in record["roles"])
    edges = tuple(tuple(int(value) for value in edge) for edge in record["edges"])
    # Recompute cheap graph facts and identity, but reuse manifest-bound T/J.
    n = len(roles)
    if n not in (2, 3) or tuple(sorted(roles, key=_ROLE_ORDER.index)) != roles:
        raise ValueError("Stored component roles are invalid")
    if _component_identity(roles, edges) != str(record["component_id"]):
        raise ValueError("Stored component identity does not match roles/edges/version")
    indegree = [0] * n
    for source, target in edges:
        if source < 0 or target < 0 or source >= n or target >= n or source == target:
            raise ValueError("Stored component edge is out of range")
        if _ROLE_ORDER.index(roles[source]) > _ROLE_ORDER.index(roles[target]):
            raise ValueError("Stored component edge violates role direction")
        indegree[target] += 1
    undirected = [set() for _ in range(n)]
    for source, target in edges:
        undirected[source].add(target)
        undirected[target].add(source)
    reached = {0}
    pending = [0]
    while pending:
        current = pending.pop()
        for neighbour in undirected[current] - reached:
            reached.add(neighbour)
            pending.append(neighbour)
    if len(reached) != n:
        raise ValueError("Stored role component is not weakly connected")
    h = sum(value > 0 for value in indegree)
    edge_count = n + len(edges)
    survive = len(edges) + h
    if (int(record["node_count"]) != n or int(record["extra_edge_count"]) != len(edges)
            or int(record["redundant_receivers"]) != h or int(record["local_edge_count"]) != edge_count
            or int(record["local_survive_count"]) != survive or int(record["local_r1_numerator"]) != survive
            or int(record["certificate_follower_count"]) != 3):
        raise ValueError("Stored component certificate arithmetic is inconsistent")
    settling = float(record["certificate_settling_time"])
    energy = float(record["certificate_energy"])
    if not (settling >= log(50.0) - 1e-8 and energy >= 0.5 - 1e-8):
        raise ValueError("Stored component metrics violate the root-star lower bounds")
    backend = str(record["certificate_backend"])
    if backend not in {"frozen_numeric", "balanced-root-star-exact-certificate-1.0.0"}:
        raise ValueError("Stored component evaluator backend is unknown")
    return RoleComponent(str(record["component_id"]), roles, edges, n, len(edges), h,
                         edge_count, survive, survive, 3, settling, energy, backend)


def build_component_bank(
    rows: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Aggregate deterministic role blocks with source and label provenance."""
    groups: dict[tuple[tuple[str, ...], tuple[tuple[int, int], ...]], dict[str, object]] = {}
    for row in rows:
        config = OODAConfiguration(*(int(value) for value in str(row["configuration_tuple"]).split(",")))
        edges_value = row["canonical_edges_json"]
        edges = json.loads(edges_value) if isinstance(edges_value, str) else edges_value
        topo_id = str(row["topology_id"])
        node_count = int(row["node_count"])
        label = str(row.get("quality_layer", "unknown"))
        for key in extract_role_components(config, tuple(tuple(edge) for edge in edges)):
            item = groups.setdefault(key, {"source_ids": set(), "source_node_counts": set(),
                                           "quality_layer_counts": defaultdict(int),
                                           "high_quality_occurrences": 0})
            item["source_ids"].add(topo_id)
            item["source_node_counts"].add(node_count)
            item["quality_layer_counts"][label] += 1
            if bool(row.get("is_high_quality_target", False)):
                item["high_quality_occurrences"] += 1
    output = []
    for (roles, edges), provenance in sorted(groups.items()):
        component = certify_role_component(roles, edges)
        result = component.to_payload()
        result["source_graph_count"] = len(provenance["source_ids"])
        result["source_graph_ids"] = sorted(provenance["source_ids"])
        result["source_node_counts"] = sorted(provenance["source_node_counts"])
        result["quality_layer_occurrences"] = dict(sorted(provenance["quality_layer_counts"].items()))
        result["high_quality_source_occurrences"] = provenance["high_quality_occurrences"]
        result["provenance_semantics"] = "source occurrence only; source quality label is not a component quality claim"
        output.append(result)
    return output


def assemble_role_components(
    condition: GenerationCondition,
    components: Sequence[RoleComponent | Mapping[str, object]],
    *,
    count: int = 32,
    seed: int = 0,
    task_profile: TaskProfile | None = None,
    composition_limit: int = 2048,
) -> ComponentAssemblyPool:
    """Assemble root-broadcast graphs from role-compatible certified blocks.

    This bounded prototype searches multisets of 2/3-follower blocks, fills
    unused followers as isolated root-fed singletons, and enforces exact role
    capacities and edge budget. Direct-sum certificate metrics provide a
    target-free ranking; whole-graph strict evaluation remains mandatory.
    """
    if (type(count) is not int or not 1 <= count <= 256 or type(seed) is not int or seed < 0
            or type(composition_limit) is not int or not count <= composition_limit <= 10000):
        raise ValueError("Invalid count, seed or composition search limit")
    profile = task_profile or TaskProfile()
    if not isinstance(profile, TaskProfile):
        raise ValueError("task_profile must be a TaskProfile")
    root = condition.configuration.root_node
    slots = {role: list(condition.configuration.nodes_by_layer[role]) for role in _ROLE_ORDER}
    slots["OBS"].remove(root)
    capacity = {role: len(nodes) for role, nodes in slots.items()}
    target_extra = condition.edge_budget - (condition.node_count - 1)
    if target_extra < 0:
        return ComponentAssemblyPool((), (), 0, (), (), "edge_budget_below_root_reachability_floor")

    parsed = []
    for item in components:
        if isinstance(item, RoleComponent):
            certified = component_from_payload(item.to_payload())
            roles, edges, component_id = certified.roles, certified.edges, certified.component_id
        else:
            roles = tuple(str(role) for role in item["roles"])
            edges = tuple(tuple(edge) for edge in item["edges"])
            component_id = str(item.get("component_id") or hashlib.sha256(
                json.dumps({"roles": roles, "edges": edges}, separators=(",", ":")).encode("ascii")
            ).hexdigest())
            certified = certify_role_component(roles, edges)
            if component_id != certified.component_id:
                raise ValueError("Component identity does not match its certified role/edge pattern")
        use = {role: roles.count(role) for role in _ROLE_ORDER}
        if any(use[role] > capacity[role] for role in _ROLE_ORDER):
            continue
        parsed.append((certified.component_id, roles, certified.edges, certified.extra_edge_count, use,
                       certified.redundant_receivers, certified.certificate_settling_time,
                       certified.certificate_energy))
    parsed.sort(key=lambda item: item[0])
    # Canonical component IDs make repeated entries harmless.
    unique = {item[0]: item for item in parsed}
    parsed = [unique[key] for key in sorted(unique)]
    candidates: dict[str, GeneratedStructure] = {}
    metrics: dict[str, dict[str, object]] = {}
    compositions = 0
    selected_ids: set[str] = set()
    chosen: list[tuple[str, tuple[str, ...], tuple[tuple[int, int], ...], int, dict[str, int]]] = []
    stop = False

    def materialize() -> None:
        nonlocal compositions
        compositions += 1
        available = {role: list(nodes) for role, nodes in slots.items()}
        edges: list[tuple[str, str]] = [(root, node) for role in _ROLE_ORDER for node in available[role]]
        attempt_parts = []
        for component_id, roles, block_edges, _, _, _, _, _ in chosen:
            mapped: list[str] = []
            for role in roles:
                if not available[role]:
                    raise RuntimeError("Role capacity changed while materializing an assembly")
                mapped.append(available[role].pop(0))
            edges.extend((mapped[source], mapped[target]) for source, target in block_edges)
            selected_ids.add(component_id)
            attempt_parts.append(component_id)
        item = _structure(condition, edges, method="certified_role_component_assembly",
                          seed=seed, attempt=int.from_bytes(_key(seed, tuple(attempt_parts))[:4], "big"))
        candidates.setdefault(item.topology_id, item)
        extra_count = sum(block[3] for block in chosen)
        redundant_receivers = sum(block[5] for block in chosen)
        predicted = {
            "topology_id": item.topology_id,
            "survive_count": extra_count + redundant_receivers,
            "edge_count": condition.edge_budget,
            "R1": (extra_count + redundant_receivers) / condition.edge_budget,
            "T_0.02_math": max([log(50.0), *(block[6] for block in chosen)]),
            "J_wc": max([0.5, *(block[7] for block in chosen)]),
            "component_ids": list(attempt_parts),
            "prediction_semantics": "exact direct-sum reconstruction from independently strictly certified blocks; whole-graph common strict gate still required",
        }
        constraints = profile.constraints
        predicted["task_feasible_by_certificate"] = bool(
            (constraints.minimum_r1 is None or
             Fraction(predicted["survive_count"], condition.edge_budget) >= constraints.minimum_r1)
            and (constraints.maximum_settling_time is None or
                 predicted["T_0.02_math"] <= constraints.maximum_settling_time)
            and (constraints.maximum_error_energy is None or predicted["J_wc"] <= constraints.maximum_error_energy)
            and (constraints.maximum_edge_count is None or condition.edge_budget <= constraints.maximum_edge_count)
        )
        metrics[item.topology_id] = predicted

    def search(start: int, used: dict[str, int], extra: int) -> None:
        nonlocal stop
        if stop:
            return
        if compositions >= composition_limit:
            stop = True
            return
        if extra == target_extra and all(used[role] == capacity[role] for role in _ROLE_ORDER):
            materialize()
            if compositions >= composition_limit:
                stop = True
            return
        if extra > target_extra:
            return
        if sum(used.values()) == sum(capacity.values()):
            return
        for index in range(start, len(parsed)):
            component_id, roles, block_edges, edge_count, use, _, _, _ = parsed[index]
            new_extra = extra + edge_count
            if new_extra > target_extra:
                continue
            if any(used[role] + use[role] > capacity[role] for role in _ROLE_ORDER):
                continue
            chosen.append(parsed[index])
            for role in _ROLE_ORDER:
                used[role] += use[role]
            search(index, used, new_extra)
            for role in _ROLE_ORDER:
                used[role] -= use[role]
            chosen.pop()
            if stop:
                return
        # Once no more blocks are selected, remaining nodes are singleton
        # identity blocks. They can only complete a zero-extra budget remainder.
        if extra == target_extra:
            materialize()
            if compositions >= composition_limit:
                stop = True

    search(0, {role: 0 for role in _ROLE_ORDER}, 0)
    metric_rows = list(metrics.values())

    def task_key(row: dict[str, object]) -> tuple:
        feasible = bool(row["task_feasible_by_certificate"])
        r1, settling, energy = float(row["R1"]), float(row["T_0.02_math"]), float(row["J_wc"])
        tie = (_key(seed, row["topology_id"]), str(row["topology_id"]))
        if profile.preset is TaskPreset.BALANCED:
            raw = [(1.0 - float(item["R1"]), float(item["T_0.02_math"]), float(item["J_wc"]))
                   for item in metric_rows]
            columns = tuple(zip(*raw, strict=True)) if raw else ((0.0,), (0.0,), (0.0,))
            current = (1.0-r1, settling, energy)
            regret = tuple((value-min(column))/(max(column)-min(column)
                                                if max(column)>min(column) else 1.0)
                           for value, column in zip(current, columns, strict=True))
            return (not feasible, max(regret), *regret, *tie)
        objectives = {
            TaskPreset.HIGH_ROBUSTNESS: (-r1, settling, energy),
            TaskPreset.FAST_SETTLING: (settling, -r1, energy),
            TaskPreset.LOW_ENERGY: (energy, -r1, settling),
            TaskPreset.LOW_COST: (condition.edge_budget, -r1, settling, energy),
        }
        return (not feasible, *objectives[profile.preset], *tie)

    ranking = tuple(row["topology_id"] for row in sorted(metric_rows, key=task_key)[:count])
    state = ("composition_search_limit_reached" if stop else
             ("assembled" if ranking else "no_exact_role_edge_budget_composition"))
    return ComponentAssemblyPool(tuple(candidates[identity] for identity in ranking), ranking,
                                 compositions, tuple(sorted(selected_ids)),
                                 tuple(metrics[identity] for identity in ranking), state)


__all__ = ["VERSION", "RoleComponent", "ComponentAssemblyPool", "extract_role_components",
           "certify_role_component", "build_component_bank", "assemble_role_components"]
