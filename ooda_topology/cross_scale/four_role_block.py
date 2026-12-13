"""Strictly certified four-follower role blocks from small exact graphs."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from math import isfinite, log
from typing import Iterable, Mapping, Sequence

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.constructive_certificate import evaluate_certified_or_strict
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskPreset, TaskProfile
from ooda_topology.cross_scale.role_component_bank import extract_role_components
from ooda_topology.cross_scale.simple_constructive import _key, _structure
from ooda_topology.search.performance_core_factorization import universal_core_edges

VERSION = "role-coloured-four-block-0.1.0"
ROLES = ("OBS", "ORI", "DEC", "ACT")


@dataclass(frozen=True, slots=True)
class FourRoleBlock:
    block_id: str
    roles: tuple[str, str, str, str]
    edges: tuple[tuple[int, int], ...]
    extra_edge_count: int
    redundant_receivers: int
    survive_count: int
    settling_time: float
    error_energy: float
    backend: str

    def to_payload(self) -> dict[str, object]:
        return {
            "block_id": self.block_id, "roles": list(self.roles),
            "edges": [list(edge) for edge in self.edges],
            "extra_edge_count": self.extra_edge_count,
            "redundant_receivers": self.redundant_receivers,
            "survive_count": self.survive_count,
            "settling_time": self.settling_time,
            "error_energy": self.error_energy,
            "backend": self.backend,
            "certificate_follower_count": 4,
        }


@dataclass(frozen=True, slots=True)
class FourBlockPool:
    candidates: tuple[GeneratedStructure, ...]
    predicted_metrics: tuple[dict[str, object], ...]
    compatible_block_count: int
    status: str


def _identity(roles: Sequence[str], edges: Sequence[tuple[int, int]]) -> str:
    encoded = json.dumps({"version": VERSION, "roles": list(roles), "edges": [list(e) for e in edges]},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _facts(roles: Sequence[str], edges: Sequence[tuple[int, int]]) -> tuple[tuple, tuple, int]:
    roles = tuple(roles)
    edges = tuple(sorted(edges))
    if len(roles) != 4 or tuple(sorted(roles, key=ROLES.index)) != roles:
        raise ValueError("Four-block roles must be four canonical OODA roles")
    if len(edges) < 3 or len(set(edges)) != len(edges):
        raise ValueError("Four-block edges must be distinct and connected")
    indegree = [0] * 4
    neighbours = [set() for _ in range(4)]
    for source, target in edges:
        if (type(source) is not int or type(target) is not int or source == target
                or not 0 <= source < 4 or not 0 <= target < 4
                or ROLES.index(roles[source]) > ROLES.index(roles[target])):
            raise ValueError("Invalid four-block edge or OODA direction")
        indegree[target] += 1
        neighbours[source].add(target)
        neighbours[target].add(source)
    reached, pending = {0}, [0]
    while pending:
        node = pending.pop()
        for other in neighbours[node] - reached:
            reached.add(other)
            pending.append(other)
    if len(reached) != 4:
        raise ValueError("Four-block follower subgraph must be weakly connected")
    return roles, edges, sum(value > 0 for value in indegree)


def certify_four_role_block(roles: Sequence[str], edges: Sequence[tuple[int, int]]) -> FourRoleBlock:
    """Evaluate the independent root-star block with the common strict core."""
    roles, edges, redundant = _facts(roles, edges)
    block_id = _identity(roles, edges)
    catalogue = universal_core_edges(4)
    position = {edge: index for index, edge in enumerate(catalogue)}
    code = 0
    for edge in [*((0, node) for node in range(1, 5)),
                 *((source + 1, target + 1) for source, target in edges)]:
        code |= 1 << position[edge]
    strict, backend = evaluate_certified_or_strict(block_id, code, 4)
    survive = len(edges) + redundant
    if strict.edge_count != 4 + len(edges) or strict.survive_count != survive:
        raise RuntimeError("Strict four-block result disagrees with structural survival identity")
    return FourRoleBlock(block_id, roles, edges, len(edges), redundant, survive,
                         strict.settling_time, strict.energy, backend)


def four_block_from_payload(record: Mapping[str, object]) -> FourRoleBlock:
    """Reuse a manifest-bound certificate after cheap structure checks."""
    roles, edges, redundant = _facts(
        tuple(str(value) for value in record["roles"]),
        tuple(tuple(edge) for edge in record["edges"]),
    )
    if (_identity(roles, edges) != record["block_id"]
            or int(record["extra_edge_count"]) != len(edges)
            or int(record["redundant_receivers"]) != redundant
            or int(record["survive_count"]) != len(edges) + redundant
            or int(record["certificate_follower_count"]) != 4):
        raise ValueError("Four-block manifest-bound arithmetic/identity mismatch")
    settling = float(record["settling_time"])
    energy = float(record["error_energy"])
    if (not isfinite(settling) or not isfinite(energy)
            or settling < log(50) - 1e-8 or energy < 0.5 - 1e-8):
        raise ValueError("Four-block certificate metrics violate finite lower bounds")
    backend = str(record["backend"])
    if backend not in {"frozen_numeric", "balanced-root-star-exact-certificate-1.0.0"}:
        raise ValueError("Unknown strict certificate backend")
    return FourRoleBlock(str(record["block_id"]), roles, edges, len(edges), redundant,
                         len(edges) + redundant, settling, energy, backend)


def build_four_block_bank(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Deduplicate 4-blocks while retaining source graph provenance."""
    groups: dict[tuple, dict[str, object]] = {}
    for row in rows:
        node_count = int(row["node_count"])
        if node_count not in (4, 5, 6):
            continue
        config = OODAConfiguration(*(int(value) for value in str(row["configuration_tuple"]).split(",")))
        encoded = row["canonical_edges_json"]
        edges = json.loads(encoded) if isinstance(encoded, str) else encoded
        try:
            blocks = extract_role_components(config, tuple(tuple(edge) for edge in edges),
                                             allowed_sizes=(4,))
        except ValueError:
            continue
        for roles, block_edges in blocks:
            item = groups.setdefault((roles, block_edges), {
                "source_ids": set(), "source_node_counts": set(),
                "quality_layer_counts": defaultdict(int),
            })
            item["source_ids"].add(str(row["topology_id"]))
            item["source_node_counts"].add(node_count)
            item["quality_layer_counts"][str(row.get("quality_layer", "unknown"))] += 1
    output = []
    for (roles, edges), source in sorted(groups.items()):
        item = certify_four_role_block(roles, edges).to_payload()
        item["source_graph_count"] = len(source["source_ids"])
        item["source_graph_ids"] = sorted(source["source_ids"])
        item["source_node_counts"] = sorted(source["source_node_counts"])
        item["quality_layer_occurrences"] = dict(sorted(source["quality_layer_counts"].items()))
        item["source_label_semantics"] = "provenance only; not a causal component quality claim"
        output.append(item)
    return output


def assemble_one_four_block(
    condition: GenerationCondition,
    blocks: Sequence[FourRoleBlock | Mapping[str, object]],
    *,
    count: int,
    seed: int,
    task_profile: TaskProfile | None = None,
) -> FourBlockPool:
    """Create root-broadcast graphs with one certified 4-block and singletons."""
    if type(count) is not int or not 1 <= count <= 256 or type(seed) is not int or seed < 0:
        raise ValueError("Invalid four-block pool count or seed")
    profile = task_profile or TaskProfile()
    if not isinstance(profile, TaskProfile):
        raise ValueError("task_profile must be a TaskProfile")
    root = condition.configuration.root_node
    slots = {role: list(condition.configuration.nodes_by_layer[role]) for role in ROLES}
    slots["OBS"].remove(root)
    extra = condition.edge_budget - (condition.node_count - 1)
    candidates: dict[str, GeneratedStructure] = {}
    predictions: dict[str, dict[str, object]] = {}
    compatible = 0
    for payload in blocks:
        block = payload if isinstance(payload, FourRoleBlock) else four_block_from_payload(payload)
        if block.extra_edge_count != extra or any(block.roles.count(role) > len(slots[role]) for role in ROLES):
            continue
        compatible += 1
        available = {role: list(nodes) for role, nodes in slots.items()}
        mapped = tuple(available[role].pop(0) for role in block.roles)
        edges = [(root, node) for role in ROLES for node in slots[role]]
        edges.extend((mapped[source], mapped[target]) for source, target in block.edges)
        item = _structure(condition, edges, method="certified_four_role_block",
                          seed=seed, attempt=int.from_bytes(_key(seed, block.block_id)[:4], "big"))
        candidates.setdefault(item.topology_id, item)
        r1 = block.survive_count / condition.edge_budget
        constraints = profile.constraints
        feasible = (
            (constraints.minimum_r1 is None or
             Fraction(block.survive_count, condition.edge_budget) >= constraints.minimum_r1)
            and (constraints.maximum_settling_time is None or
                 block.settling_time <= constraints.maximum_settling_time)
            and (constraints.maximum_error_energy is None or
                 block.error_energy <= constraints.maximum_error_energy)
            and (constraints.maximum_edge_count is None or
                 condition.edge_budget <= constraints.maximum_edge_count)
        )
        predictions[item.topology_id] = {
            "topology_id": item.topology_id, "block_id": block.block_id,
            "edge_count": condition.edge_budget, "survive_count": block.survive_count,
            "R1": r1, "T_0.02_math": block.settling_time, "J_wc": block.error_energy,
            "task_feasible_by_certificate": bool(feasible),
            "semantics": "exact one-block direct-sum; common whole-graph strict verification still required",
        }

    objective_rows = [(1.0 - float(item["R1"]), float(item["T_0.02_math"]), float(item["J_wc"]))
                      for item in predictions.values()]
    columns = tuple(zip(*objective_rows, strict=True)) if objective_rows else ((0.0,),) * 3

    def key(row: dict[str, object]) -> tuple:
        r1, settling, energy = row["R1"], row["T_0.02_math"], row["J_wc"]
        if profile.preset is TaskPreset.HIGH_ROBUSTNESS:
            objectives = (-r1, settling, energy)
        elif profile.preset is TaskPreset.LOW_ENERGY:
            objectives = (energy, -r1, settling)
        elif profile.preset is TaskPreset.BALANCED:
            current = (1.0-r1, settling, energy)
            regrets = tuple(((value-min(column))/(max(column)-min(column))
                             if max(column)>min(column) else 0.0)
                            for value, column in zip(current, columns, strict=True))
            objectives = (max(regrets), *regrets)
        else:
            objectives = (settling, -r1, energy)
        return (not row["task_feasible_by_certificate"], *objectives,
                _key(seed, row["topology_id"]), row["topology_id"])

    ranked = sorted(predictions.values(), key=key)[:count]
    status = "assembled" if ranked else "no_exact_single_block_composition"
    return FourBlockPool(tuple(candidates[row["topology_id"]] for row in ranked),
                         tuple(ranked), compatible, status)


__all__ = ["VERSION", "FourRoleBlock", "FourBlockPool", "certify_four_role_block",
           "four_block_from_payload", "build_four_block_bank", "assemble_one_four_block"]
