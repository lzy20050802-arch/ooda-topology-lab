"""Bounded exact-budget composition of independently certified role blocks."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import log
from typing import Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.four_role_block import FourRoleBlock
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskPreset, TaskProfile
from ooda_topology.cross_scale.role_component_bank import RoleComponent
from ooda_topology.cross_scale.simple_constructive import _key, _structure

ROLES = ("OBS", "ORI", "DEC", "ACT")


@dataclass(frozen=True, slots=True)
class MixedBlockPool:
    candidates: tuple[GeneratedStructure, ...]
    predicted_metrics: tuple[dict[str, object], ...]
    examined_pairs: int
    compatible_pairs: int
    certificate_feasible_pairs: int
    status: str


def assemble_four_plus_small(
    condition: GenerationCondition,
    four_blocks: Sequence[FourRoleBlock],
    small_blocks: Sequence[RoleComponent],
    *,
    count: int,
    seed: int,
    task_profile: TaskProfile | None = None,
    pair_limit: int = 50000,
) -> MixedBlockPool:
    """Choose one 4-follower plus one 2/3-follower block under exact m.

    At most ``pair_limit`` eligible edge-budget pairs are inspected. For this
    early prototype, no other block combinations or relabeling orbits are
    searched. Every returned graph remains subject to the common strict gate.
    """
    if (type(count) is not int or not 1 <= count <= 256 or type(seed) is not int or seed < 0
            or type(pair_limit) is not int or not count <= pair_limit <= 100000):
        raise ValueError("Invalid mixed-block count, seed, or pair limit")
    profile = task_profile or TaskProfile()
    if not isinstance(profile, TaskProfile):
        raise ValueError("task_profile must be a TaskProfile")
    root = condition.configuration.root_node
    slots = {role: list(condition.configuration.nodes_by_layer[role]) for role in ROLES}
    slots["OBS"].remove(root)
    capacity = {role: len(slots[role]) for role in ROLES}
    target_extra = condition.edge_budget - (condition.node_count - 1)
    four = sorted(four_blocks, key=lambda item: item.block_id)
    small = sorted(small_blocks, key=lambda item: item.component_id)
    candidates: dict[str, GeneratedStructure] = {}
    metrics: dict[str, dict[str, object]] = {}
    examined = compatible = feasible_pairs = 0
    stop = False
    for large in four:
        if stop:
            break
        need = target_extra - large.extra_edge_count
        if need < 1:
            continue
        for little in small:
            if little.extra_edge_count != need:
                continue
            if examined >= pair_limit:
                stop = True
                break
            examined += 1
            if any(large.roles.count(role) + little.roles.count(role) > capacity[role]
                   for role in ROLES):
                continue
            compatible += 1
            survive = large.survive_count + little.local_survive_count
            settling = max(log(50.0), large.settling_time, little.certificate_settling_time)
            energy = max(0.5, large.error_energy, little.certificate_energy)
            constraints = profile.constraints
            feasible = (
                (constraints.minimum_r1 is None or
                 Fraction(survive, condition.edge_budget) >= constraints.minimum_r1)
                and (constraints.maximum_settling_time is None or
                     settling <= constraints.maximum_settling_time)
                and (constraints.maximum_error_energy is None or
                     energy <= constraints.maximum_error_energy)
                and (constraints.maximum_edge_count is None or
                     condition.edge_budget <= constraints.maximum_edge_count)
            )
            feasible_pairs += bool(feasible)
            available = {role: list(nodes) for role, nodes in slots.items()}
            mapped_four = tuple(available[role].pop(0) for role in large.roles)
            mapped_small = tuple(available[role].pop(0) for role in little.roles)
            edges = [(root, node) for role in ROLES for node in slots[role]]
            edges.extend((mapped_four[i], mapped_four[j]) for i, j in large.edges)
            edges.extend((mapped_small[i], mapped_small[j]) for i, j in little.edges)
            item = _structure(condition, edges, method="certified_mixed_role_blocks",
                              seed=seed, attempt=int.from_bytes(
                                  _key(seed, (large.block_id, little.component_id))[:4], "big"))
            candidates.setdefault(item.topology_id, item)
            metrics[item.topology_id] = {
                "topology_id": item.topology_id,
                "four_block_id": large.block_id, "small_block_id": little.component_id,
                "edge_count": condition.edge_budget, "survive_count": survive,
                "R1": survive / condition.edge_budget,
                "T_0.02_math": settling, "J_wc": energy,
                "task_feasible_by_certificate": bool(feasible),
                "semantics": "exact two-block direct-sum; whole graph must pass common strict gate",
            }
    objective_rows = [(1.0 - float(row["R1"]), float(row["T_0.02_math"]), float(row["J_wc"]))
                      for row in metrics.values()]
    columns = tuple(zip(*objective_rows, strict=True)) if objective_rows else ((0.0,),) * 3

    def key(row: dict[str, object]) -> tuple:
        r1, settling, energy = row["R1"], row["T_0.02_math"], row["J_wc"]
        if profile.preset is TaskPreset.HIGH_ROBUSTNESS:
            objectives = (-r1, settling, energy)
        elif profile.preset is TaskPreset.LOW_ENERGY:
            objectives = (energy, -r1, settling)
        elif profile.preset is TaskPreset.BALANCED:
            current = (1-r1, settling, energy)
            regrets = tuple(((value-min(column))/(max(column)-min(column))
                             if max(column)>min(column) else 0.0)
                            for value, column in zip(current, columns, strict=True))
            objectives = (max(regrets), *regrets)
        else:
            objectives = (settling, -r1, energy)
        return (not row["task_feasible_by_certificate"], *objectives,
                _key(seed, row["topology_id"]), row["topology_id"])

    selected = sorted(metrics.values(), key=key)[:count]
    if stop:
        status = "pair_search_limit_reached"
    elif selected:
        status = "assembled"
    else:
        status = "no_exact_pair_composition"
    return MixedBlockPool(tuple(candidates[row["topology_id"]] for row in selected),
                          tuple(selected), examined, compatible, feasible_pairs, status)


__all__ = ["MixedBlockPool", "assemble_four_plus_small"]


@dataclass(frozen=True, slots=True)
class GeneralMixedPool:
    candidates: tuple[GeneratedStructure, ...]
    predicted_metrics: tuple[dict[str, object], ...]
    eligible_block_types: int
    visited_search_nodes: int
    completed_compositions: int
    status: str


def assemble_mixed_blocks(
    condition: GenerationCondition,
    four_blocks: Sequence[FourRoleBlock],
    small_blocks: Sequence[RoleComponent],
    *,
    count: int,
    seed: int,
    task_profile: TaskProfile | None = None,
    composition_limit: int = 4096,
    search_node_limit: int = 100000,
) -> GeneralMixedPool:
    """Bounded deterministic multiset search over certified 2/3/4 blocks.

    Hard T/J constraints safely prune any block whose independent strict
    certificate already fails. The search is not complete when either bound
    is reached. Results are target-free predictions until the whole-graph
    common strict evaluator confirms them.
    """
    if (type(count) is not int or not 1 <= count <= 256 or type(seed) is not int or seed < 0
            or type(composition_limit) is not int or not count <= composition_limit <= 100000
            or type(search_node_limit) is not int or search_node_limit < composition_limit):
        raise ValueError("Invalid mixed-block search budget or seed")
    profile = task_profile or TaskProfile()
    if not isinstance(profile, TaskProfile):
        raise ValueError("task_profile must be a TaskProfile")
    root = condition.configuration.root_node
    slots = {role: list(condition.configuration.nodes_by_layer[role]) for role in ROLES}
    slots["OBS"].remove(root)
    capacity = {role: len(slots[role]) for role in ROLES}
    target_extra = condition.edge_budget - (condition.node_count - 1)
    if target_extra < 1:
        return GeneralMixedPool((), (), 0, 0, 0, "no_positive_extra_edge_budget")

    # Compact tuple: identity, roles, edges, k, h+k, T, J, role capacity.
    blocks = []
    for item in four_blocks:
        blocks.append((item.block_id, item.roles, item.edges, item.extra_edge_count,
                       item.survive_count, item.settling_time, item.error_energy))
    for item in small_blocks:
        blocks.append((item.component_id, item.roles, item.edges, item.extra_edge_count,
                       item.local_survive_count, item.certificate_settling_time,
                       item.certificate_energy))
    constraints = profile.constraints
    blocks = [item for item in blocks
              if item[3] <= target_extra
              and (constraints.maximum_settling_time is None or item[5] <= constraints.maximum_settling_time)
              and (constraints.maximum_error_energy is None or item[6] <= constraints.maximum_error_energy)
              and all(item[1].count(role) <= capacity[role] for role in ROLES)]
    blocks.sort(key=lambda item: (item[5], item[6], -item[4]/item[3], item[0]))
    candidates: dict[str, GeneratedStructure] = {}
    metrics: dict[str, dict[str, object]] = {}
    chosen: list[tuple] = []
    used = {role: 0 for role in ROLES}
    visited = completed = 0
    stopped: str | None = None

    def materialize(survive: int, settling: float, energy: float) -> None:
        nonlocal completed
        completed += 1
        if (constraints.minimum_r1 is not None
                and Fraction(survive, condition.edge_budget) < constraints.minimum_r1):
            return
        if (constraints.maximum_edge_count is not None
                and condition.edge_budget > constraints.maximum_edge_count):
            return
        available = {role: list(nodes) for role, nodes in slots.items()}
        edges = [(root, node) for role in ROLES for node in slots[role]]
        ids = []
        for block_id, roles, block_edges, *_ in chosen:
            mapped = tuple(available[role].pop(0) for role in roles)
            edges.extend((mapped[i], mapped[j]) for i, j in block_edges)
            ids.append(block_id)
        item = _structure(condition, edges, method="certified_mixed_multiblock",
                          seed=seed, attempt=int.from_bytes(_key(seed, tuple(ids))[:4], "big"))
        candidates.setdefault(item.topology_id, item)
        metrics[item.topology_id] = {
            "topology_id": item.topology_id, "block_ids": ids,
            "edge_count": condition.edge_budget, "survive_count": survive,
            "R1": survive / condition.edge_budget,
            "T_0.02_math": settling, "J_wc": energy,
            "task_feasible_by_certificate": True,
            "semantics": "exact certified direct-sum prediction; whole graph requires common strict gate",
        }

    def search(start: int, extra: int, survive: int, settling: float, energy: float) -> None:
        nonlocal visited, stopped
        if stopped is not None:
            return
        visited += 1
        if visited > search_node_limit:
            stopped = "search_node_limit_reached"
            return
        if extra == target_extra:
            materialize(survive, settling, energy)
            if completed >= composition_limit:
                stopped = "composition_limit_reached"
            return
        if (constraints.minimum_r1 is not None
                and Fraction(survive + 2 * (target_extra - extra), condition.edge_budget)
                < constraints.minimum_r1):
            return
        for index in range(start, len(blocks)):
            block = blocks[index]
            if extra + block[3] > target_extra:
                continue
            if any(used[role] + block[1].count(role) > capacity[role] for role in ROLES):
                continue
            chosen.append(block)
            for role in ROLES:
                used[role] += block[1].count(role)
            search(index, extra + block[3], survive + block[4],
                   max(settling, block[5]), max(energy, block[6]))
            for role in ROLES:
                used[role] -= block[1].count(role)
            chosen.pop()
            if stopped is not None:
                return

    search(0, 0, 0, log(50.0), 0.5)
    objective_rows = [(1.0 - float(row["R1"]), float(row["T_0.02_math"]), float(row["J_wc"]))
                      for row in metrics.values()]
    columns = tuple(zip(*objective_rows, strict=True)) if objective_rows else ((0.0,),) * 3

    def key(row: dict[str, object]) -> tuple:
        r1, settling, energy = row["R1"], row["T_0.02_math"], row["J_wc"]
        if profile.preset is TaskPreset.HIGH_ROBUSTNESS:
            objectives = (-r1, settling, energy)
        elif profile.preset is TaskPreset.LOW_ENERGY:
            objectives = (energy, -r1, settling)
        elif profile.preset is TaskPreset.BALANCED:
            current = (1-r1, settling, energy)
            regrets = tuple(((value-min(column))/(max(column)-min(column))
                             if max(column)>min(column) else 0.0)
                            for value, column in zip(current, columns, strict=True))
            objectives = (max(regrets), *regrets)
        else:
            objectives = (settling, -r1, energy)
        return (*objectives, _key(seed, row["topology_id"]), row["topology_id"])

    selected = sorted(metrics.values(), key=key)[:count]
    status = stopped or ("assembled" if selected else "no_certified_exact_composition_found")
    return GeneralMixedPool(tuple(candidates[row["topology_id"]] for row in selected),
                            tuple(selected), len(blocks), visited, completed, status)


__all__.extend(["GeneralMixedPool", "assemble_mixed_blocks"])
