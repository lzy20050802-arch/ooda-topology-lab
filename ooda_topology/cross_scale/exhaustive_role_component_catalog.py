"""Exhaust all legal weakly connected OODA-colored blocks of size two/three.

This is a data-free local-structure baseline for ablations against archived
small-topology component banks. It is not an enumeration of full topologies.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement

from ooda_topology.cross_scale.role_component_bank import (
    RoleComponent,
    certify_role_component,
)

ROLE_ORDER = ("OBS", "ORI", "DEC", "ACT")
_ROLE_INDEX = {role: index for index, role in enumerate(ROLE_ORDER)}


def _is_weakly_connected(
    node_count: int, edges: tuple[tuple[int, int], ...]
) -> bool:
    adjacency = [set() for _ in range(node_count)]
    for source, target in edges:
        adjacency[source].add(target)
        adjacency[target].add(source)
    reached = {0}
    pending = [0]
    while pending:
        node = pending.pop()
        for neighbor in adjacency[node] - reached:
            reached.add(neighbor)
            pending.append(neighbor)
    return len(reached) == node_count


@lru_cache(maxsize=1)
def build_exhaustive_role_component_catalog() -> tuple[RoleComponent, ...]:
    """Return every legal canonical role-colored connected block of size 2/3.

    Node roles use canonical OODA order. Directed arcs are allowed only within
    one role layer or forward across layers. Every nonempty arc subset is
    checked; only weakly connected blocks are retained and locally certified.
    No topology-library rows, quality labels, or trained models are read.
    """
    catalog: dict[str, RoleComponent] = {}
    for node_count in (2, 3):
        for roles in combinations_with_replacement(ROLE_ORDER, node_count):
            allowed_arcs = tuple(
                (source, target)
                for source in range(node_count)
                for target in range(node_count)
                if source != target
                and _ROLE_INDEX[roles[source]] <= _ROLE_INDEX[roles[target]]
            )
            for mask in range(1, 1 << len(allowed_arcs)):
                edges = tuple(
                    edge for index, edge in enumerate(allowed_arcs)
                    if mask & (1 << index)
                )
                if not _is_weakly_connected(node_count, edges):
                    continue
                component = certify_role_component(roles, edges)
                if component.component_id in catalog:
                    raise RuntimeError("Exhaustive role catalog generated a duplicate identity")
                catalog[component.component_id] = component
    return tuple(catalog[key] for key in sorted(catalog))


__all__ = ["ROLE_ORDER", "build_exhaustive_role_component_catalog"]
