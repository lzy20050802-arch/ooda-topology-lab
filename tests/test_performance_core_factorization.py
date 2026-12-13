from __future__ import annotations

import itertools

import pytest

from ooda_topology.core import OODAConfiguration
from ooda_topology.search.performance_core_factorization import (
    admissible_configuration_tuples,
    canonicalize_performance_core,
    core_noncritical_edge_count,
    edges_to_performance_core,
    expand_root_incoming_objectives,
    follower_scc_count,
    is_root_reachable_core,
    iter_universal_admissible_canonical_cores,
    ooda_union_admissible_by_layering,
    ooda_union_admissible_by_scc,
    transform_core_code,
    universal_core_edges,
)


def _encode(follower_count: int, edges: set[tuple[int, int]]) -> int:
    catalogue = universal_core_edges(follower_count)
    position = {edge: index for index, edge in enumerate(catalogue)}
    return sum(1 << position[edge] for edge in edges)


def test_scc_criterion_matches_layering_oracle_exhaustively_n4() -> None:
    follower_count = 3
    for code in range(1 << (follower_count * follower_count)):
        assert ooda_union_admissible_by_scc(code, follower_count) == (
            ooda_union_admissible_by_layering(code, follower_count)
        )


def test_scc_criterion_matches_layering_oracle_exhaustively_n5() -> None:
    follower_count = 4
    for code in range(1 << (follower_count * follower_count)):
        assert ooda_union_admissible_by_scc(code, follower_count) == (
            ooda_union_admissible_by_layering(code, follower_count)
        )


def test_full_follower_canonicalization_is_invariant() -> None:
    q = 4
    code = _encode(
        q,
        {
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (1, 3),
            (2, 4),
        },
    )
    canonical = canonicalize_performance_core(code, q)
    permutation_count = 1
    for _ in itertools.permutations(range(q)):
        transformed = transform_core_code(code, q, permutation_count - 1)
        assert canonicalize_performance_core(transformed, q) == canonical
        permutation_count += 1
    assert permutation_count - 1 == 24


def test_configuration_conversion_factors_root_incoming_exactly() -> None:
    configuration = OODAConfiguration(observe=2, orient=1, decide=1, act=1)
    edges = {
        ("OBS1", "ORI1"),
        ("OBS2", "OBS1"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
        ("OBS1", "OBS2"),
    }
    root_incoming, code = edges_to_performance_core(configuration, edges)
    assert root_incoming == 1
    assert code.bit_count() == 4
    assert is_root_reachable_core(code, 4)
    assert follower_scc_count(code, 4) == 4
    assert (2, 1, 1, 1) in admissible_configuration_tuples(code, 4)


def test_root_incoming_objective_restoration_is_exact() -> None:
    expansion = expand_root_incoming_objectives(
        core_edge_count=7,
        core_noncritical_edge_count=3,
        root_incoming_edge_count=2,
    )
    assert expansion.total_edge_count == 9
    assert expansion.total_noncritical_edge_count == 5
    assert expansion.single_edge_fault_retention == pytest.approx(5 / 9)


def test_noncritical_count_for_root_star_is_zero() -> None:
    q = 4
    code = _encode(q, {(0, follower) for follower in range(1, q + 1)})
    assert is_root_reachable_core(code, q)
    assert core_noncritical_edge_count(code, q) == 0


def test_small_universal_oracle_is_deterministic() -> None:
    first = tuple(iter_universal_admissible_canonical_cores(3))
    second = tuple(iter_universal_admissible_canonical_cores(3))
    assert first == second
    assert first
    assert len(first) == len(set(first))
