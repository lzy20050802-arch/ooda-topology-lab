"""Tests for deterministic target-free graph-property candidates."""

import math

import numpy as np
import pytest

from ooda_topology.core import OODAConfiguration
from ooda_topology.property_discovery import (
    FORBIDDEN_DISCOVERY_OUTPUT_COLUMNS,
    build_scalar_feature_registry,
    compute_scalar_topology_features,
    enumerate_colored_motif_counts,
)


def _renamed_edges(edges, mapping):
    return tuple(
        (mapping.get(source, source), mapping.get(target, target))
        for source, target in edges
    )


def _assert_feature_dicts_close(first, second):
    assert first.keys() == second.keys()
    for name in first:
        if isinstance(first[name], bool):
            assert first[name] is second[name]
        elif isinstance(first[name], int):
            assert first[name] == second[name]
        else:
            assert float(first[name]) == pytest.approx(float(second[name]), abs=1e-12)


def test_scalar_features_are_invariant_under_same_layer_relabeling() -> None:
    configuration = OODAConfiguration(observe=1, orient=2, decide=1, act=1)
    edges = (
        ("OBS1", "ORI1"),
        ("OBS1", "ORI2"),
        ("ORI1", "ORI2"),
        ("ORI1", "DEC1"),
        ("ORI2", "DEC1"),
        ("DEC1", "ACT1"),
    )
    swapped = _renamed_edges(edges, {"ORI1": "ORI2", "ORI2": "ORI1"})

    first = compute_scalar_topology_features(configuration, edges)
    second = compute_scalar_topology_features(configuration, swapped)

    _assert_feature_dicts_close(first, second)
    assert first["follower_count"] == 4
    assert first["root_distance_max"] == 3
    assert first["grounded_singular_min"] > 0


def test_colored_motif_catalog_is_invariant_and_conservative() -> None:
    configuration = OODAConfiguration(observe=1, orient=2, decide=1, act=1)
    edges = (
        ("OBS1", "ORI1"),
        ("OBS1", "ORI2"),
        ("ORI1", "ORI2"),
        ("ORI1", "DEC1"),
        ("ORI2", "DEC1"),
        ("DEC1", "ACT1"),
    )
    swapped = _renamed_edges(edges, {"ORI1": "ORI2", "ORI2": "ORI1"})

    rows_first, catalog_first = enumerate_colored_motif_counts(configuration, edges)
    rows_second, catalog_second = enumerate_colored_motif_counts(configuration, swapped)

    assert rows_first == rows_second
    assert catalog_first == catalog_second
    assert sum(
        row["motif_count"] for row in rows_first if row["motif_size"] == 3
    ) == math.comb(5, 3)
    assert sum(
        row["motif_count"] for row in rows_first if row["motif_size"] == 4
    ) == math.comb(5, 4)
    assert all(0.0 <= row["motif_opportunity_density"] <= 1.0 for row in rows_first)
    assert all(len(motif_id.split("_", 1)[1]) == 64 for motif_id in catalog_first)


def test_registry_exactly_covers_materialized_features_without_targets() -> None:
    configuration = OODAConfiguration(observe=1, orient=1, decide=1, act=1)
    edges = (
        ("OBS1", "ORI1"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )
    features = compute_scalar_topology_features(configuration, edges)
    registry = build_scalar_feature_registry()
    registry_names = {definition.feature_name for definition in registry}

    assert set(features) == registry_names
    assert not registry_names.intersection(FORBIDDEN_DISCOVERY_OUTPUT_COLUMNS)
    assert len(registry_names) == len(registry)
    assert np.isfinite(
        [float(value) for value in features.values() if not isinstance(value, bool)]
    ).all()
