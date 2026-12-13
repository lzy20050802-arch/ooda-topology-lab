import pytest

from ooda_topology.core import (
    OODAConfiguration,
    generate_allowed_edges,
    iter_ooda_configurations,
    layer_of_node,
)


def test_configuration_requires_positive_integer_counts() -> None:
    with pytest.raises(ValueError):
        OODAConfiguration(
            observe=0,
            orient=1,
            decide=1,
            act=1,
        )

    with pytest.raises(ValueError):
        OODAConfiguration(
            observe=True,
            orient=1,
            decide=1,
            act=1,
        )


def test_configuration_counts_from_four_to_eight_nodes() -> None:
    expected_counts = {
        4: 1,
        5: 4,
        6: 10,
        7: 20,
        8: 35,
    }

    total_configuration_count = 0

    for node_count, expected_count in expected_counts.items():
        configurations = tuple(
            iter_ooda_configurations(node_count)
        )

        assert len(configurations) == expected_count
        assert all(
            configuration.node_count == node_count
            for configuration in configurations
        )

        configuration_tuples = [
            configuration.configuration_tuple
            for configuration in configurations
        ]

        assert configuration_tuples == sorted(configuration_tuples)

        total_configuration_count += len(configurations)

    assert total_configuration_count == 70


def test_canonical_node_order_and_root_node() -> None:
    configuration = OODAConfiguration(
        observe=2,
        orient=2,
        decide=1,
        act=2,
    )

    assert configuration.root_node == "OBS1"

    assert configuration.canonical_nodes == (
        "OBS1",
        "OBS2",
        "ORI1",
        "ORI2",
        "DEC1",
        "ACT1",
        "ACT2",
    )

    assert layer_of_node(configuration, "OBS2") == "OBS"
    assert layer_of_node(configuration, "ORI2") == "ORI"
    assert layer_of_node(configuration, "ACT1") == "ACT"


def test_allowed_edges_follow_all_confirmed_ooda_rules() -> None:
    configuration = OODAConfiguration(
        observe=2,
        orient=1,
        decide=1,
        act=1,
    )

    allowed_edges = generate_allowed_edges(configuration)
    allowed_edge_set = set(allowed_edges)

    assert len(allowed_edges) == 11
    assert len(allowed_edges) == len(allowed_edge_set)

    # Observe root and Observe follower may communicate in both directions.
    assert ("OBS1", "OBS2") in allowed_edge_set
    assert ("OBS2", "OBS1") in allowed_edge_set

    # Forward edges, including skipped OODA layers, are allowed.
    assert ("OBS1", "ORI1") in allowed_edge_set
    assert ("OBS1", "DEC1") in allowed_edge_set
    assert ("OBS1", "ACT1") in allowed_edge_set
    assert ("ORI1", "ACT1") in allowed_edge_set
    assert ("DEC1", "ACT1") in allowed_edge_set

    # Backward cross-layer edges are forbidden.
    assert ("ORI1", "OBS1") not in allowed_edge_set
    assert ("DEC1", "ORI1") not in allowed_edge_set
    assert ("ACT1", "DEC1") not in allowed_edge_set

    # Self-loops are forbidden.
    assert all(
        source != target
        for source, target in allowed_edges
    )


def test_allowed_edge_order_is_deterministic() -> None:
    configuration = OODAConfiguration(
        observe=2,
        orient=1,
        decide=1,
        act=1,
    )

    first_result = generate_allowed_edges(configuration)
    second_result = generate_allowed_edges(configuration)

    assert first_result == second_result
    assert first_result[0] == ("OBS1", "OBS2")
    assert first_result[-1] == ("DEC1", "ACT1")
    