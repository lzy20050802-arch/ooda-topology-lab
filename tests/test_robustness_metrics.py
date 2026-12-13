from fractions import Fraction

from ooda_topology.core import (
    OODAConfiguration,
    generate_allowed_edges,
)
from ooda_topology.metrics import (
    ROBUSTNESS_POLICY_VERSION,
    compare_survival_fractions,
    enrich_topology_library_robustness,
    evaluate_single_edge_robustness,
)
from ooda_topology.search import (
    run_complete_configuration_search,
)
from ooda_topology.storage import (
    build_configuration_library_tables,
    export_topology_library,
    read_topology_library,
    verify_topology_library_export,
)


RULE_VERSIONS = {
    "configuration_search": "1.0.0",
    "ooda_rules": "1.0.0",
    "partitioning": "1.0.0",
    "scanner": "1.0.0",
    "topology_identity": "1.0.0",
}


def test_chain_topology_has_zero_single_edge_survival() -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    metrics = evaluate_single_edge_robustness(
        configuration,
        (
            ("OBS1", "ORI1"),
            ("ORI1", "DEC1"),
            ("DEC1", "ACT1"),
        ),
    )

    assert metrics.edge_count == 3
    assert metrics.single_edge_survive_count == 0

    assert (
        metrics.single_edge_survival_fraction
        == Fraction(0, 3)
    )

    assert metrics.effective_edge_count == 3
    assert metrics.effective_single_edge_survive_count == 0
    assert metrics.root_incoming_edge_count == 0


def test_complete_four_node_graph_survives_five_of_six_failures() -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    metrics = evaluate_single_edge_robustness(
        configuration,
        generate_allowed_edges(configuration),
    )

    assert metrics.edge_count == 6
    assert metrics.single_edge_survive_count == 5

    assert (
        metrics.single_edge_survival_fraction
        == Fraction(5, 6)
    )

    assert (
        metrics.effective_single_edge_survival_fraction
        == Fraction(5, 6)
    )


def test_root_incoming_edge_is_excluded_from_effective_metric() -> None:
    configuration = OODAConfiguration(
        observe=2,
        orient=1,
        decide=1,
        act=1,
    )

    metrics = evaluate_single_edge_robustness(
        configuration,
        (
            ("OBS1", "OBS2"),
            ("OBS2", "OBS1"),
            ("OBS2", "ORI1"),
            ("ORI1", "DEC1"),
            ("DEC1", "ACT1"),
        ),
    )

    assert metrics.edge_count == 5
    assert metrics.root_incoming_edge_count == 1

    assert metrics.single_edge_survive_count == 1
    assert metrics.single_edge_survival_fraction == Fraction(1, 5)

    assert metrics.effective_edge_count == 4
    assert metrics.effective_single_edge_survive_count == 0

    assert (
        metrics.effective_single_edge_survival_fraction
        == Fraction(0, 4)
    )


def test_robustness_comparison_uses_exact_cross_multiplication() -> None:
    assert compare_survival_fractions(
        1,
        3,
        2,
        6,
    ) == 0

    assert compare_survival_fractions(
        2,
        3,
        3,
        5,
    ) == 1

    assert compare_survival_fractions(
        3,
        5,
        2,
        3,
    ) == -1


def test_four_node_library_robustness_enrichment_and_export(
    tmp_path,
) -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    search_result = run_complete_configuration_search(
        configuration,
        partition_size=6,
        workspace=tmp_path / "search",
        rule_versions=RULE_VERSIONS,
    )

    base_tables = build_configuration_library_tables(
        configuration,
        search_result,
        node_size_global_complete=True,
    )

    enriched_tables = enrich_topology_library_robustness(
        base_tables
    )

    master = enriched_tables.topology_master

    assert master[
        "single_edge_survive_count"
    ].notna().all()

    assert master[
        "single_edge_survival_total"
    ].notna().all()

    assert master[
        "single_edge_survival_rate"
    ].notna().all()

    assert (
        master["single_edge_survival_total"]
        .astype("int64")
        .equals(
            master["edge_count"].astype("int64")
        )
    )

    assert (
        master["single_edge_survive_count"]
        <= master["single_edge_survival_total"]
    ).all()

    assert (
        master["single_edge_survive_count"]
        == master["effective_single_edge_survive_count"]
    ).all()

    assert (
        master["single_edge_survival_total"]
        == master["effective_single_edge_survival_total"]
    ).all()

    assert set(
        master["metric_policy_version"].astype(str)
    ) == {
        ROBUSTNESS_POLICY_VERSION,
    }

    signature_counts = (
        master.groupby(
            [
                "single_edge_survive_count",
                "single_edge_survival_total",
            ]
        )
        .size()
        .to_dict()
    )

    assert signature_counts == {
        (0, 3): 6,
        (2, 4): 9,
        (3, 5): 2,
        (4, 5): 3,
        (5, 6): 1,
    }

    complete_graph_row = master.loc[
        master["edge_count"] == 6
    ].iloc[0]

    assert int(
        complete_graph_row["single_edge_survive_count"]
    ) == 5

    output_directory = tmp_path / "library"

    export_topology_library(
        enriched_tables,
        output_directory,
    )

    assert verify_topology_library_export(
        output_directory
    )

    restored = read_topology_library(
        output_directory
    )

    assert restored.topology_master[
        "single_edge_survival_rate"
    ].notna().all()