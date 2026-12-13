import pytest

from ooda_topology.analysis import (
    PARETO_POLICY_VERSION,
    TopologyObjectiveRecord,
    build_pareto_views,
    compare_exact_fractions,
    label_topology_library_pareto,
    pareto_topology_ids,
    select_fastest_topology,
    topology_dominates,
)
from ooda_topology.core import OODAConfiguration
from ooda_topology.metrics import (
    NUMERICAL_POLICY_VERSION,
    enrich_topology_library_energy,
    enrich_topology_library_robustness,
    enrich_topology_library_settling,
)
from ooda_topology.search import (
    run_complete_configuration_search,
)
from ooda_topology.storage import (
    TopologyLibraryTables,
    build_configuration_library_tables,
)


RULE_VERSIONS = {
    "configuration_search": "1.0.0",
    "ooda_rules": "1.0.0",
    "partitioning": "1.0.0",
    "scanner": "1.0.0",
    "topology_identity": "1.0.0",
}


def record(
    suffix: str,
    *,
    edge_count: int,
    survival_numerator: int,
    survival_denominator: int,
    settling_time: float,
    energy: float,
    configuration_id: str = "N4_C001",
) -> TopologyObjectiveRecord:
    return TopologyObjectiveRecord(
        topology_id=suffix * 64,
        readable_id=f"N4_C001_T{suffix}",
        node_count=4,
        configuration_id=configuration_id,
        edge_count=edge_count,
        survival_numerator=survival_numerator,
        survival_denominator=survival_denominator,
        settling_time=settling_time,
        worst_case_error_energy=energy,
    )


@pytest.fixture(scope="module")
def labeled_four_node_result(
    tmp_path_factory,
):
    workspace = tmp_path_factory.mktemp(
        "pareto_selection"
    )

    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    search_result = run_complete_configuration_search(
        configuration,
        partition_size=20,
        workspace=workspace / "search",
        rule_versions=RULE_VERSIONS,
    )

    base_tables = build_configuration_library_tables(
        configuration,
        search_result,
        node_size_global_complete=True,
    )

    robustness_tables = enrich_topology_library_robustness(
        base_tables
    )

    energy_tables = enrich_topology_library_energy(
        robustness_tables
    )

    complete_tables = enrich_topology_library_settling(
        energy_tables,
        time_tolerance=1e-7,
    )

    return label_topology_library_pareto(
        complete_tables
    )


def test_exact_fraction_comparison_uses_cross_multiplication() -> None:
    assert compare_exact_fractions(
        1,
        3,
        2,
        6,
    ) == 0

    assert compare_exact_fractions(
        3,
        5,
        2,
        4,
    ) == 1

    assert compare_exact_fractions(
        1,
        5,
        1,
        4,
    ) == -1


def test_dominance_respects_all_four_objectives() -> None:
    first = record(
        "a",
        edge_count=3,
        survival_numerator=0,
        survival_denominator=3,
        settling_time=4.0,
        energy=0.5,
    )

    dominated = record(
        "b",
        edge_count=3,
        survival_numerator=0,
        survival_denominator=3,
        settling_time=4.1,
        energy=0.6,
    )

    robustness_tradeoff = record(
        "c",
        edge_count=4,
        survival_numerator=2,
        survival_denominator=4,
        settling_time=4.1,
        energy=0.6,
    )

    numerical_tie = record(
        "d",
        edge_count=3,
        survival_numerator=0,
        survival_denominator=3,
        settling_time=4.0 + 5e-6,
        energy=0.5 + 5e-13,
    )

    assert topology_dominates(
        first,
        dominated,
    )

    assert not topology_dominates(
        first,
        robustness_tradeoff,
    )

    assert not topology_dominates(
        first,
        numerical_tie,
    )

    assert not topology_dominates(
        numerical_tie,
        first,
    )


def test_pairwise_pareto_reference_keeps_tradeoffs() -> None:
    records = (
        record(
            "a",
            edge_count=3,
            survival_numerator=0,
            survival_denominator=3,
            settling_time=4.0,
            energy=0.5,
        ),
        record(
            "b",
            edge_count=4,
            survival_numerator=2,
            survival_denominator=4,
            settling_time=4.2,
            energy=0.6,
        ),
        record(
            "c",
            edge_count=3,
            survival_numerator=0,
            survival_denominator=3,
            settling_time=5.0,
            energy=0.7,
        ),
    )

    pareto_ids = pareto_topology_ids(
        records
    )

    assert pareto_ids == {
        "a" * 64,
        "b" * 64,
    }


def test_fastest_selection_uses_formal_tie_breaks() -> None:
    faster_but_more_expensive = record(
        "a",
        edge_count=5,
        survival_numerator=4,
        survival_denominator=5,
        settling_time=4.0,
        energy=0.7,
    )

    tied_and_cheaper = record(
        "b",
        edge_count=3,
        survival_numerator=0,
        survival_denominator=3,
        settling_time=4.0 + 5e-6,
        energy=0.5,
    )

    clearly_slower = record(
        "c",
        edge_count=2,
        survival_numerator=0,
        survival_denominator=2,
        settling_time=4.1,
        energy=0.4,
    )

    selected = select_fastest_topology(
        (
            faster_but_more_expensive,
            tied_and_cheaper,
            clearly_slower,
        )
    )

    assert selected.topology_id == "b" * 64


def test_incomplete_metrics_are_rejected(
    labeled_four_node_result,
) -> None:
    tables = labeled_four_node_result.tables

    invalid_master = tables.topology_master.copy(
        deep=True
    )

    invalid_master[
        "metrics_complete"
    ] = False

    invalid_tables = TopologyLibraryTables(
        topology_master=invalid_master,
        topology_edges=tables.topology_edges.copy(
            deep=True
        ),
    )

    with pytest.raises(
        ValueError,
        match="complete formal metrics",
    ):
        label_topology_library_pareto(
            invalid_tables
        )


def test_four_node_pareto_labels_are_complete(
    labeled_four_node_result,
) -> None:
    result = labeled_four_node_result
    master = result.tables.topology_master
    summary = result.summary

    assert summary.node_count == 4
    assert summary.topology_count == 21
    assert summary.configuration_count == 1
    assert summary.configuration_fastest_count == 1
    assert summary.node_size_main_count == 1
    assert summary.global_pareto_count >= 1
    assert summary.configuration_pareto_count >= 1
    assert summary.policy_version == PARETO_POLICY_VERSION
    assert (
        summary.numerical_policy_version
        == NUMERICAL_POLICY_VERSION
    )

    assert master["pareto_complete"].all()

    assert set(
        master["pareto_policy_version"].astype(str)
    ) == {
        PARETO_POLICY_VERSION,
    }

    main_row = master.loc[
        master["is_node_size_main"].fillna(False)
    ].iloc[0]

    assert bool(
        main_row["is_node_size_global_pareto"]
    )

    assert bool(
        main_row["is_configuration_fastest"]
    )

    assert bool(
        main_row["is_config_pareto"]
    )


def test_pareto_views_have_consistent_row_counts(
    labeled_four_node_result,
) -> None:
    views = build_pareto_views(
        labeled_four_node_result.tables
    )

    assert (
        len(views.global_pareto)
        == labeled_four_node_result.summary.global_pareto_count
    )

    assert len(
        views.configuration_fastest
    ) == 1

    assert len(
        views.node_size_main
    ) == 1

    assert views.node_size_main[
        "is_node_size_main"
    ].all()
