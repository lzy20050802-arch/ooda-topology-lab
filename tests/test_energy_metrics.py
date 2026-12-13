import pytest

from ooda_topology.core import OODAConfiguration
from ooda_topology.metrics import (
    LOGICAL_METRIC_POLICY_VERSION,
    enrich_topology_library_energy,
    enrich_topology_library_robustness,
    evaluate_worst_case_error_energy,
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


def test_root_star_has_identity_grounded_laplacian_energy() -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    metrics = evaluate_worst_case_error_energy(
        configuration,
        (
            ("OBS1", "ORI1"),
            ("OBS1", "DEC1"),
            ("OBS1", "ACT1"),
        ),
    )

    assert metrics.follower_count == 3

    assert metrics.stability_margin == pytest.approx(
        1.0,
        abs=1e-14,
    )

    assert metrics.lyapunov_min_eigenvalue == pytest.approx(
        0.5,
        abs=1e-14,
    )

    assert metrics.worst_case_error_energy == pytest.approx(
        0.5,
        abs=1e-14,
    )

    assert metrics.lyapunov_residual_relative < 1e-14


def test_chain_energy_matches_reference_solution() -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    metrics = evaluate_worst_case_error_energy(
        configuration,
        (
            ("OBS1", "ORI1"),
            ("ORI1", "DEC1"),
            ("DEC1", "ACT1"),
        ),
    )

    assert metrics.stability_margin == pytest.approx(
        1.0,
        abs=1e-14,
    )

    assert metrics.worst_case_error_energy == pytest.approx(
        1.3670233080888197,
        rel=1e-13,
        abs=1e-13,
    )

    assert metrics.lyapunov_residual_relative < 1e-13


def test_root_incoming_edge_does_not_change_error_energy() -> None:
    configuration = OODAConfiguration(
        observe=2,
        orient=1,
        decide=1,
        act=1,
    )

    edges_without_root_incoming = (
        ("OBS1", "OBS2"),
        ("OBS2", "ORI1"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )

    edges_with_root_incoming = (
        ("OBS1", "OBS2"),
        ("OBS2", "OBS1"),
        ("OBS2", "ORI1"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )

    metrics_without = evaluate_worst_case_error_energy(
        configuration,
        edges_without_root_incoming,
    )

    metrics_with = evaluate_worst_case_error_energy(
        configuration,
        edges_with_root_incoming,
    )

    assert (
        metrics_with.worst_case_error_energy
        == pytest.approx(
            metrics_without.worst_case_error_energy,
            abs=1e-14,
        )
    )

    assert (
        metrics_with.stability_margin
        == pytest.approx(
            metrics_without.stability_margin,
            abs=1e-14,
        )
    )


def test_unreachable_topology_is_rejected() -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    with pytest.raises(
        ValueError,
        match="not root-reachable",
    ):
        evaluate_worst_case_error_energy(
            configuration,
            (
                ("OBS1", "ORI1"),
                ("DEC1", "ACT1"),
            ),
        )


def test_four_node_energy_enrichment_and_export(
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

    robustness_tables = enrich_topology_library_robustness(
        base_tables
    )

    energy_tables = enrich_topology_library_energy(
        robustness_tables
    )

    master = energy_tables.topology_master

    assert master[
        "energy_metric_complete"
    ].all()

    assert master[
        "worst_case_error_energy"
    ].notna().all()

    assert master[
        "grounded_laplacian_stability_margin"
    ].notna().all()

    assert master[
        "grounded_laplacian_condition_number"
    ].notna().all()

    assert master[
        "lyapunov_min_eigenvalue"
    ].notna().all()

    assert master[
        "lyapunov_residual_relative"
    ].notna().all()

    assert (
        master["grounded_laplacian_stability_margin"]
        > 0.0
    ).all()

    assert (
        master["lyapunov_min_eigenvalue"]
        > 0.0
    ).all()

    assert (
        master["lyapunov_residual_relative"]
        < 1e-12
    ).all()

    assert not master[
        "metrics_complete"
    ].any()

    assert set(
        master["metric_policy_version"].astype(str)
    ) == {
        LOGICAL_METRIC_POLICY_VERSION,
    }

    assert float(
        master["worst_case_error_energy"].min()
    ) == pytest.approx(
        0.5,
        abs=1e-13,
    )

    assert float(
        master["worst_case_error_energy"].max()
    ) == pytest.approx(
        1.3670233080888197,
        rel=1e-13,
        abs=1e-13,
    )

    complete_graph_row = master.loc[
        master["edge_count"] == 6
    ].iloc[0]

    assert float(
        complete_graph_row[
            "worst_case_error_energy"
        ]
    ) == pytest.approx(
        0.7042527617397006,
        rel=1e-13,
        abs=1e-13,
    )

    output_directory = tmp_path / "library"

    export_topology_library(
        energy_tables,
        output_directory,
    )

    assert verify_topology_library_export(
        output_directory
    )

    restored = read_topology_library(
        output_directory
    )

    assert restored.topology_master[
        "energy_metric_complete"
    ].all()