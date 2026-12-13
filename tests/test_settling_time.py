import numpy as np
import pytest

from ooda_topology.core import (
    OODAConfiguration,
    build_topology_matrices,
)
from ooda_topology.metrics import (
    build_lyapunov_tail_bound,
    evaluate_math_settling_time,
    state_transition_worst_case_norm,
    strict_worst_case_settling_time,
)


@pytest.mark.parametrize(
    "threshold",
    (
        0.01,
        0.02,
        0.05,
    ),
)
def test_root_star_matches_exact_logarithmic_settling_time(
    threshold,
) -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    result = evaluate_math_settling_time(
        configuration,
        (
            ("OBS1", "ORI1"),
            ("OBS1", "DEC1"),
            ("OBS1", "ACT1"),
        ),
        threshold,
        time_tolerance=1e-7,
    )

    exact_settling_time = float(
        np.log(
            1.0 / threshold
        )
    )

    assert (
        result.settling_time_upper_bound
        >= exact_settling_time
        - 1e-10
    )

    assert (
        result.settling_time_upper_bound
        - exact_settling_time
        <= 1.1e-7
    )

    assert result.crossing_estimate == pytest.approx(
        exact_settling_time,
        abs=2e-8,
    )

    assert result.uncertainty_width <= 1e-7

    assert (
        result.norm_at_certified_upper
        <= threshold + 1e-12
    )

    assert (
        result.tail_bound_at_certification
        <= threshold
    )


def test_chain_settling_time_is_strictly_certified() -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    edges = (
        ("OBS1", "ORI1"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )

    matrices = build_topology_matrices(
        configuration,
        edges,
    )

    result = evaluate_math_settling_time(
        configuration,
        edges,
        threshold=0.02,
        time_tolerance=1e-7,
    )

    assert result.uncertainty_width <= 1e-7

    assert (
        state_transition_worst_case_norm(
            matrices.grounded_laplacian,
            result.latest_observed_above_time,
        )
        > 0.02
    )

    assert (
        state_transition_worst_case_norm(
            matrices.grounded_laplacian,
            result.settling_time_upper_bound,
        )
        <= 0.02 + 1e-12
    )

    tail_bound = build_lyapunov_tail_bound(
        matrices.grounded_laplacian
    )

    assert (
        tail_bound.evaluate(
            result.tail_certification_time
        )
        <= 0.02
    )

    sampled_tail_times = np.linspace(
        result.settling_time_upper_bound,
        result.tail_certification_time,
        200,
    )

    sampled_tail_norms = tuple(
        state_transition_worst_case_norm(
            matrices.grounded_laplacian,
            time,
        )
        for time in sampled_tail_times
    )

    assert max(sampled_tail_norms) <= 0.02 + 1e-11


def test_settling_time_result_is_deterministic() -> None:
    configuration = OODAConfiguration(
        observe=1,
        orient=1,
        decide=1,
        act=1,
    )

    edges = (
        ("OBS1", "ORI1"),
        ("ORI1", "DEC1"),
        ("DEC1", "ACT1"),
    )

    first_result = evaluate_math_settling_time(
        configuration,
        edges,
        threshold=0.02,
        time_tolerance=1e-7,
    )

    second_result = evaluate_math_settling_time(
        configuration,
        edges,
        threshold=0.02,
        time_tolerance=1e-7,
    )

    assert first_result == second_result


def test_root_incoming_edge_does_not_change_settling_time() -> None:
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

    result_without = evaluate_math_settling_time(
        configuration,
        edges_without_root_incoming,
        threshold=0.02,
        time_tolerance=1e-7,
    )

    result_with = evaluate_math_settling_time(
        configuration,
        edges_with_root_incoming,
        threshold=0.02,
        time_tolerance=1e-7,
    )

    assert (
        result_with.settling_time_upper_bound
        == pytest.approx(
            result_without.settling_time_upper_bound,
            abs=1e-14,
        )
    )

    assert result_with.crossing_estimate == pytest.approx(
        result_without.crossing_estimate,
        abs=1e-14,
    )


def test_invalid_settling_inputs_are_rejected() -> None:
    grounded_laplacian = np.eye(
        2,
        dtype=np.float64,
    )

    with pytest.raises(ValueError):
        strict_worst_case_settling_time(
            grounded_laplacian,
            threshold=0.0,
        )

    with pytest.raises(ValueError):
        strict_worst_case_settling_time(
            grounded_laplacian,
            threshold=1.0,
        )

    with pytest.raises(ValueError):
        strict_worst_case_settling_time(
            grounded_laplacian,
            threshold=0.02,
            time_tolerance=0.0,
        )

    with pytest.raises(ValueError):
        strict_worst_case_settling_time(
            grounded_laplacian,
            threshold=0.02,
            maximum_subdivisions=0,
        )