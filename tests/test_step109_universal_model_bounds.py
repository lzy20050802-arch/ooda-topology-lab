from __future__ import annotations

from math import log

import numpy as np
import pandas as pd
import pytest

from ooda_topology.cross_scale.universal_model_bounds import universal_model_bounds
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def test_unit_model_bound_examples_and_invalid_inputs():
    bound = universal_model_bounds(22, 32)
    assert float(bound.r1_upper) == 22 / 32
    assert bound.settling_time_lower == log(50)
    assert bound.error_energy_lower == .5
    assert universal_model_bounds(22, 42).r1_upper == 1
    with pytest.raises(ValueError):
        universal_model_bounds(22, 20)
    with pytest.raises(ValueError):
        universal_model_bounds(True, 32)


def test_complete_exact_four_to_six_records_respect_all_three_model_bounds():
    path = ROOT / "data/exact456.parquet"
    columns = ["node_count", "edge_budget", "single_edge_failure_retention_R1",
               "settling_time", "worst_case_error_energy"]
    frame = pd.read_parquet(path, columns=columns)
    frame = frame[frame.node_count <= 6]
    assert len(frame) == 21 + 1809 + 216959
    for (n, m), group in frame.groupby(["node_count", "edge_budget"], sort=False):
        bound = universal_model_bounds(int(n), int(m))
        assert (group.single_edge_failure_retention_R1 <= float(bound.r1_upper) + 1e-8).all()
        assert (group.settling_time >= bound.settling_time_lower - 1e-6).all()
        assert (group.worst_case_error_energy >= bound.error_energy_lower - 1e-8).all()
    upper = np.minimum(1, 2 * (frame.edge_budget - frame.node_count + 1)
                       / frame.edge_budget)
    joint = ((frame.single_edge_failure_retention_R1 >= upper - 1e-8)
             & (frame.settling_time <= log(50) + 1e-6)
             & (frame.worst_case_error_energy <= .5 + 1e-8))
    assert int(joint.sum()) == 37
    by_n = joint.groupby(frame.node_count).sum().to_dict()
    assert by_n == {4: 1, 5: 7, 6: 29}
