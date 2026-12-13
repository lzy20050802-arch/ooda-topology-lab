from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ooda_topology.reconfiguration.step81_delay import (
    lambert_spectral_abscissa,
    synthetic_delay_validation,
    uniform_delay_margin,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/step81_m81_3_delay_engine_v1"


def test_exact_scalar_boundary_and_lambert_crossing() -> None:
    matrix = np.asarray([[1.0]])
    margin = uniform_delay_margin(matrix).margin
    assert margin == pytest.approx(math.pi / 2.0)
    assert lambert_spectral_abscissa(matrix, 0.99 * margin)[0] < 0.0
    assert abs(lambert_spectral_abscissa(matrix, margin)[0]) < 1e-9
    assert lambert_spectral_abscissa(matrix, 1.01 * margin)[0] > 0.0


def test_synthetic_validation_covers_defective_and_complex_cases() -> None:
    rows, audit = synthetic_delay_validation()
    assert len(rows) == 24
    assert audit["defective_matrix_check_passed"] is True
    assert audit["complex_conjugate_grounded_example_passed"] is True
    assert audit["formal_step80_delay_target_reads"] == 0


def test_delay_engine_rejects_non_positive_stable_matrix() -> None:
    with pytest.raises(ValueError, match="positive stable"):
        uniform_delay_margin(np.asarray([[0.0, 0.0], [0.0, 1.0]]))


def test_formal_delay_engine_artifacts_are_target_free() -> None:
    audit = json.loads((OUT / "delay_engine_audit.json").read_text(encoding="utf-8"))
    rows = pd.read_parquet(OUT / "synthetic_delay_validation.parquet")
    assert len(rows) == 24
    assert audit["complete"] is True
    assert audit["formal_step80_delay_target_reads"] == 0
    assert audit["formal_step80_delay_target_computations"] == 0
