"""Frozen numerical comparison policy for continuous topology metrics."""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Final, Mapping


NUMERICAL_POLICY_VERSION: Final[str] = "numerical-policy-1.0.0"
CALIBRATION_VERSION_REQUIRED: Final[str] = (
    "numerical-calibration-1.0.1"
)
CALIBRATION_TOPOLOGY_COUNT_REQUIRED: Final[int] = 21

SETTLING_TIME_ATOL: Final[float] = 1e-5
SETTLING_TIME_RTOL: Final[float] = 1e-12
WORST_CASE_ERROR_ENERGY_ATOL: Final[float] = 1e-12
WORST_CASE_ERROR_ENERGY_RTOL: Final[float] = 1e-12

FORMAL_SETTLING_TIME_TOLERANCE: Final[float] = 1e-7
CALIBRATION_SETTLING_TIME_TOLERANCE: Final[float] = 1e-9


@dataclass(frozen=True, slots=True)
class NumericalComparisonPolicy:
    """Frozen tolerances and their calibration provenance."""

    numerical_policy_version: str
    policy_status: str
    settling_time_atol: float
    settling_time_rtol: float
    worst_case_error_energy_atol: float
    worst_case_error_energy_rtol: float
    formal_settling_time_tolerance: float
    calibration_settling_time_tolerance: float
    source_calibration_version: str
    source_node_count: int
    source_topology_count: int

    def __post_init__(self) -> None:
        """Reject incomplete or invalid policy definitions."""

        if self.numerical_policy_version != NUMERICAL_POLICY_VERSION:
            raise ValueError(
                "Unexpected numerical policy version."
            )

        if self.policy_status != "frozen":
            raise ValueError(
                "The formal numerical policy must be frozen."
            )

        positive_fields = {
            "settling_time_atol": self.settling_time_atol,
            "settling_time_rtol": self.settling_time_rtol,
            "worst_case_error_energy_atol": (
                self.worst_case_error_energy_atol
            ),
            "worst_case_error_energy_rtol": (
                self.worst_case_error_energy_rtol
            ),
            "formal_settling_time_tolerance": (
                self.formal_settling_time_tolerance
            ),
            "calibration_settling_time_tolerance": (
                self.calibration_settling_time_tolerance
            ),
        }

        for field_name, value in positive_fields.items():
            if not isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{field_name} must be finite and positive."
                )

        if (
            self.calibration_settling_time_tolerance
            >= self.formal_settling_time_tolerance
        ):
            raise ValueError(
                "Calibration time tolerance must be tighter than the "
                "formal production tolerance."
            )

        if (
            self.source_calibration_version
            != CALIBRATION_VERSION_REQUIRED
        ):
            raise ValueError(
                "Unexpected source calibration version."
            )

        if self.source_node_count != 4:
            raise ValueError(
                "The first frozen policy must be calibrated on 4-node data."
            )

        if (
            self.source_topology_count
            != CALIBRATION_TOPOLOGY_COUNT_REQUIRED
        ):
            raise ValueError(
                "Unexpected calibration topology count."
            )

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible policy data."""

        return asdict(self)


FROZEN_NUMERICAL_POLICY: Final[NumericalComparisonPolicy] = (
    NumericalComparisonPolicy(
        numerical_policy_version=NUMERICAL_POLICY_VERSION,
        policy_status="frozen",
        settling_time_atol=SETTLING_TIME_ATOL,
        settling_time_rtol=SETTLING_TIME_RTOL,
        worst_case_error_energy_atol=(
            WORST_CASE_ERROR_ENERGY_ATOL
        ),
        worst_case_error_energy_rtol=(
            WORST_CASE_ERROR_ENERGY_RTOL
        ),
        formal_settling_time_tolerance=(
            FORMAL_SETTLING_TIME_TOLERANCE
        ),
        calibration_settling_time_tolerance=(
            CALIBRATION_SETTLING_TIME_TOLERANCE
        ),
        source_calibration_version=(
            CALIBRATION_VERSION_REQUIRED
        ),
        source_node_count=4,
        source_topology_count=(
            CALIBRATION_TOPOLOGY_COUNT_REQUIRED
        ),
    )
)


def _validate_finite_real(
    value: float,
    *,
    field_name: str,
) -> float:
    """Validate one finite real comparison value."""

    if isinstance(value, bool):
        raise ValueError(
            f"{field_name} must be a finite real number."
        )

    try:
        validated_value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field_name} must be a finite real number."
        ) from error

    if not isfinite(validated_value):
        raise ValueError(
            f"{field_name} must be a finite real number."
        )

    return validated_value


def symmetric_isclose(
    first: float,
    second: float,
    *,
    atol: float,
    rtol: float,
) -> bool:
    """Compare two finite values with a symmetric tolerance rule.

    The comparison is

        |a - b| <= atol + rtol * max(|a|, |b|).

    Unlike asymmetric relative comparisons, swapping the arguments cannot
    change the result.
    """

    first_value = _validate_finite_real(
        first,
        field_name="first",
    )
    second_value = _validate_finite_real(
        second,
        field_name="second",
    )
    absolute_tolerance = _validate_finite_real(
        atol,
        field_name="atol",
    )
    relative_tolerance = _validate_finite_real(
        rtol,
        field_name="rtol",
    )

    if absolute_tolerance < 0.0:
        raise ValueError(
            "atol cannot be negative."
        )

    if relative_tolerance < 0.0:
        raise ValueError(
            "rtol cannot be negative."
        )

    allowed_difference = (
        absolute_tolerance
        + relative_tolerance
        * max(
            abs(first_value),
            abs(second_value),
        )
    )

    return (
        abs(first_value - second_value)
        <= allowed_difference
    )


def compare_minimized_continuous(
    first: float,
    second: float,
    *,
    atol: float,
    rtol: float,
) -> int:
    """Compare values of a minimized continuous objective.

    Returns:
        -1: first is significantly better (smaller).
         0: values are numerically tied.
         1: first is significantly worse (larger).
    """

    first_value = _validate_finite_real(
        first,
        field_name="first",
    )
    second_value = _validate_finite_real(
        second,
        field_name="second",
    )

    if symmetric_isclose(
        first_value,
        second_value,
        atol=atol,
        rtol=rtol,
    ):
        return 0

    if first_value < second_value:
        return -1

    return 1


def settling_times_close(
    first: float,
    second: float,
) -> bool:
    """Return whether two settling times are numerically tied."""

    return symmetric_isclose(
        first,
        second,
        atol=SETTLING_TIME_ATOL,
        rtol=SETTLING_TIME_RTOL,
    )


def compare_settling_times(
    first: float,
    second: float,
) -> int:
    """Compare two minimized settling-time values."""

    return compare_minimized_continuous(
        first,
        second,
        atol=SETTLING_TIME_ATOL,
        rtol=SETTLING_TIME_RTOL,
    )


def error_energies_close(
    first: float,
    second: float,
) -> bool:
    """Return whether two worst-case error energies are tied."""

    return symmetric_isclose(
        first,
        second,
        atol=WORST_CASE_ERROR_ENERGY_ATOL,
        rtol=WORST_CASE_ERROR_ENERGY_RTOL,
    )


def compare_error_energies(
    first: float,
    second: float,
) -> int:
    """Compare two minimized worst-case error energies."""

    return compare_minimized_continuous(
        first,
        second,
        atol=WORST_CASE_ERROR_ENERGY_ATOL,
        rtol=WORST_CASE_ERROR_ENERGY_RTOL,
    )


def validate_calibration_summary(
    calibration_summary: Mapping[str, object],
) -> None:
    """Verify that a calibration summary supports the frozen policy."""

    required_top_level_fields = {
        "calibration_version",
        "topology_count",
        "high_precision_time_tolerance",
        "all_threshold_orders_valid",
        "all_basis_bounds_valid",
        "policy_status",
        "candidates",
    }

    missing_fields = sorted(
        required_top_level_fields
        - set(calibration_summary)
    )

    if missing_fields:
        raise ValueError(
            "Calibration summary is missing fields: "
            + ", ".join(missing_fields)
        )

    if (
        calibration_summary["calibration_version"]
        != CALIBRATION_VERSION_REQUIRED
    ):
        raise ValueError(
            "Calibration version does not support this policy."
        )

    if (
        int(calibration_summary["topology_count"])
        != CALIBRATION_TOPOLOGY_COUNT_REQUIRED
    ):
        raise ValueError(
            "Calibration topology count does not support this policy."
        )

    if calibration_summary["policy_status"] != "candidate_not_frozen":
        raise ValueError(
            "The source summary must contain candidate tolerances."
        )

    if calibration_summary["all_threshold_orders_valid"] is not True:
        raise ValueError(
            "Threshold-order calibration did not pass."
        )

    if calibration_summary["all_basis_bounds_valid"] is not True:
        raise ValueError(
            "Basis-bound calibration did not pass."
        )

    high_precision_tolerance = _validate_finite_real(
        calibration_summary[
            "high_precision_time_tolerance"
        ],
        field_name="high_precision_time_tolerance",
    )

    if not symmetric_isclose(
        high_precision_tolerance,
        CALIBRATION_SETTLING_TIME_TOLERANCE,
        atol=0.0,
        rtol=0.0,
    ):
        raise ValueError(
            "Unexpected high-precision calibration tolerance."
        )

    candidates = calibration_summary["candidates"]

    if not isinstance(candidates, Mapping):
        raise ValueError(
            "Calibration candidates must be a mapping."
        )

    expected_candidates = {
        "settling_time_atol": SETTLING_TIME_ATOL,
        "settling_time_rtol": SETTLING_TIME_RTOL,
        "worst_case_error_energy_atol": (
            WORST_CASE_ERROR_ENERGY_ATOL
        ),
        "worst_case_error_energy_rtol": (
            WORST_CASE_ERROR_ENERGY_RTOL
        ),
    }

    for field_name, expected_value in expected_candidates.items():
        if field_name not in candidates:
            raise ValueError(
                f"Calibration candidates are missing {field_name}."
            )

        actual_value = _validate_finite_real(
            candidates[field_name],
            field_name=field_name,
        )

        if not symmetric_isclose(
            actual_value,
            expected_value,
            atol=0.0,
            rtol=0.0,
        ):
            raise ValueError(
                f"Calibration candidate {field_name} does not match "
                "the frozen policy."
            )


def build_frozen_policy_artifact(
    calibration_summary: Mapping[str, object],
    *,
    source_calibration_sha256: str,
) -> dict[str, object]:
    """Build a deterministic auditable policy artifact."""

    validate_calibration_summary(
        calibration_summary
    )

    if (
        not isinstance(source_calibration_sha256, str)
        or len(source_calibration_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in source_calibration_sha256
        )
    ):
        raise ValueError(
            "source_calibration_sha256 must be a lowercase SHA-256 digest."
        )

    artifact = FROZEN_NUMERICAL_POLICY.to_dict()

    artifact.update(
        {
            "source_calibration_sha256": (
                source_calibration_sha256
            ),
            "comparison_rule": (
                "abs(a-b) <= atol + rtol*max(abs(a),abs(b))"
            ),
            "integer_metric_rule": (
                "edge_count uses exact integer comparison"
            ),
            "rational_metric_rule": (
                "single-edge survival rates use exact cross multiplication"
            ),
        }
    )

    return artifact
