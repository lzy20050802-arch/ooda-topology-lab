"""Stable Step55 contracts for conditional layered topology generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from fractions import Fraction
from math import isfinite
from typing import Final, Protocol

from ooda_topology.analysis import PARETO_POLICY_VERSION
from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    build_configuration_id,
    build_topology_identity,
    generate_allowed_edges,
    validate_topology,
)
from ooda_topology.metrics import NUMERICAL_POLICY_VERSION


CROSS_SCALE_PROTOCOL_VERSION: Final[str] = "cross-scale-protocol-1.0.0"
LAYERED_LIBRARY_SCHEMA_VERSION: Final[str] = "layered-library-schema-1.0.0"
TASK_PROFILE_VERSION: Final[str] = "task-profile-1.0.0"
EVALUATION_BUDGET_VERSION: Final[str] = "evaluation-budget-1.0.0"


def is_full_sha256(value: str) -> bool:
    """Return whether *value* is a lowercase complete SHA-256 digest."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _finite_non_negative(value: float, *, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite non-negative number.")
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{field_name} must be a finite non-negative number.")
    return result


class TaskPreset(str, Enum):
    """Task-conditioned representative-selection modes."""

    LOW_COST = "low_cost"
    HIGH_ROBUSTNESS = "high_robustness"
    FAST_SETTLING = "fast_settling"
    LOW_ENERGY = "low_energy"
    BALANCED = "balanced"


@dataclass(frozen=True, slots=True)
class GenerationCondition:
    """One fixed normal-operation generation condition ``(n, c, m)``."""

    node_count: int
    configuration: OODAConfiguration
    edge_budget: int

    def __post_init__(self) -> None:
        if type(self.node_count) is not int or self.node_count < 4:
            raise ValueError("node_count must be an integer of at least four.")
        if self.configuration.node_count != self.node_count:
            raise ValueError("configuration node count does not match node_count.")
        allowed_edge_count = len(generate_allowed_edges(self.configuration))
        if (
            type(self.edge_budget) is not int
            or self.edge_budget < self.node_count - 1
            or self.edge_budget > allowed_edge_count
        ):
            raise ValueError(
                "edge_budget must permit root reachability and not exceed the "
                "OODA-legal allowed-edge count."
            )

    @property
    def configuration_id(self) -> str:
        return build_configuration_id(self.configuration)

    def to_payload(self) -> dict[str, object]:
        return {
            "node_count": self.node_count,
            "configuration_id": self.configuration_id,
            "configuration": list(self.configuration.configuration_tuple),
            "edge_budget": self.edge_budget,
            "allowed_edge_count": len(generate_allowed_edges(self.configuration)),
            "root_node": self.configuration.root_node,
        }


@dataclass(frozen=True, slots=True)
class TaskConstraints:
    """Optional explicit feasibility constraints for a task profile."""

    minimum_r1: Fraction | None = None
    maximum_settling_time: float | None = None
    maximum_error_energy: float | None = None
    maximum_edge_count: int | None = None

    def __post_init__(self) -> None:
        if self.minimum_r1 is not None:
            if not isinstance(self.minimum_r1, Fraction):
                raise ValueError("minimum_r1 must be fractions.Fraction or None.")
            if self.minimum_r1 < 0 or self.minimum_r1 > 1:
                raise ValueError("minimum_r1 must lie in [0, 1].")
        for field_name, value in (
            ("maximum_settling_time", self.maximum_settling_time),
            ("maximum_error_energy", self.maximum_error_energy),
        ):
            if value is not None:
                validated = _finite_non_negative(value, field_name=field_name)
                if validated == 0.0:
                    raise ValueError(f"{field_name} must be positive when provided.")
        if self.maximum_edge_count is not None and (
            type(self.maximum_edge_count) is not int or self.maximum_edge_count <= 0
        ):
            raise ValueError("maximum_edge_count must be a positive integer or None.")

    def to_payload(self) -> dict[str, object]:
        r1_payload: dict[str, int] | None = None
        if self.minimum_r1 is not None:
            r1_payload = {
                "numerator": self.minimum_r1.numerator,
                "denominator": self.minimum_r1.denominator,
            }
        return {
            "minimum_r1": r1_payload,
            "maximum_settling_time": self.maximum_settling_time,
            "maximum_error_energy": self.maximum_error_energy,
            "maximum_edge_count": self.maximum_edge_count,
        }


@dataclass(frozen=True, slots=True)
class TaskProfile:
    """Preset preference plus optional hard constraints; never a global score."""

    preset: TaskPreset = TaskPreset.BALANCED
    constraints: TaskConstraints = field(default_factory=TaskConstraints)
    version: str = TASK_PROFILE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.preset, TaskPreset):
            raise ValueError("preset must be a TaskPreset.")
        if self.version != TASK_PROFILE_VERSION:
            raise ValueError("Unexpected TaskProfile version.")

    def to_payload(self) -> dict[str, object]:
        return {
            "version": self.version,
            "preset": self.preset.value,
            "constraints": self.constraints.to_payload(),
            "selection_semantics": "pareto_filter_then_task_specific_lexicographic_or_minimax",
            "permanent_weighted_composite_score": False,
        }


@dataclass(frozen=True, slots=True)
class EvaluationBudget:
    """Auditable, method-independent candidate and strict-evaluation budgets."""

    generation_candidates: int = 10_000
    ranked_candidates: int = 1_000
    strict_evaluations: int = 100
    seeds: tuple[int, ...] = (0,)
    version: str = EVALUATION_BUDGET_VERSION

    def __post_init__(self) -> None:
        values = (
            self.generation_candidates,
            self.ranked_candidates,
            self.strict_evaluations,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("All evaluation-budget counts must be positive integers.")
        if not (
            self.generation_candidates
            >= self.ranked_candidates
            >= self.strict_evaluations
        ):
            raise ValueError(
                "Budget counts must satisfy generation >= ranked >= strict."
            )
        if (
            not self.seeds
            or len(self.seeds) != len(set(self.seeds))
            or any(type(seed) is not int or seed < 0 for seed in self.seeds)
        ):
            raise ValueError("seeds must be distinct non-negative integers.")
        if self.version != EVALUATION_BUDGET_VERSION:
            raise ValueError("Unexpected EvaluationBudget version.")

    def to_payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["seeds"] = list(self.seeds)
        return payload


@dataclass(frozen=True, slots=True)
class StrictObjectiveMetrics:
    """Authoritative formal objectives for one strictly evaluated topology."""

    edge_count: int
    survival_numerator: int
    survival_denominator: int
    settling_time: float
    worst_case_error_energy: float
    numerical_policy_version: str = NUMERICAL_POLICY_VERSION

    def __post_init__(self) -> None:
        if type(self.edge_count) is not int or self.edge_count <= 0:
            raise ValueError("edge_count must be a positive integer.")
        if (
            type(self.survival_numerator) is not int
            or type(self.survival_denominator) is not int
            or self.survival_denominator != self.edge_count
            or not 0 <= self.survival_numerator <= self.survival_denominator
        ):
            raise ValueError("Invalid exact single-edge survival fraction.")
        settling = _finite_non_negative(self.settling_time, field_name="settling_time")
        energy = _finite_non_negative(
            self.worst_case_error_energy,
            field_name="worst_case_error_energy",
        )
        if settling == 0.0 or energy == 0.0:
            raise ValueError("Strict settling time and energy must be positive.")
        if self.numerical_policy_version != NUMERICAL_POLICY_VERSION:
            raise ValueError("Strict metrics must use the frozen numerical policy.")

    @property
    def r1(self) -> Fraction:
        return Fraction(self.survival_numerator, self.survival_denominator)

    def to_payload(self) -> dict[str, object]:
        return {
            "edge_count": self.edge_count,
            "survival_numerator": self.survival_numerator,
            "survival_denominator": self.survival_denominator,
            "single_edge_failure_retention_R1": float(self.r1),
            "strict_settling_time_T_0.02_math": self.settling_time,
            "worst_case_error_energy_J_wc": self.worst_case_error_energy,
            "numerical_policy_version": self.numerical_policy_version,
        }


@dataclass(frozen=True, slots=True)
class PredictedObjectiveMetrics:
    """Non-authoritative predictions used only for ranking and screening."""

    r1: float
    settling_time: float
    worst_case_error_energy: float
    model_id: str
    uncertainty: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        r1 = _finite_non_negative(self.r1, field_name="r1")
        if r1 > 1.0:
            raise ValueError("Predicted r1 must lie in [0, 1].")
        for field_name, value in (
            ("settling_time", self.settling_time),
            ("worst_case_error_energy", self.worst_case_error_energy),
        ):
            if _finite_non_negative(value, field_name=field_name) == 0.0:
                raise ValueError(f"Predicted {field_name} must be positive.")
        if not self.model_id:
            raise ValueError("model_id must be non-empty.")
        if self.uncertainty is not None:
            if len(self.uncertainty) != 3:
                raise ValueError("uncertainty must contain R1, T, and J values.")
            for value in self.uncertainty:
                _finite_non_negative(value, field_name="uncertainty")


@dataclass(frozen=True, slots=True)
class CandidateProvenance:
    """Deterministic source and route metadata for a candidate."""

    route: str
    route_version: str
    seed: int
    parent_topology_ids: tuple[str, ...] = ()
    explanation_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.route or not self.route_version:
            raise ValueError("route and route_version must be non-empty.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if any(not is_full_sha256(value) for value in self.parent_topology_ids):
            raise ValueError("Every parent topology ID must be a complete SHA-256.")
        if len(self.parent_topology_ids) != len(set(self.parent_topology_ids)):
            raise ValueError("parent_topology_ids cannot contain duplicates.")
        if any(not tag for tag in self.explanation_tags):
            raise ValueError("explanation_tags cannot contain empty strings.")


@dataclass(frozen=True, slots=True)
class TopologyCandidate:
    """One generated canonical topology and its predicted/strict evidence."""

    topology_id: str
    readable_id: str
    condition: GenerationCondition
    canonical_edges: tuple[Edge, ...]
    provenance: CandidateProvenance
    predicted_metrics: PredictedObjectiveMetrics | None = None
    strict_metrics: StrictObjectiveMetrics | None = None

    def __post_init__(self) -> None:
        if not is_full_sha256(self.topology_id):
            raise ValueError("topology_id must be a lowercase complete SHA-256.")
        if not self.readable_id:
            raise ValueError("readable_id must be non-empty.")
        if len(self.canonical_edges) != self.condition.edge_budget:
            raise ValueError("candidate edge count does not match its fixed condition.")
        validation = validate_topology(
            self.condition.configuration,
            self.canonical_edges,
        )
        if not validation.is_root_reachable:
            raise ValueError("candidate must be root-reachable from OBS1.")
        identity = build_topology_identity(
            self.condition.configuration,
            self.canonical_edges,
        )
        if identity.canonical_edges != self.canonical_edges:
            raise ValueError("canonical_edges must be the layer-canonical representative.")
        if identity.topology_id != self.topology_id:
            raise ValueError("topology_id does not match the canonical topology identity.")
        if self.strict_metrics is not None and (
            self.strict_metrics.edge_count != self.condition.edge_budget
        ):
            raise ValueError("strict metric edge count does not match the condition.")


@dataclass(frozen=True, slots=True)
class LayeredLibraryResult:
    """Validated layered result returned by every generation route."""

    condition: GenerationCondition
    task_profile: TaskProfile
    budget: EvaluationBudget
    pareto_core_candidates: tuple[TopologyCandidate, ...]
    near_pareto_candidates: tuple[TopologyCandidate, ...]
    task_representatives: tuple[TopologyCandidate, ...]
    route: str
    route_version: str
    schema_version: str = LAYERED_LIBRARY_SCHEMA_VERSION
    pareto_policy_version: str = PARETO_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != LAYERED_LIBRARY_SCHEMA_VERSION:
            raise ValueError("Unexpected layered-library schema version.")
        if self.pareto_policy_version != PARETO_POLICY_VERSION:
            raise ValueError("Layered results must inherit the frozen Pareto policy.")
        if not self.route or not self.route_version:
            raise ValueError("route and route_version must be non-empty.")
        layers = (
            self.pareto_core_candidates,
            self.near_pareto_candidates,
            self.task_representatives,
        )
        all_candidates = tuple(candidate for layer in layers for candidate in layer)
        if any(candidate.condition != self.condition for candidate in all_candidates):
            raise ValueError("Every result candidate must match the requested condition.")
        strict_layers = self.pareto_core_candidates + self.near_pareto_candidates
        if any(candidate.strict_metrics is None for candidate in strict_layers):
            raise ValueError("Pareto and near-Pareto labels require strict metrics.")
        core_ids = {candidate.topology_id for candidate in self.pareto_core_candidates}
        near_ids = {candidate.topology_id for candidate in self.near_pareto_candidates}
        if len(core_ids) != len(self.pareto_core_candidates):
            raise ValueError("Pareto core contains duplicate topology IDs.")
        if len(near_ids) != len(self.near_pareto_candidates):
            raise ValueError("near-Pareto layer contains duplicate topology IDs.")
        if core_ids & near_ids:
            raise ValueError("Pareto and near-Pareto layers must be disjoint.")
        high_quality_ids = core_ids | near_ids
        if any(
            candidate.topology_id not in high_quality_ids
            for candidate in self.task_representatives
        ):
            raise ValueError("Task representatives must come from the high-quality layers.")


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """Fully validated request passed to a generation route."""

    condition: GenerationCondition
    task_profile: TaskProfile
    budget: EvaluationBudget
    protocol_version: str = CROSS_SCALE_PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if self.protocol_version != CROSS_SCALE_PROTOCOL_VERSION:
            raise ValueError("Unexpected cross-scale protocol version.")
        maximum_edges = self.task_profile.constraints.maximum_edge_count
        if maximum_edges is not None and self.condition.edge_budget > maximum_edges:
            raise ValueError("The fixed edge budget violates the TaskProfile constraint.")


class ConditionalGenerator(Protocol):
    """Common callable surface for rule, ML, fusion, and baseline routes."""

    def generate(self, request: GenerationRequest) -> LayeredLibraryResult:
        """Generate one validated layered result."""


def generate_library(
    node_count: int,
    configuration: OODAConfiguration,
    edge_budget: int,
    task_profile: TaskProfile | None = None,
    budget: EvaluationBudget | None = None,
    *,
    generator: ConditionalGenerator,
) -> LayeredLibraryResult:
    """Run any route through the same stable conditional-generation contract."""

    if generator is None:
        raise ValueError("A concrete generation route is required.")
    request = GenerationRequest(
        condition=GenerationCondition(node_count, configuration, edge_budget),
        task_profile=task_profile or TaskProfile(),
        budget=budget or EvaluationBudget(),
    )
    result = generator.generate(request)
    if not isinstance(result, LayeredLibraryResult):
        raise TypeError("A generation route must return LayeredLibraryResult.")
    if (
        result.condition != request.condition
        or result.task_profile != request.task_profile
        or result.budget != request.budget
    ):
        raise ValueError("Generation result metadata does not match the request.")
    return result


def protocol_payload() -> dict[str, object]:
    """Return the deterministic machine-readable Step55 protocol."""

    return {
        "protocol_version": CROSS_SCALE_PROTOCOL_VERSION,
        "layered_library_schema_version": LAYERED_LIBRARY_SCHEMA_VERSION,
        "task_profile_version": TASK_PROFILE_VERSION,
        "evaluation_budget_version": EVALUATION_BUDGET_VERSION,
        "normal_interface": (
            "generate_library(n, config, edge_budget, task_profile=None, budget=..., "
            "generator=route)"
        ),
        "condition_fields": ["node_count", "ooda_configuration", "edge_budget"],
        "condition_scope": "fixed_n_configuration_and_edge_budget",
        "quality_layers": [
            "pareto_core_candidates",
            "near_pareto_candidates",
            "task_representatives",
        ],
        "task_presets": [preset.value for preset in TaskPreset],
        "task_constraints": [
            "minimum_r1",
            "maximum_settling_time",
            "maximum_error_energy",
            "maximum_edge_count",
        ],
        "objectives": [
            {"field": "edge_count", "direction": "minimize", "comparison": "exact"},
            {"field": "R1", "direction": "maximize", "comparison": "exact_fraction"},
            {
                "field": "T_0.02_math",
                "direction": "minimize",
                "comparison": NUMERICAL_POLICY_VERSION,
            },
            {
                "field": "J_wc",
                "direction": "minimize",
                "comparison": NUMERICAL_POLICY_VERSION,
            },
        ],
        "pareto_policy_version": PARETO_POLICY_VERSION,
        "prediction_authority": "ranking_and_screening_only",
        "strict_evaluator_is_final_authority": True,
        "permanent_weighted_composite_score_allowed": False,
        "required_identity": "full_lowercase_sha256_topology_id",
        "routes": ["rule_only", "ml_only", "fusion"],
        "minimum_baselines": [
            "legal_random",
            "step53_historical_diversity_selector",
            "structural_or_spectral_heuristic",
            "audited_multiobjective_evolutionary",
            "rule_only",
            "ml_only",
        ],
        "fairness_keys": [
            "condition",
            "allowed_edges",
            "strict_evaluator",
            "strict_evaluations",
            "seed",
        ],
        "ground_truth_scales": [4, 5, 6, 7],
        "eight_node_status": "revealed_retrospective_development_benchmark",
        "global_eight_node_pareto_claim_allowed": False,
        "prospective_requires_preregistration": True,
    }


__all__ = [
    "CROSS_SCALE_PROTOCOL_VERSION",
    "EVALUATION_BUDGET_VERSION",
    "LAYERED_LIBRARY_SCHEMA_VERSION",
    "TASK_PROFILE_VERSION",
    "CandidateProvenance",
    "ConditionalGenerator",
    "EvaluationBudget",
    "GenerationCondition",
    "GenerationRequest",
    "LayeredLibraryResult",
    "PredictedObjectiveMetrics",
    "StrictObjectiveMetrics",
    "TaskConstraints",
    "TaskPreset",
    "TaskProfile",
    "TopologyCandidate",
    "generate_library",
    "is_full_sha256",
    "protocol_payload",
]
