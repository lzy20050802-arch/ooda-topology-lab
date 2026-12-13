"""Mechanical leakage checks for progressive-size cross-scale evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Iterable, Literal

from ooda_topology.cross_scale.protocol import is_full_sha256


LEAKAGE_POLICY_VERSION: Final[str] = "cross-scale-leakage-policy-1.0.0"
FORBIDDEN_TARGET_DERIVED_FEATURES: Final[frozenset[str]] = frozenset(
    {
        "single_edge_survive_count",
        "single_edge_survival_total",
        "single_edge_survival_rate",
        "settling_time_math_eps_0_02",
        "worst_case_error_energy",
        "is_config_pareto",
        "is_node_size_global_pareto",
        "is_candidate_cohort_pareto",
        "is_near_pareto",
        "pareto_rank",
        "task_regret",
    }
)


@dataclass(frozen=True, slots=True)
class SampleIdentity:
    """Identity and all known equivalence/derivation groups for one sample."""

    topology_id: str
    node_count: int
    configuration_id: str
    group_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not is_full_sha256(self.topology_id):
            raise ValueError("topology_id must be a complete lowercase SHA-256.")
        if type(self.node_count) is not int or self.node_count < 4:
            raise ValueError("node_count must be an integer of at least four.")
        if not self.configuration_id:
            raise ValueError("configuration_id must be non-empty.")
        if not self.group_ids or any(not value for value in self.group_ids):
            raise ValueError("group_ids must contain non-empty stable group identities.")
        if len(self.group_ids) != len(set(self.group_ids)):
            raise ValueError("group_ids cannot contain duplicates.")


@dataclass(frozen=True, slots=True)
class SplitLeakageAudit:
    """Successful mechanical audit for one train/evaluation split."""

    train_count: int
    evaluation_count: int
    train_node_counts: tuple[int, ...]
    evaluation_node_counts: tuple[int, ...]
    topology_overlap_count: int
    group_overlap_count: int
    forbidden_feature_count: int
    split_kind: str
    policy_version: str = LEAKAGE_POLICY_VERSION


def validate_progressive_split(
    train_samples: Iterable[SampleIdentity],
    evaluation_samples: Iterable[SampleIdentity],
    *,
    feature_columns: Iterable[str],
    split_kind: Literal["prospective", "retrospective"],
) -> SplitLeakageAudit:
    """Reject identity/group/target leakage and invalid scale direction."""

    train = tuple(train_samples)
    evaluation = tuple(evaluation_samples)
    if not train or not evaluation:
        raise ValueError("Both train and evaluation splits must be non-empty.")
    if split_kind not in {"prospective", "retrospective"}:
        raise ValueError("split_kind must be prospective or retrospective.")
    train_ids = {sample.topology_id for sample in train}
    evaluation_ids = {sample.topology_id for sample in evaluation}
    if len(train_ids) != len(train) or len(evaluation_ids) != len(evaluation):
        raise ValueError("Each split must contain unique topology identities.")
    topology_overlap = train_ids & evaluation_ids
    if topology_overlap:
        raise ValueError("Topology identity leakage detected across the split.")
    train_groups = {group for sample in train for group in sample.group_ids}
    evaluation_groups = {group for sample in evaluation for group in sample.group_ids}
    group_overlap = train_groups & evaluation_groups
    if group_overlap:
        raise ValueError("Equivalence or derivation-group leakage detected.")
    train_scales = tuple(sorted({sample.node_count for sample in train}))
    evaluation_scales = tuple(sorted({sample.node_count for sample in evaluation}))
    if max(train_scales) >= min(evaluation_scales):
        raise ValueError("Progressive-size evaluation must train only on smaller scales.")
    features = tuple(feature_columns)
    if len(features) != len(set(features)):
        raise ValueError("feature_columns cannot contain duplicates.")
    forbidden = set(features) & FORBIDDEN_TARGET_DERIVED_FEATURES
    if forbidden:
        raise ValueError(
            "Target-derived feature leakage detected: " + ", ".join(sorted(forbidden))
        )
    return SplitLeakageAudit(
        train_count=len(train),
        evaluation_count=len(evaluation),
        train_node_counts=train_scales,
        evaluation_node_counts=evaluation_scales,
        topology_overlap_count=0,
        group_overlap_count=0,
        forbidden_feature_count=0,
        split_kind=split_kind,
    )


def leakage_policy_payload() -> dict[str, object]:
    return {
        "policy_version": LEAKAGE_POLICY_VERSION,
        "primary_split_axis": "node_count",
        "requires_train_scales_strictly_smaller": True,
        "identity_overlap_allowed": False,
        "equivalence_or_derivation_group_overlap_allowed": False,
        "required_group_types": [
            "layer_preserving_isomorphism",
            "performance_core_equivalence",
            "direct_derivation_family",
        ],
        "forbidden_target_derived_features": sorted(FORBIDDEN_TARGET_DERIVED_FEATURES),
        "known_replay_plan": ["4-5_to_6", "4-6_to_7"],
        "eight_node_interpretation": "retrospective_only_if_step53_or_54_used",
    }


__all__ = [
    "FORBIDDEN_TARGET_DERIVED_FEATURES",
    "LEAKAGE_POLICY_VERSION",
    "SampleIdentity",
    "SplitLeakageAudit",
    "leakage_policy_payload",
    "validate_progressive_split",
]
