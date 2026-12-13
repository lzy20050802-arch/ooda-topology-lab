"""Deterministic target-free candidate generation and Step55 rule baselines.

The generators in this module never inspect R1, settling time, energy, Pareto,
or near-Pareto labels.  They share the same fixed ``(n, configuration, m)``
condition and return canonical, root-reachable identities suitable for later
strict evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Final, Iterable, Literal, Sequence

from ooda_topology.core import (
    Edge,
    LAYER_ORDER,
    build_topology_identity,
    generate_allowed_edges,
    is_root_reachable,
)
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.property_discovery.graph_features import (
    compute_scalar_topology_features,
)


BASELINE_GENERATOR_VERSION: Final[str] = "cross-scale-baselines-1.0.0"
RULE_FEATURE_VERSION: Final[str] = "step50-frozen-rule-features-1.0.0"

GeneratorRoute = Literal["legal_random", "rule_guided"]

_RULE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "root_outgoing_edge_share",
    "root_distance_max",
    "grounded_offdiagonal_frobenius_per_sqrt_follower",
    "root_distance_mean",
    "grounded_inverse_frobenius_per_sqrt_follower",
    "grounded_condition_number_2",
    "grounded_symmetric_part_eigen_min",
    "grounded_singular_min",
    "grounded_inverse_norm_2",
    "follower_out_degree_mean",
)


@dataclass(frozen=True, slots=True)
class GeneratedStructure:
    """One unique layer-canonical target-free candidate."""

    topology_id: str
    canonical_edges: tuple[Edge, ...]
    route: GeneratorRoute
    seed: int
    attempt_index: int
    explanation_tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidateBatch:
    """Auditable output of one deterministic generation call."""

    condition: GenerationCondition
    route: GeneratorRoute
    seed: int
    requested_count: int
    attempted_count: int
    candidates: tuple[GeneratedStructure, ...]
    version: str = BASELINE_GENERATOR_VERSION

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if type(self.requested_count) is not int or self.requested_count <= 0:
            raise ValueError("requested_count must be a positive integer.")
        if len(self.candidates) != self.requested_count:
            raise ValueError("Candidate batch did not satisfy its requested count.")
        if self.attempted_count < self.requested_count:
            raise ValueError("attempted_count cannot be smaller than requested_count.")
        ids = tuple(candidate.topology_id for candidate in self.candidates)
        if len(ids) != len(set(ids)):
            raise ValueError("Candidate batch contains duplicate canonical identities.")
        for candidate in self.candidates:
            if candidate.route != self.route or candidate.seed != self.seed:
                raise ValueError("Candidate provenance differs from its batch.")
            if len(candidate.canonical_edges) != self.condition.edge_budget:
                raise ValueError("Candidate edge count differs from the condition.")
            if not is_root_reachable(
                self.condition.configuration,
                candidate.canonical_edges,
            ):
                raise ValueError("Generated candidate is not root reachable.")


@dataclass(frozen=True, slots=True)
class RuleFeatureRecord:
    """The ten frozen Step50 target-free controls for one candidate."""

    topology_id: str
    root_outgoing_edge_share: float
    root_distance_max: float
    grounded_offdiagonal_frobenius_per_sqrt_follower: float
    root_distance_mean: float
    grounded_inverse_frobenius_per_sqrt_follower: float
    grounded_condition_number_2: float
    grounded_symmetric_part_eigen_min: float
    grounded_singular_min: float
    grounded_inverse_norm_2: float
    follower_out_degree_mean: float
    feature_version: str = RULE_FEATURE_VERSION


def _condition_key(condition: GenerationCondition) -> str:
    return (
        f"{condition.configuration_id}|{condition.configuration.configuration_tuple}|"
        f"{condition.edge_budget}"
    )


def _stable_digest(*parts: object) -> bytes:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return sha256(payload).digest()


def _edge_hash_order(
    condition: GenerationCondition,
    *,
    seed: int,
    attempt_index: int,
) -> tuple[Edge, ...]:
    allowed = generate_allowed_edges(condition.configuration)
    key = _condition_key(condition)
    return tuple(
        edge
        for _, _, edge in sorted(
            (
                _stable_digest(key, seed, attempt_index, index),
                index,
                edge,
            )
            for index, edge in enumerate(allowed)
        )
    )


def _canonical_candidate(
    condition: GenerationCondition,
    edges: Iterable[Edge],
    *,
    route: GeneratorRoute,
    seed: int,
    attempt_index: int,
    explanation_tags: tuple[str, ...],
) -> GeneratedStructure | None:
    if not is_root_reachable(condition.configuration, edges):
        return None
    identity = build_topology_identity(condition.configuration, edges)
    return GeneratedStructure(
        topology_id=identity.topology_id,
        canonical_edges=identity.canonical_edges,
        route=route,
        seed=seed,
        attempt_index=attempt_index,
        explanation_tags=explanation_tags,
    )


def _chain_arborescence(
    condition: GenerationCondition,
    *,
    seed: int,
    attempt_index: int,
) -> tuple[Edge, ...]:
    configuration = condition.configuration
    key = _condition_key(condition)
    ordered_followers: list[str] = []
    for layer in LAYER_ORDER:
        nodes = tuple(
            node
            for node in configuration.nodes_by_layer[layer]
            if node != configuration.root_node
        )
        ordered_followers.extend(
            sorted(
                nodes,
                key=lambda node: _stable_digest(
                    key,
                    seed,
                    attempt_index,
                    "node-order",
                    node,
                ),
            )
        )
    desired_root_edges = 1 + (
        attempt_index % min(len(ordered_followers), condition.edge_budget)
    )
    root_targets = {ordered_followers[0]}
    root_targets.update(
        sorted(
            ordered_followers[1:],
            key=lambda node: _stable_digest(
                key,
                seed,
                attempt_index,
                "root-tier",
                node,
            ),
        )[: desired_root_edges - 1]
    )
    allowed = set(generate_allowed_edges(configuration))
    reached = [configuration.root_node]
    edges: list[Edge] = []
    for target in ordered_followers:
        eligible = [
            source
            for source in reached
            if (source, target) in allowed
            and (source != configuration.root_node or target in root_targets)
        ]
        if not eligible:
            eligible = [configuration.root_node]
        parent = min(
            eligible,
            key=lambda source: _stable_digest(
                key,
                seed,
                attempt_index,
                "tree-parent",
                source,
                target,
            ),
        )
        edges.append((parent, target))
        reached.append(target)
    return tuple(edges)


def _rule_guided_edges(
    condition: GenerationCondition,
    *,
    seed: int,
    attempt_index: int,
) -> tuple[tuple[Edge, ...], tuple[str, ...]]:
    tree = _chain_arborescence(
        condition,
        seed=seed,
        attempt_index=attempt_index,
    )
    remaining_count = condition.edge_budget - len(tree)
    if remaining_count == 0:
        return tree, ("root_depth_tier", "minimum_arborescence")
    configuration = condition.configuration
    root = configuration.root_node
    tree_set = set(tree)
    variants = ("root_backbone", "internal_redundancy", "skip_forward", "diversity")
    variant = variants[attempt_index % len(variants)]
    key = _condition_key(condition)

    def priority(item: tuple[int, Edge]) -> tuple[object, ...]:
        index, edge = item
        source, target = edge
        source_layer = LAYER_ORDER.index(source[:3])
        target_layer = LAYER_ORDER.index(target[:3])
        jump = target_layer - source_layer
        random_key = _stable_digest(
            key,
            seed,
            attempt_index,
            "extra-edge",
            index,
        )
        if variant == "root_backbone":
            return (source != root, -jump, random_key, index)
        if variant == "internal_redundancy":
            return (source == root, jump == 0, random_key, index)
        if variant == "skip_forward":
            return (-jump, source != root, random_key, index)
        return (random_key, index)

    eligible = [
        (index, edge)
        for index, edge in enumerate(generate_allowed_edges(configuration))
        if edge not in tree_set
    ]
    extras = tuple(edge for _, edge in sorted(eligible, key=priority)[:remaining_count])
    return tree + extras, ("root_depth_tier", variant)


def generate_candidate_batch(
    condition: GenerationCondition,
    *,
    route: GeneratorRoute,
    count: int,
    seed: int,
    maximum_attempt_factor: int = 500,
) -> CandidateBatch:
    """Generate exactly ``count`` unique canonical legal candidates.

    ``legal_random`` is rejection sampling from a deterministic pseudo-random
    ordering of fixed-size allowed-edge subsets.  ``rule_guided`` starts from
    a randomized layer-valid arborescence, preserves root-depth/root-broadcast
    tiers, and spends remaining edges on one interpretable structural control.
    Neither route uses a true objective or quality label.
    """

    if route not in {"legal_random", "rule_guided"}:
        raise ValueError("Unknown baseline generation route.")
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if type(maximum_attempt_factor) is not int or maximum_attempt_factor <= 0:
        raise ValueError("maximum_attempt_factor must be a positive integer.")
    selected: dict[str, GeneratedStructure] = {}
    maximum_attempts = count * maximum_attempt_factor
    attempt_index = 0
    while len(selected) < count and attempt_index < maximum_attempts:
        if route == "legal_random":
            edges = _edge_hash_order(
                condition,
                seed=seed,
                attempt_index=attempt_index,
            )[: condition.edge_budget]
            tags = ("fixed_size_rejection_sample",)
        else:
            edges, tags = _rule_guided_edges(
                condition,
                seed=seed,
                attempt_index=attempt_index,
            )
        candidate = _canonical_candidate(
            condition,
            edges,
            route=route,
            seed=seed,
            attempt_index=attempt_index,
            explanation_tags=tags,
        )
        if candidate is not None:
            selected.setdefault(candidate.topology_id, candidate)
        attempt_index += 1
    if len(selected) != count:
        raise RuntimeError(
            "Unable to construct the requested number of unique canonical candidates "
            f"after {maximum_attempts} deterministic attempts; obtained {len(selected)}."
        )
    candidates = tuple(selected.values())
    return CandidateBatch(
        condition=condition,
        route=route,
        seed=seed,
        requested_count=count,
        attempted_count=attempt_index,
        candidates=candidates,
    )


def compute_rule_feature_records(
    condition: GenerationCondition,
    candidates: Sequence[GeneratedStructure],
) -> tuple[RuleFeatureRecord, ...]:
    """Compute exactly the ten frozen Step50 controls without targets."""

    ids = tuple(candidate.topology_id for candidate in candidates)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("candidates must be non-empty and identity-unique.")
    records: list[RuleFeatureRecord] = []
    for candidate in candidates:
        if len(candidate.canonical_edges) != condition.edge_budget:
            raise ValueError("A candidate differs from the fixed condition.")
        features = compute_scalar_topology_features(
            condition.configuration,
            candidate.canonical_edges,
        )
        if any(name not in features for name in _RULE_FEATURE_NAMES):
            raise RuntimeError("Frozen Step50 feature extraction is incomplete.")
        records.append(
            RuleFeatureRecord(
                topology_id=candidate.topology_id,
                **{name: float(features[name]) for name in _RULE_FEATURE_NAMES},
            )
        )
    return tuple(records)


def rank_legal_random(
    candidates: Sequence[GeneratedStructure],
    *,
    seed: int,
) -> tuple[str, ...]:
    """Return a deterministic target-free random baseline ordering."""

    ids = tuple(candidate.topology_id for candidate in candidates)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("candidates must be non-empty and identity-unique.")
    return tuple(
        sorted(ids, key=lambda topology_id: (_stable_digest(seed, topology_id), topology_id))
    )


def rank_rule_only(
    records: Sequence[RuleFeatureRecord],
) -> tuple[str, ...]:
    """Rank by round-robin frozen selectors, never a weighted composite score."""

    feature_by_id = {record.topology_id: record for record in records}
    if not records or len(feature_by_id) != len(records):
        raise ValueError("records must be non-empty and identity-unique.")

    def key(record: RuleFeatureRecord, selector: str) -> tuple[float | str, ...]:
        if selector == "inverse_frobenius":
            return (
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.grounded_condition_number_2,
                record.topology_id,
            )
        if selector == "condition":
            return (
                record.grounded_condition_number_2,
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.topology_id,
            )
        if selector == "symmetric_certificate":
            return (
                -record.grounded_symmetric_part_eigen_min,
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.topology_id,
            )
        if selector == "singular_strength":
            return (
                -record.grounded_singular_min,
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.topology_id,
            )
        if selector == "root_depth":
            return (
                record.root_distance_max,
                record.root_distance_mean,
                record.topology_id,
            )
        if selector == "diversity":
            return (sha256(record.topology_id.encode("ascii")).hexdigest(),)
        raise ValueError(f"Unknown frozen selector: {selector}")

    selectors = (
        "inverse_frobenius",
        "condition",
        "symmetric_certificate",
        "singular_strength",
        "root_depth",
        "diversity",
    )
    queues = {
        selector: list(sorted(records, key=lambda item: key(item, selector)))
        for selector in selectors
    }
    positions = {selector: 0 for selector in selectors}
    ranked: list[str] = []
    seen: set[str] = set()
    while len(ranked) < len(records):
        progressed = False
        for selector in selectors:
            queue = queues[selector]
            position = positions[selector]
            while position < len(queue) and queue[position].topology_id in seen:
                position += 1
            positions[selector] = position
            if position < len(queue):
                topology_id = queue[position].topology_id
                positions[selector] += 1
                seen.add(topology_id)
                ranked.append(topology_id)
                progressed = True
        if not progressed:
            raise RuntimeError("Rule ranking stalled before covering every candidate.")
    return tuple(ranked)


def rank_step53_historical(
    records: Sequence[RuleFeatureRecord],
) -> tuple[str, ...]:
    """Adapt the frozen Step53 within-stratum selector allocation.

    The original eight-node cohort used 5 inverse-Frobenius, 2 condition,
    2 symmetric-certificate, 1 singular-strength, and 2 diversity selections
    per structural stratum.  Here the same allocation is replayed on generic
    fixed-condition candidates; it does not reuse revealed eight-node labels.
    """

    feature_by_id = {record.topology_id: record for record in records}
    if not records or len(feature_by_id) != len(records):
        raise ValueError("records must be non-empty and identity-unique.")
    strata: dict[tuple[float, int], list[RuleFeatureRecord]] = {}
    for record in records:
        strata.setdefault(
            (record.root_outgoing_edge_share, int(record.root_distance_max)),
            [],
        ).append(record)

    def selector_key(
        record: RuleFeatureRecord,
        selector: str,
    ) -> tuple[float | str, ...]:
        if selector == "inverse_frobenius":
            return (
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.grounded_condition_number_2,
                record.topology_id,
            )
        if selector == "condition":
            return (
                record.grounded_condition_number_2,
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.topology_id,
            )
        if selector == "symmetric_certificate":
            return (
                -record.grounded_symmetric_part_eigen_min,
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.topology_id,
            )
        if selector == "singular_strength":
            return (
                -record.grounded_singular_min,
                record.grounded_inverse_frobenius_per_sqrt_follower,
                record.topology_id,
            )
        if selector == "diversity":
            return (sha256(record.topology_id.encode("ascii")).hexdigest(),)
        raise ValueError(f"Unknown Step53 selector: {selector}")

    plan = (
        ("inverse_frobenius", 5),
        ("condition", 2),
        ("symmetric_certificate", 2),
        ("singular_strength", 1),
        ("diversity", 2),
    )
    per_stratum: list[list[str]] = []
    for stratum in sorted(strata):
        group = strata[stratum]
        selected: list[str] = []
        seen: set[str] = set()
        for selector, count in plan:
            ordered = sorted(group, key=lambda item: selector_key(item, selector))
            for record in ordered[:count]:
                if record.topology_id not in seen:
                    seen.add(record.topology_id)
                    selected.append(record.topology_id)
        for record in sorted(
            group,
            key=lambda item: selector_key(item, "inverse_frobenius"),
        ):
            if record.topology_id not in seen:
                seen.add(record.topology_id)
                selected.append(record.topology_id)
        per_stratum.append(selected)
    ranked: list[str] = []
    maximum_length = max(map(len, per_stratum))
    for position in range(maximum_length):
        ranked.extend(
            group[position]
            for group in per_stratum
            if position < len(group)
        )
    return tuple(ranked)


__all__ = [
    "BASELINE_GENERATOR_VERSION",
    "RULE_FEATURE_VERSION",
    "CandidateBatch",
    "GeneratedStructure",
    "GeneratorRoute",
    "RuleFeatureRecord",
    "compute_rule_feature_records",
    "generate_candidate_batch",
    "rank_legal_random",
    "rank_rule_only",
    "rank_step53_historical",
]
