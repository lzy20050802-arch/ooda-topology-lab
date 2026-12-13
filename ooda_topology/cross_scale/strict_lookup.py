"""Read-only strict replay evaluation against the sealed 4--7 libraries."""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Final, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ooda_topology.cross_scale.ground_truth import (
    SOURCE_COLUMNS,
    GroundTruthCondition,
    discover_ground_truth_conditions,
)
from ooda_topology.cross_scale.protocol import (
    GenerationCondition,
    StrictObjectiveMetrics,
    is_full_sha256,
)
from ooda_topology.cross_scale.replay import (
    CompactReplayTruth,
    ReplayEvaluation,
    StrictEvaluatedCandidate,
    evaluate_compact_ranked_replay,
)
from ooda_topology.cross_scale.replay_truth import load_compact_replay_truth


STRICT_REPLAY_LOOKUP_VERSION: Final[str] = "strict-replay-lookup-1.0.0"


@dataclass(frozen=True, slots=True)
class FormalStrictMetricIndex:
    """One fixed-condition in-memory view of sealed strict metrics."""

    condition: GenerationCondition
    topology_count: int
    strict_frame: pd.DataFrame

    def __post_init__(self) -> None:
        if len(self.strict_frame) != self.topology_count:
            raise ValueError("Strict metric index coverage is incomplete.")
        if self.strict_frame.index.name != "topology_id" or not self.strict_frame.index.is_unique:
            raise ValueError("Strict metric index identities are invalid.")

    def lookup(
        self,
        ranked_topology_ids: Sequence[str],
    ) -> tuple[StrictEvaluatedCandidate, ...]:
        requested = tuple(ranked_topology_ids)
        if (
            not requested
            or len(requested) != len(set(requested))
            or any(not is_full_sha256(topology_id) for topology_id in requested)
        ):
            raise ValueError(
                "ranked_topology_ids must be non-empty unique SHA-256 values."
            )
        missing = tuple(
            topology_id for topology_id in requested if topology_id not in self.strict_frame.index
        )
        if missing:
            raise RuntimeError(
                f"{len(missing)} generated identities are absent from sealed formal truth."
            )
        evaluated: list[StrictEvaluatedCandidate] = []
        for topology_id in requested:
            row = self.strict_frame.loc[topology_id]
            denominator = int(row["single_edge_survival_total"])
            if denominator != self.condition.edge_budget:
                raise RuntimeError("Formal R1 denominator differs from fixed edge budget.")
            evaluated.append(
                StrictEvaluatedCandidate(
                    topology_id=topology_id,
                    metrics=StrictObjectiveMetrics(
                        edge_count=self.condition.edge_budget,
                        survival_numerator=int(row["single_edge_survive_count"]),
                        survival_denominator=denominator,
                        settling_time=float(row["settling_time_math_eps_0_02"]),
                        worst_case_error_energy=float(row["worst_case_error_energy"]),
                    ),
                )
            )
        return tuple(evaluated)


def resolve_ground_truth_condition(
    project_root: str | Path,
    condition: GenerationCondition,
) -> GroundTruthCondition:
    """Resolve one protocol condition to its sealed 4--7 source partition."""

    if condition.node_count not in {4, 5, 6, 7}:
        raise ValueError("Formal replay lookup supports only node counts 4--7.")
    matches = tuple(
        item
        for item in discover_ground_truth_conditions(project_root, condition.node_count)
        if item.configuration_id == condition.configuration_id
        and item.edge_budget == condition.edge_budget
    )
    if len(matches) != 1:
        raise ValueError(
            "The requested condition is absent from the sealed ground-truth library."
        )
    return matches[0]


def _strict_source_frame(condition: GroundTruthCondition) -> pd.DataFrame:
    columns = ("topology_id",) + SOURCE_COLUMNS
    if condition.node_count <= 6:
        columns = ("topology_id", "configuration_id", "edge_count") + SOURCE_COLUMNS
    tables = [pq.ParquetFile(path).read(columns=columns) for path in condition.source_files]
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    frame = table.to_pandas()
    if condition.node_count <= 6:
        frame = frame.loc[
            (frame["configuration_id"].astype(str) == condition.configuration_id)
            & (frame["edge_count"].astype(int) == condition.edge_budget)
        ].drop(columns=["configuration_id", "edge_count"])
    if len(frame) != condition.topology_count:
        raise RuntimeError("Strict replay source coverage differs from formal discovery.")
    if condition.node_count == 7:
        frame["topology_id"] = frame["topology_id"].map(bytes.hex)
    else:
        frame["topology_id"] = frame["topology_id"].astype(str)
    if frame["topology_id"].duplicated().any():
        raise RuntimeError("Formal fixed-condition topology identities are not unique.")
    return frame


def lookup_formal_strict_metrics(
    project_root: str | Path,
    condition: GenerationCondition,
    ranked_topology_ids: Sequence[str],
) -> tuple[StrictEvaluatedCandidate, ...]:
    """Return strict metrics in requested order, failing on any missing identity."""

    return load_formal_strict_metric_index(project_root, condition).lookup(
        ranked_topology_ids
    )


def load_formal_strict_metric_index(
    project_root: str | Path,
    condition: GenerationCondition,
) -> FormalStrictMetricIndex:
    """Load one sealed fixed-condition strict metric table exactly once."""

    formal = resolve_ground_truth_condition(project_root, condition)
    source = _strict_source_frame(formal).set_index("topology_id")
    if not source.index.is_unique:
        raise RuntimeError("Formal fixed-condition topology identities are not unique.")
    if not (source["single_edge_survival_total"].astype(int) == condition.edge_budget).all():
        raise RuntimeError("Formal R1 denominator differs from fixed edge budget.")
    return FormalStrictMetricIndex(
        condition=condition,
        topology_count=formal.topology_count,
        strict_frame=source,
    )


def load_condition_compact_truth(
    project_root: str | Path,
    condition: GenerationCondition,
) -> CompactReplayTruth:
    """Load one compact evaluator truth without exposing labels to a ranker."""

    root = Path(project_root).resolve()
    high_quality = pd.read_parquet(
        root
        / "data/topology_library/step55_compact_replay_truth_v1/"
        "high_quality_topologies.parquet"
    )
    condition_index = pd.read_parquet(
        root
        / "data/topology_library/step55_compact_replay_truth_v1/"
        "condition_index.parquet"
    )
    selected_index = condition_index.loc[
        (condition_index["node_count"] == condition.node_count)
        & (condition_index["configuration_id"].astype(str) == condition.configuration_id)
        & (condition_index["edge_budget"] == condition.edge_budget)
    ]
    if len(selected_index) != 1:
        raise ValueError("Compact replay truth does not contain exactly one condition row.")
    return load_compact_replay_truth(high_quality, selected_index)


def evaluate_formal_ranked_prefix(
    project_root: str | Path,
    condition: GenerationCondition,
    ranked_topology_ids: Sequence[str],
    *,
    strict_budget: int,
    budget_checkpoints: Sequence[int] | None = None,
) -> ReplayEvaluation:
    """Strictly evaluate only the permitted ranked prefix against compact truth."""

    ranked = tuple(ranked_topology_ids)
    if type(strict_budget) is not int or strict_budget <= 0 or strict_budget > len(ranked):
        raise ValueError("strict_budget must be positive and not exceed the ranking.")
    evaluated = lookup_formal_strict_metrics(
        project_root,
        condition,
        ranked[:strict_budget],
    )
    truth = load_condition_compact_truth(project_root, condition)
    return evaluate_compact_ranked_replay(
        truth,
        evaluated,
        strict_budget=strict_budget,
        budget_checkpoints=budget_checkpoints,
    )


__all__ = [
    "STRICT_REPLAY_LOOKUP_VERSION",
    "FormalStrictMetricIndex",
    "evaluate_formal_ranked_prefix",
    "load_condition_compact_truth",
    "load_formal_strict_metric_index",
    "lookup_formal_strict_metrics",
    "resolve_ground_truth_condition",
]
