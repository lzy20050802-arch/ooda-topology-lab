"""Step56 M56.2 library-first fault reconfiguration.

This implementation is an adapter over the sealed Step55 layered-library query
surface and the frozen Step56 M56.1 fault protocol.  It intentionally does not
redefine either contract.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
from typing import Final, Iterable, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from ooda_topology.core import (
    Edge,
    OODAConfiguration,
    build_configuration_id,
    layer_of_node,
)
from ooda_topology.core.identity import normalize_edges
from ooda_topology.cross_scale.library_query import (
    QUALITY_LAYERS,
    query_layered_library,
)
from ooda_topology.cross_scale.strict_core_evaluator import (
    evaluate_core_objectives,
)
from ooda_topology.reconfiguration.protocol import (
    FaultScenario,
    ReconfigurationCandidate,
    ReconfigurationRequest,
    build_candidate,
)
from ooda_topology.search.performance_core_factorization import (
    universal_core_edges,
)


M56_2_ENGINE_VERSION: Final[str] = "library-first-reconfiguration-1.1.4"
EXPECTED_STEP55_TOPOLOGY_COUNT: Final[int] = 42_327
EXPECTED_STEP55_CONDITION_COUNT: Final[int] = 925
STEP55_AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step55_unified_4_9_library_formal_v1_audit.json"
)
STEP55_LIBRARY_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step55_unified_4_9_v1/layered_topologies.parquet"
)
STEP55_CONDITION_INDEX_RELATIVE_PATH: Final[str] = (
    "data/topology_library/step55_unified_4_9_v1/condition_index.parquet"
)
METHOD_LIBRARY_FIRST: Final[str] = "library_first"
METHOD_NEAREST_LIBRARY: Final[str] = "nearest_library_topology"
METHOD_ADD_ONLY: Final[str] = "add_edges_only_repair"
METHOD_FROM_SCRATCH: Final[str] = "from_scratch_same_budget_search"
METHOD_RANDOM: Final[str] = "legal_random_reconfiguration"
METHODS: Final[tuple[str, ...]] = (
    METHOD_LIBRARY_FIRST,
    METHOD_NEAREST_LIBRARY,
    METHOD_ADD_ONLY,
    METHOD_FROM_SCRATCH,
    METHOD_RANDOM,
)


@dataclass(frozen=True, slots=True)
class StrictReconfigurationMetrics:
    edge_count: int
    survival_numerator: int
    survival_denominator: int
    r1: float
    settling_time: float
    worst_case_error_energy: float
    settling_interval_width: float
    strict_function_evaluations: int


@dataclass(frozen=True, slots=True)
class EvaluatedReconfiguration:
    method: str
    candidate: ReconfigurationCandidate
    metrics: StrictReconfigurationMetrics
    source_topology_id: str = ""
    source_quality_layer: str = ""
    source_evidence_scope: str = ""
    source_claim_scope: str = ""
    source_edge_budget: int | None = None
    structural_rank: int = 0
    strict_rank: int = 0
    is_pareto: bool = False
    fallback_generated: bool = False

    def to_row(self) -> dict[str, object]:
        return {
            "scenario_id": self.candidate.scenario.scenario_id,
            "failure_kind": self.candidate.scenario.failure_kind.value,
            "method": self.method,
            "topology_id": self.candidate.topology_id,
            "active_root": self.candidate.root_node,
            "source_topology_id": self.source_topology_id,
            "source_quality_layer": self.source_quality_layer,
            "source_evidence_scope": self.source_evidence_scope,
            "source_claim_scope": self.source_claim_scope,
            "source_edge_budget": self.source_edge_budget,
            "reconstruction_cost": self.candidate.reconstruction_cost,
            "added_edge_count": len(self.candidate.added_edges),
            "deleted_edge_count": len(self.candidate.deleted_edges),
            "edge_count": self.metrics.edge_count,
            "survival_numerator": self.metrics.survival_numerator,
            "survival_denominator": self.metrics.survival_denominator,
            "single_edge_failure_retention_R1": self.metrics.r1,
            "strict_settling_time_T_0.02_math": self.metrics.settling_time,
            "worst_case_error_energy_J_wc": (
                self.metrics.worst_case_error_energy
            ),
            "settling_interval_width": self.metrics.settling_interval_width,
            "strict_function_evaluations": (
                self.metrics.strict_function_evaluations
            ),
            "structural_rank": self.structural_rank,
            "strict_rank": self.strict_rank,
            "is_pareto": self.is_pareto,
            "fallback_generated": self.fallback_generated,
            "reconstructed_edges_json": json.dumps(
                [list(edge) for edge in self.candidate.reconstructed_edges],
                ensure_ascii=True,
                separators=(",", ":"),
            ),
            "engine_version": M56_2_ENGINE_VERSION,
        }


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def validate_step55_authority(project_root: str | Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    audit_path = root / STEP55_AUDIT_RELATIVE_PATH
    library_path = root / STEP55_LIBRARY_RELATIVE_PATH
    index_path = root / STEP55_CONDITION_INDEX_RELATIVE_PATH
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing Step55 audit: {audit_path}")
    if not library_path.is_file():
        raise FileNotFoundError(f"Missing Step55 unified library: {library_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing Step55 condition index: {index_path}")

    audit = _read_json(audit_path)
    if audit.get("completion_status") != "complete":
        raise RuntimeError("Step55 unified-library audit is not complete.")
    if int(audit.get("topology_count", -1)) != EXPECTED_STEP55_TOPOLOGY_COUNT:
        raise RuntimeError("Step55 unified-library topology count changed.")
    if int(audit.get("condition_count", -1)) != EXPECTED_STEP55_CONDITION_COUNT:
        raise RuntimeError("Step55 unified-library condition count changed.")
    if audit.get("strict_metrics_are_final_authority") is not True:
        raise RuntimeError("Step55 strict-metric authority boundary changed.")
    if audit.get("permanent_weighted_composite_score_used") is not False:
        raise RuntimeError("Step55 unexpectedly reports a permanent weighted score.")

    library_dataset = ds.dataset(library_path, format="parquet")
    index_dataset = ds.dataset(index_path, format="parquet")
    library_rows = int(library_dataset.count_rows())
    condition_rows = int(index_dataset.count_rows())
    if library_rows != EXPECTED_STEP55_TOPOLOGY_COUNT:
        raise RuntimeError(
            f"Step55 unified library has {library_rows} rows, "
            f"expected {EXPECTED_STEP55_TOPOLOGY_COUNT}."
        )
    if condition_rows != EXPECTED_STEP55_CONDITION_COUNT:
        raise RuntimeError(
            f"Step55 condition index has {condition_rows} rows, "
            f"expected {EXPECTED_STEP55_CONDITION_COUNT}."
        )
    required = {
        "topology_id",
        "node_count",
        "configuration_id",
        "edge_budget",
        "quality_layer",
        "survival_numerator",
        "survival_denominator",
        "settling_time",
        "worst_case_error_energy",
        "canonical_edges_json",
        "evidence_scope",
        "claim_scope",
    }
    missing = sorted(required.difference(library_dataset.schema.names))
    if missing:
        raise RuntimeError(
            "Step55 unified-library schema is missing fields: "
            + ", ".join(missing)
        )
    return {
        "step55_authority_validated": True,
        "step55_topology_count": library_rows,
        "step55_condition_count": condition_rows,
        "step55_library_path": str(library_path),
        "step55_condition_index_path": str(index_path),
        "step55_audit_version": str(audit.get("version", "")),
    }


def _configuration_from_survivors(
    scenario: FaultScenario,
) -> OODAConfiguration:
    counts = scenario.surviving_counts
    return OODAConfiguration(
        observe=int(counts["OBS"]),
        orient=int(counts["ORI"]),
        decide=int(counts["DEC"]),
        act=int(counts["ACT"]),
    )


def _survivor_configuration_id(scenario: FaultScenario) -> str:
    return build_configuration_id(_configuration_from_survivors(scenario))


def _standard_to_actual_mapping(
    scenario: FaultScenario,
    root_node: str,
) -> dict[str, str]:
    configuration = _configuration_from_survivors(scenario)
    if root_node not in scenario.viable_root_candidates:
        raise ValueError("root_node is not a viable root candidate.")
    original = scenario.original_configuration
    survivors = scenario.surviving_nodes

    by_layer: dict[str, list[str]] = {
        "OBS": [],
        "ORI": [],
        "DEC": [],
        "ACT": [],
    }
    for node in survivors:
        by_layer[layer_of_node(original, node)].append(node)

    mapping: dict[str, str] = {"OBS1": root_node}
    observe_followers = [node for node in by_layer["OBS"] if node != root_node]
    for index, node in enumerate(observe_followers, start=2):
        mapping[f"OBS{index}"] = node
    _, orient_count, decide_count, act_count = configuration.configuration_tuple
    for layer, prefix, count in (
        ("ORI", "ORI", orient_count),
        ("DEC", "DEC", decide_count),
        ("ACT", "ACT", act_count),
    ):
        nodes = by_layer[layer]
        if len(nodes) != count:
            raise RuntimeError("Surviving layer count changed during role mapping.")
        for index, node in enumerate(nodes, start=1):
            mapping[f"{prefix}{index}"] = node

    if set(mapping.values()) != set(survivors):
        raise RuntimeError("Role-preserving library mapping is incomplete.")
    return mapping


def _parse_edges_json(value: object) -> tuple[Edge, ...]:
    if value is None:
        return ()
    if not isinstance(value, (str, list, tuple)) and pd.isna(value):
        return ()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        parsed = json.loads(text)
    else:
        parsed = value
    return tuple((str(edge[0]), str(edge[1])) for edge in parsed)


def _topology_id_scalar(
    field: pa.Field,
    topology_id: str,
) -> object:
    field_type = field.type
    if pa.types.is_dictionary(field_type):
        field_type = field_type.value_type
    if pa.types.is_binary(field_type) or pa.types.is_fixed_size_binary(field_type):
        return bytes.fromhex(topology_id)
    return topology_id


def _edge_dataset_for_exact_scale(
    project_root: Path,
    node_count: int,
) -> ds.Dataset:
    if node_count in {4, 5, 6}:
        path = (
            project_root
            / f"data/topology_library/node_count={node_count}/topology_edges.parquet"
        )
    elif node_count == 7:
        path = project_root / "data/topology_library/node_count=7/topology_edges"
    else:
        raise ValueError("Exact edge-dataset recovery supports node counts 4--7.")
    if not path.exists():
        raise FileNotFoundError(f"Missing exact topology-edge source: {path}")
    return ds.dataset(path, format="parquet")


def _resolve_exact_edges(
    project_root: Path,
    *,
    node_count: int,
    topology_id: str,
    expected_edge_count: int,
) -> tuple[Edge, ...]:
    dataset = _edge_dataset_for_exact_scale(project_root, node_count)
    required_columns = {"topology_id", "source_node", "target_node"}
    missing = sorted(required_columns.difference(dataset.schema.names))
    if missing:
        raise RuntimeError(
            "Exact edge dataset schema changed: " + ", ".join(missing)
        )
    field = dataset.schema.field("topology_id")
    identity = _topology_id_scalar(field, topology_id)
    columns = ["source_node", "target_node"]
    has_edge_index = "edge_index" in dataset.schema.names
    if has_edge_index:
        columns.insert(0, "edge_index")
    table = dataset.to_table(
        columns=columns,
        filter=ds.field("topology_id") == identity,
    )
    if table.num_rows != expected_edge_count:
        raise RuntimeError(
            f"Recovered {table.num_rows} edges for {topology_id}, "
            f"expected {expected_edge_count}."
        )
    frame = table.to_pandas()
    if has_edge_index:
        frame = frame.sort_values("edge_index", kind="stable")
    else:
        frame = frame.sort_values(
            ["source_node", "target_node"],
            kind="stable",
        )
    return tuple(
        (str(source), str(target))
        for source, target in frame[
            ["source_node", "target_node"]
        ].itertuples(index=False, name=None)
    )


def resolve_library_row_edges(
    project_root: str | Path,
    row: pd.Series,
) -> tuple[Edge, ...]:
    node_count = int(row["node_count"])
    expected_edge_count = int(row["edge_budget"])
    direct = _parse_edges_json(row.get("canonical_edges_json"))
    if direct:
        if len(direct) != expected_edge_count:
            raise RuntimeError("Step55 canonical_edges_json edge count changed.")
        return direct
    if node_count not in {4, 5, 6, 7}:
        raise RuntimeError(
            "A budget-limited Step55 row is missing canonical_edges_json."
        )
    return _resolve_exact_edges(
        Path(project_root).resolve(),
        node_count=node_count,
        topology_id=str(row["topology_id"]),
        expected_edge_count=expected_edge_count,
    )


def _remap_library_edges(
    scenario: FaultScenario,
    root_node: str,
    library_edges: Iterable[Edge],
) -> tuple[Edge, ...]:
    mapping = _standard_to_actual_mapping(scenario, root_node)
    remapped = tuple(
        (mapping[source], mapping[target])
        for source, target in library_edges
    )
    return normalize_edges(scenario.original_configuration, remapped)


def _reachable(
    nodes: Sequence[str],
    root_node: str,
    edges: Iterable[Edge],
) -> bool:
    outgoing = {node: [] for node in nodes}
    for source, target in edges:
        if source in outgoing and target in outgoing:
            outgoing[source].append(target)
    seen = {root_node}
    queue = [root_node]
    position = 0
    while position < len(queue):
        source = queue[position]
        position += 1
        for target in outgoing[source]:
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen == set(nodes)


def _single_edge_survival(
    candidate: ReconfigurationCandidate,
) -> tuple[int, int]:
    edges = candidate.reconstructed_edges
    total = len(edges)
    if total <= 0:
        raise ValueError("A reconfiguration candidate must contain an edge.")
    survive = 0
    for failed_edge in edges:
        remaining = tuple(edge for edge in edges if edge != failed_edge)
        if _reachable(
            candidate.scenario.surviving_nodes,
            candidate.root_node,
            remaining,
        ):
            survive += 1
    return survive, total


def _performance_core_code(
    candidate: ReconfigurationCandidate,
) -> tuple[int, int]:
    root = candidate.root_node
    followers = tuple(
        node
        for node in candidate.scenario.surviving_nodes
        if node != root
    )
    node_index = {root: 0}
    node_index.update(
        {node: index for index, node in enumerate(followers, start=1)}
    )
    catalogue = universal_core_edges(len(followers))
    edge_to_bit = {edge: index for index, edge in enumerate(catalogue)}
    code = 0
    for source, target in candidate.reconstructed_edges:
        if target == root:
            continue
        encoded = (node_index[source], node_index[target])
        try:
            bit = edge_to_bit[encoded]
        except KeyError as error:
            raise RuntimeError(
                f"Edge is absent from universal performance-core catalogue: {encoded}"
            ) from error
        code |= 1 << bit
    if code == 0:
        raise RuntimeError("Reconfiguration has an empty performance core.")
    return code, len(followers)


def evaluate_reconfiguration_strict(
    candidate: ReconfigurationCandidate,
) -> StrictReconfigurationMetrics:
    survive, total = _single_edge_survival(candidate)
    code, follower_count = _performance_core_code(candidate)
    record = evaluate_core_objectives(
        candidate.topology_id,
        code,
        follower_count,
    )
    return StrictReconfigurationMetrics(
        edge_count=total,
        survival_numerator=survive,
        survival_denominator=total,
        r1=survive / total,
        settling_time=float(record.settling_time),
        worst_case_error_energy=float(record.energy),
        settling_interval_width=float(record.settling_interval_width),
        strict_function_evaluations=int(record.settling_function_evaluations),
    )


def _profile_constraints_satisfied(
    metrics: StrictReconfigurationMetrics,
    request: ReconfigurationRequest,
) -> bool:
    constraints = request.task_profile.constraints
    if constraints.minimum_r1 is not None:
        if (
            metrics.survival_numerator * constraints.minimum_r1.denominator
            < constraints.minimum_r1.numerator * metrics.survival_denominator
        ):
            return False
    if constraints.maximum_settling_time is not None:
        if metrics.settling_time > constraints.maximum_settling_time:
            return False
    if constraints.maximum_error_energy is not None:
        if metrics.worst_case_error_energy > constraints.maximum_error_energy:
            return False
    if constraints.maximum_edge_count is not None:
        if metrics.edge_count > constraints.maximum_edge_count:
            return False
    return True


def _strict_budget(request: ReconfigurationRequest) -> int:
    payload = request.budget.to_payload()
    for key in (
        "strict_evaluation_budget",
        "strict_evaluation_count",
        "strict_budget",
        "maximum_strict_evaluations",
        "max_strict_evaluations",
    ):
        value = payload.get(key)
        if type(value) is int and value > 0:
            return int(value)
    return 64


def _preset_value(request: ReconfigurationRequest) -> str:
    preset = getattr(request.task_profile, "preset", None)
    return str(getattr(preset, "value", preset or "balanced"))


def _metric_sort_key(
    metrics: StrictReconfigurationMetrics,
    request: ReconfigurationRequest,
) -> tuple[float, ...]:
    preset = _preset_value(request)
    if preset in {"high_robustness", "robustness"}:
        return (
            -metrics.r1,
            metrics.settling_time,
            metrics.worst_case_error_energy,
            metrics.edge_count,
        )
    if preset in {"fast_settling", "fast"}:
        return (
            metrics.settling_time,
            -metrics.r1,
            metrics.worst_case_error_energy,
            metrics.edge_count,
        )
    if preset in {"low_energy", "low_error"}:
        return (
            metrics.worst_case_error_energy,
            -metrics.r1,
            metrics.settling_time,
            metrics.edge_count,
        )
    if preset == "low_cost":
        return (
            metrics.edge_count,
            -metrics.r1,
            metrics.settling_time,
            metrics.worst_case_error_energy,
        )
    return (
        metrics.edge_count,
        -metrics.r1,
        metrics.settling_time,
        metrics.worst_case_error_energy,
    )


def _pareto_flags(
    items: Sequence[EvaluatedReconfiguration],
) -> tuple[bool, ...]:
    objectives = [
        (
            float(item.candidate.reconstruction_cost),
            float(item.metrics.edge_count),
            -float(item.metrics.r1),
            float(item.metrics.settling_time),
            float(item.metrics.worst_case_error_energy),
        )
        for item in items
    ]
    result: list[bool] = []
    for index, target in enumerate(objectives):
        dominated = False
        for other_index, other in enumerate(objectives):
            if index == other_index:
                continue
            if (
                all(left <= right for left, right in zip(other, target))
                and any(left < right for left, right in zip(other, target))
            ):
                dominated = True
                break
        result.append(not dominated)
    return tuple(result)


def _finalize(
    items: Sequence[EvaluatedReconfiguration],
    request: ReconfigurationRequest,
) -> tuple[EvaluatedReconfiguration, ...]:
    if not items:
        return ()
    flags = _pareto_flags(items)
    staged = [
        replace(item, is_pareto=flag)
        for item, flag in zip(items, flags)
    ]
    staged.sort(
        key=lambda item: (
            not item.is_pareto,
            _metric_sort_key(item.metrics, request),
            item.candidate.reconstruction_cost,
            item.candidate.topology_id,
        )
    )
    return tuple(
        replace(item, strict_rank=index)
        for index, item in enumerate(staged, start=1)
    )


def _candidate_rows(
    project_root: Path,
    request: ReconfigurationRequest,
) -> pd.DataFrame:
    scenario = request.scenario
    configuration_id = _survivor_configuration_id(scenario)
    frame = query_layered_library(
        project_root,
        node_count=len(scenario.surviving_nodes),
        configuration_id=configuration_id,
        quality_layers=QUALITY_LAYERS,
        task_profile=request.task_profile,
    )
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["_quality_priority"] = frame["quality_layer"].map(
        {"pareto_core": 0, "near_pareto": 1}
    ).fillna(2)
    frame["_task_priority"] = (~frame["is_task_representative"]).astype(int)
    frame["_r1"] = (
        frame["survival_numerator"].astype(float)
        / frame["survival_denominator"].astype(float)
    )
    return frame.sort_values(
        [
            "_task_priority",
            "_quality_priority",
            "_r1",
            "settling_time",
            "worst_case_error_energy",
            "edge_budget",
            "topology_id",
        ],
        ascending=[True, True, False, True, True, True, True],
        kind="stable",
    ).reset_index(drop=True)


def _structural_library_pool(
    project_root: Path,
    request: ReconfigurationRequest,
    *,
    per_budget_limit: int = 4,
) -> list[tuple[pd.Series, ReconfigurationCandidate]]:
    scenario = request.scenario
    frame = _candidate_rows(project_root, request)
    if frame.empty:
        return []
    selected_indices: set[int] = set()
    for _, group in frame.groupby("edge_budget", sort=True):
        selected_indices.update(group.head(per_budget_limit).index.tolist())
        representatives = group.loc[group["is_task_representative"]]
        selected_indices.update(representatives.index.tolist())
    selected = frame.loc[sorted(selected_indices)].copy()

    pool: list[tuple[pd.Series, ReconfigurationCandidate]] = []
    failed_edges = set(scenario.failed_edges)
    for root_node in scenario.viable_root_candidates:
        for _, row in selected.iterrows():
            library_edges = resolve_library_row_edges(project_root, row)
            remapped = _remap_library_edges(
                scenario,
                root_node,
                library_edges,
            )
            if failed_edges.intersection(remapped):
                continue
            try:
                candidate = build_candidate(
                    scenario,
                    root_node,
                    remapped,
                )
            except ValueError:
                continue
            pool.append((row, candidate))
    pool.sort(
        key=lambda item: (
            item[1].reconstruction_cost,
            0 if str(item[0]["quality_layer"]) == "pareto_core" else 1,
            0 if bool(item[0]["is_task_representative"]) else 1,
            int(item[0]["edge_budget"]),
            str(item[0]["topology_id"]),
            item[1].root_node,
        )
    )
    return pool


def _evaluate_pool(
    method: str,
    pool: Sequence[tuple[pd.Series, ReconfigurationCandidate]],
    request: ReconfigurationRequest,
    *,
    limit: int | None = None,
    fallback_generated: bool = False,
) -> tuple[EvaluatedReconfiguration, ...]:
    budget = _strict_budget(request) if limit is None else int(limit)
    evaluated: list[EvaluatedReconfiguration] = []
    seen: set[str] = set()
    for structural_rank, (row, candidate) in enumerate(pool, start=1):
        if candidate.topology_id in seen:
            continue
        seen.add(candidate.topology_id)
        metrics = evaluate_reconfiguration_strict(candidate)
        if not _profile_constraints_satisfied(metrics, request):
            continue
        evaluated.append(
            EvaluatedReconfiguration(
                method=method,
                candidate=candidate,
                metrics=metrics,
                source_topology_id=str(row.get("topology_id", "")),
                source_quality_layer=str(row.get("quality_layer", "")),
                source_evidence_scope=str(row.get("evidence_scope", "")),
                source_claim_scope=str(row.get("claim_scope", "")),
                source_edge_budget=(
                    int(row["edge_budget"])
                    if "edge_budget" in row and pd.notna(row["edge_budget"])
                    else None
                ),
                structural_rank=structural_rank,
                fallback_generated=fallback_generated,
            )
        )
        if len(evaluated) >= budget:
            break
    return _finalize(evaluated, request)


def _available_edges_for_root(
    scenario: FaultScenario,
    root_node: str,
) -> tuple[Edge, ...]:
    # Root-incoming edges are excluded from generated baselines because they do
    # not enter the follower grounded dynamics and consume communication cost.
    return tuple(
        edge
        for edge in scenario.available_edges
        if edge[1] != root_node
    )


def _greedy_add_only_candidate(
    scenario: FaultScenario,
    root_node: str,
) -> ReconfigurationCandidate | None:
    working = set(scenario.working_edges)
    if _reachable(scenario.surviving_nodes, root_node, working):
        return build_candidate(scenario, root_node, tuple(working))
    available = [
        edge
        for edge in _available_edges_for_root(scenario, root_node)
        if edge not in working
    ]
    while not _reachable(scenario.surviving_nodes, root_node, working):
        best_edge: Edge | None = None
        best_reach = -1
        for edge in available:
            if edge in working:
                continue
            trial = tuple(working | {edge})
            reachable = _reachable_count(
                scenario.surviving_nodes,
                root_node,
                trial,
            )
            if reachable > best_reach:
                best_reach = reachable
                best_edge = edge
        if best_edge is None:
            return None
        working.add(best_edge)
    return build_candidate(scenario, root_node, tuple(working))


def _reachable_count(
    nodes: Sequence[str],
    root_node: str,
    edges: Iterable[Edge],
) -> int:
    outgoing = {node: [] for node in nodes}
    for source, target in edges:
        if source in outgoing and target in outgoing:
            outgoing[source].append(target)
    seen = {root_node}
    queue = [root_node]
    position = 0
    while position < len(queue):
        source = queue[position]
        position += 1
        for target in outgoing[source]:
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return len(seen)


def _reference_edge_budget(
    project_root: Path,
    request: ReconfigurationRequest,
) -> int:
    frame = _candidate_rows(project_root, request)
    if frame.empty:
        return max(len(request.scenario.surviving_nodes) - 1, 1)
    representatives = frame.loc[frame["is_task_representative"]]
    if not representatives.empty:
        return int(representatives.iloc[0]["edge_budget"])
    return int(frame.iloc[0]["edge_budget"])


def _from_scratch_candidate(
    scenario: FaultScenario,
    root_node: str,
    *,
    edge_budget: int,
) -> ReconfigurationCandidate | None:
    available = list(_available_edges_for_root(scenario, root_node))
    if edge_budget > len(available):
        return None

    selected: list[Edge] = []
    while (
        not _reachable(scenario.surviving_nodes, root_node, selected)
        and len(selected) < edge_budget
    ):
        best: Edge | None = None
        best_reach = -1
        for edge in available:
            if edge in selected:
                continue
            reach = _reachable_count(
                scenario.surviving_nodes,
                root_node,
                tuple(selected + [edge]),
            )
            priority = (
                reach,
                1 if edge[0] == root_node else 0,
            )
            best_priority = (
                best_reach,
                1 if best is not None and best[0] == root_node else 0,
            )
            if priority > best_priority:
                best = edge
                best_reach = reach
        if best is None:
            return None
        selected.append(best)

    if not _reachable(scenario.surviving_nodes, root_node, selected):
        return None

    while len(selected) < edge_budget:
        best = None
        best_score = -1
        for edge in available:
            if edge in selected:
                continue
            trial = tuple(selected + [edge])
            score = 0
            for failed in trial:
                if _reachable(
                    scenario.surviving_nodes,
                    root_node,
                    tuple(item for item in trial if item != failed),
                ):
                    score += 1
            if score > best_score:
                best_score = score
                best = edge
        if best is None:
            break
        selected.append(best)

    if len(selected) != edge_budget:
        return None
    return build_candidate(scenario, root_node, tuple(selected))

def _random_candidates(
    scenario: FaultScenario,
    root_node: str,
    *,
    edge_budget: int,
    seed: int,
    sample_count: int,
) -> list[ReconfigurationCandidate]:
    available = list(_available_edges_for_root(scenario, root_node))
    if edge_budget > len(available):
        return []
    rng = random.Random(seed)
    result: list[ReconfigurationCandidate] = []
    seen: set[tuple[Edge, ...]] = set()
    attempts = max(sample_count * 20, 100)
    for _ in range(attempts):
        sampled = tuple(rng.sample(available, edge_budget))
        edges = normalize_edges(scenario.original_configuration, sampled)
        if edges in seen:
            continue
        seen.add(edges)
        if not _reachable(scenario.surviving_nodes, root_node, edges):
            continue
        try:
            result.append(build_candidate(scenario, root_node, edges))
        except ValueError:
            continue
        if len(result) >= sample_count:
            break
    return result


def run_library_first(
    project_root: str | Path,
    request: ReconfigurationRequest,
) -> tuple[EvaluatedReconfiguration, ...]:
    root = Path(project_root).resolve()
    if not request.scenario.is_reconfiguration_feasible:
        return ()
    pool = _structural_library_pool(root, request)
    result = _evaluate_pool(METHOD_LIBRARY_FIRST, pool, request)
    if result:
        return result

    # Library-first means generated candidates are a fallback, never a silent
    # replacement for the official Step55 query.
    generated: list[tuple[pd.Series, ReconfigurationCandidate]] = []
    budget = _reference_edge_budget(root, request)
    empty_row = pd.Series(dtype=object)
    for root_node in request.scenario.viable_root_candidates:
        candidate = _from_scratch_candidate(
            request.scenario,
            root_node,
            edge_budget=budget,
        )
        if candidate is not None:
            generated.append((empty_row, candidate))
    return _evaluate_pool(
        METHOD_LIBRARY_FIRST,
        generated,
        request,
        fallback_generated=True,
    )


def run_nearest_library(
    project_root: str | Path,
    request: ReconfigurationRequest,
) -> tuple[EvaluatedReconfiguration, ...]:
    root = Path(project_root).resolve()
    if not request.scenario.is_reconfiguration_feasible:
        return ()
    pool = _structural_library_pool(root, request)
    nearest: list[tuple[pd.Series, ReconfigurationCandidate]] = []
    for root_node in request.scenario.viable_root_candidates:
        candidates = [
            item
            for item in pool
            if item[1].root_node == root_node
        ]
        if candidates:
            nearest.append(candidates[0])
    return _evaluate_pool(
        METHOD_NEAREST_LIBRARY,
        nearest,
        request,
        limit=max(1, len(nearest)),
    )


def run_add_only(
    request: ReconfigurationRequest,
) -> tuple[EvaluatedReconfiguration, ...]:
    if not request.scenario.is_reconfiguration_feasible:
        return ()
    pool: list[tuple[pd.Series, ReconfigurationCandidate]] = []
    for root_node in request.scenario.viable_root_candidates:
        candidate = _greedy_add_only_candidate(
            request.scenario,
            root_node,
        )
        if candidate is not None:
            pool.append((pd.Series(dtype=object), candidate))
    return _evaluate_pool(
        METHOD_ADD_ONLY,
        pool,
        request,
        limit=max(1, len(pool)),
        fallback_generated=True,
    )


def run_from_scratch_same_budget(
    project_root: str | Path,
    request: ReconfigurationRequest,
) -> tuple[EvaluatedReconfiguration, ...]:
    root = Path(project_root).resolve()
    if not request.scenario.is_reconfiguration_feasible:
        return ()
    edge_budget = _reference_edge_budget(root, request)
    pool: list[tuple[pd.Series, ReconfigurationCandidate]] = []
    for root_node in request.scenario.viable_root_candidates:
        candidate = _from_scratch_candidate(
            request.scenario,
            root_node,
            edge_budget=edge_budget,
        )
        if candidate is not None:
            row = pd.Series({"edge_budget": edge_budget})
            pool.append((row, candidate))
    return _evaluate_pool(
        METHOD_FROM_SCRATCH,
        pool,
        request,
        limit=max(1, len(pool)),
        fallback_generated=True,
    )


def run_random_legal(
    project_root: str | Path,
    request: ReconfigurationRequest,
    *,
    seed: int = 56_021,
) -> tuple[EvaluatedReconfiguration, ...]:
    root = Path(project_root).resolve()
    if not request.scenario.is_reconfiguration_feasible:
        return ()
    edge_budget = _reference_edge_budget(root, request)
    strict_budget = _strict_budget(request)
    pool: list[tuple[pd.Series, ReconfigurationCandidate]] = []
    for root_index, root_node in enumerate(
        request.scenario.viable_root_candidates
    ):
        candidates = _random_candidates(
            request.scenario,
            root_node,
            edge_budget=edge_budget,
            seed=seed + root_index,
            sample_count=max(4, strict_budget),
        )
        for candidate in candidates:
            pool.append(
                (
                    pd.Series({"edge_budget": edge_budget}),
                    candidate,
                )
            )
    return _evaluate_pool(
        METHOD_RANDOM,
        pool,
        request,
        limit=strict_budget,
        fallback_generated=True,
    )


def run_all_methods(
    project_root: str | Path,
    request: ReconfigurationRequest,
    *,
    random_seed: int = 56_021,
) -> dict[str, tuple[EvaluatedReconfiguration, ...]]:
    return {
        METHOD_LIBRARY_FIRST: run_library_first(project_root, request),
        METHOD_NEAREST_LIBRARY: run_nearest_library(project_root, request),
        METHOD_ADD_ONLY: run_add_only(request),
        METHOD_FROM_SCRATCH: run_from_scratch_same_budget(
            project_root,
            request,
        ),
        METHOD_RANDOM: run_random_legal(
            project_root,
            request,
            seed=random_seed,
        ),
    }


def preflight_structure_recovery(
    project_root: str | Path,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    recovered: dict[str, int] = {}
    for node_count in range(4, 10):
        frame = query_layered_library(
            root,
            node_count=node_count,
            quality_layers=QUALITY_LAYERS,
        )
        if frame.empty:
            raise RuntimeError(
                f"Step55 unified library has no rows for node count {node_count}."
            )
        row = frame.iloc[0]
        edges = resolve_library_row_edges(root, row)
        if len(edges) != int(row["edge_budget"]):
            raise RuntimeError(
                f"Step55 structure recovery failed for node count {node_count}."
            )
        recovered[str(node_count)] = len(edges)
    return {
        "structure_recovery_preflight_complete": True,
        "recovered_edge_counts_by_node_count": recovered,
    }


__all__ = [
    "EXPECTED_STEP55_CONDITION_COUNT",
    "EXPECTED_STEP55_TOPOLOGY_COUNT",
    "METHODS",
    "METHOD_ADD_ONLY",
    "METHOD_FROM_SCRATCH",
    "METHOD_LIBRARY_FIRST",
    "METHOD_NEAREST_LIBRARY",
    "METHOD_RANDOM",
    "M56_2_ENGINE_VERSION",
    "EvaluatedReconfiguration",
    "StrictReconfigurationMetrics",
    "evaluate_reconfiguration_strict",
    "preflight_structure_recovery",
    "resolve_library_row_edges",
    "run_add_only",
    "run_all_methods",
    "run_from_scratch_same_budget",
    "run_library_first",
    "run_nearest_library",
    "run_random_legal",
    "validate_step55_authority",
]
