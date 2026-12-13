"""Deterministic multi-process acceleration for formal metric enrichment."""

import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from ooda_topology.metrics.library_pipeline import (
    MetricBatchPlan,
    build_metric_batch_plans,
    run_checkpointed_metric_enrichment,
    source_structure_sha256,
)
from ooda_topology.metrics.numerical_policy import FORMAL_SETTLING_TIME_TOLERANCE
from ooda_topology.storage import TopologyLibraryTables, validate_topology_library_tables


PARALLEL_METRIC_ENGINE_VERSION: Final[str] = "parallel-metric-engine-1.0.0"
DEFAULT_PARALLEL_WORKERS: Final[int] = 4
PARALLEL_SUBMISSION_FACTOR: Final[int] = 2


@dataclass(frozen=True, slots=True)
class ParallelMetricProgress:
    """One batch-level progress event from the parallel engine."""

    batch_id: str
    batch_index: int
    batch_count: int
    topology_count: int
    status: str

    def __post_init__(self) -> None:
        """Reject malformed progress events."""

        if self.status not in {"computed", "resumed"}:
            raise ValueError("status must be computed or resumed.")

        if not 1 <= self.batch_index <= self.batch_count:
            raise ValueError("Batch progress indices are inconsistent.")

        if type(self.topology_count) is not int or self.topology_count <= 0:
            raise ValueError("topology_count must be a positive integer.")


@dataclass(frozen=True, slots=True)
class ParallelMetricSummary:
    """Audit summary for one deterministic parallel metric run."""

    engine_version: str
    source_structure_sha256: str
    node_count: int
    topology_count: int
    batch_count: int
    computed_batch_count: int
    resumed_batch_count: int
    requested_worker_count: int
    active_worker_count: int
    execution_mode: str
    metrics_complete: bool

    def __post_init__(self) -> None:
        """Reject inconsistent audit summaries."""

        if self.engine_version != PARALLEL_METRIC_ENGINE_VERSION:
            raise ValueError("Unexpected parallel metric engine version.")

        if (
            len(self.source_structure_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.source_structure_sha256
            )
        ):
            raise ValueError("source_structure_sha256 must be a SHA-256 digest.")

        for field_name, value in {
            "node_count": self.node_count,
            "topology_count": self.topology_count,
            "batch_count": self.batch_count,
            "requested_worker_count": self.requested_worker_count,
        }.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")

        for field_name, value in {
            "computed_batch_count": self.computed_batch_count,
            "resumed_batch_count": self.resumed_batch_count,
            "active_worker_count": self.active_worker_count,
        }.items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer.")

        if self.computed_batch_count + self.resumed_batch_count != self.batch_count:
            raise ValueError("Computed and resumed batch counts do not conserve batches.")

        if self.active_worker_count > self.requested_worker_count:
            raise ValueError("Active workers cannot exceed requested workers.")

        if self.execution_mode not in {
            "sequential",
            "parallel",
            "resumed_only",
            "already_complete",
        }:
            raise ValueError("Unexpected execution mode.")

        if self.execution_mode in {"resumed_only", "already_complete"}:
            if self.computed_batch_count != 0 or self.active_worker_count != 0:
                raise ValueError("A no-computation run cannot use active workers.")
        elif self.execution_mode == "sequential":
            if self.active_worker_count != 1 or self.computed_batch_count <= 0:
                raise ValueError("Sequential mode requires one active worker.")
        elif self.execution_mode == "parallel":
            if self.active_worker_count < 2 or self.computed_batch_count <= 0:
                raise ValueError("Parallel mode requires at least two active workers.")

        if not self.metrics_complete:
            raise ValueError("A completed parallel metric run must close all metrics.")


@dataclass(frozen=True, slots=True)
class ParallelMetricResult:
    """Complete formal tables and the parallel execution summary."""

    tables: TopologyLibraryTables
    summary: ParallelMetricSummary

    def __post_init__(self) -> None:
        """Validate result-table conservation."""

        validate_topology_library_tables(self.tables)

        if len(self.tables.topology_master) != self.summary.topology_count:
            raise ValueError("Summary topology count does not match the formal table.")


@dataclass(frozen=True, slots=True)
class _ParallelMetricTask:
    """Pickle-safe worker task."""

    plan: MetricBatchPlan
    tables: TopologyLibraryTables
    workspace: str
    time_tolerance: float


@dataclass(frozen=True, slots=True)
class _ParallelMetricWorkerResult:
    """Pickle-safe worker result."""

    batch_index: int
    batch_id: str
    topology_master: pd.DataFrame
    topology_edges: pd.DataFrame
    status: str


def resolve_parallel_worker_count(max_workers: int | None) -> int:
    """Resolve a safe worker count, leaving one logical processor free."""

    if max_workers is not None:
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("max_workers must be a positive integer or None.")
        return max_workers

    processor_count = os.cpu_count() or 1
    available = processor_count - 1 if processor_count > 1 else 1
    return max(1, min(DEFAULT_PARALLEL_WORKERS, available))


def _ordered_master(tables: TopologyLibraryTables) -> pd.DataFrame:
    """Return deterministic node-size master order."""

    return (
        tables.topology_master.sort_values(
            ["node_count", "configuration_id", "readable_id", "topology_id"],
            kind="stable",
        )
        .reset_index(drop=True)
        .copy(deep=True)
    )


def _build_batch_tables(
    tables: TopologyLibraryTables,
    ordered_master: pd.DataFrame,
    plan: MetricBatchPlan,
) -> TopologyLibraryTables:
    """Select one deterministic batch and all of its edge rows."""

    batch_master = ordered_master.iloc[plan.start_index : plan.stop_index].copy(
        deep=True
    )

    topology_id_set = set(plan.topology_ids)

    batch_edges = (
        tables.topology_edges.loc[
            tables.topology_edges["topology_id"].astype(str).isin(topology_id_set)
        ]
        .copy(deep=True)
        .sort_values(["readable_id", "edge_index", "topology_id"], kind="stable")
        .reset_index(drop=True)
    )

    batch_tables = TopologyLibraryTables(
        topology_master=batch_master,
        topology_edges=batch_edges,
    )

    validate_topology_library_tables(batch_tables)
    return batch_tables


def _run_parallel_metric_task(
    task: _ParallelMetricTask,
) -> _ParallelMetricWorkerResult:
    """Run one batch through the existing certified checkpoint pipeline."""

    batch_result = run_checkpointed_metric_enrichment(
        task.tables,
        workspace=task.workspace,
        batch_size=len(task.tables.topology_master),
        time_tolerance=task.time_tolerance,
        progress_callback=None,
    )

    batch_summary = batch_result.summary

    if batch_summary.computed_batch_count == 1:
        status = "computed"
    elif batch_summary.resumed_batch_count == 1:
        status = "resumed"
    else:
        raise RuntimeError("A parallel batch must contain exactly one checkpoint batch.")

    return _ParallelMetricWorkerResult(
        batch_index=task.plan.batch_index,
        batch_id=task.plan.batch_id,
        topology_master=batch_result.tables.topology_master,
        topology_edges=batch_result.tables.topology_edges,
        status=status,
    )


def _merge_worker_results(
    *,
    ordered_master: pd.DataFrame,
    worker_results: dict[int, _ParallelMetricWorkerResult],
    plans: tuple[MetricBatchPlan, ...],
) -> TopologyLibraryTables:
    """Merge worker results in deterministic batch and topology order."""

    expected_indices = {plan.batch_index for plan in plans}

    if set(worker_results) != expected_indices:
        raise RuntimeError("Parallel metric workers did not return every batch.")

    master_frames = [
        worker_results[plan.batch_index].topology_master
        for plan in plans
    ]
    edge_frames = [
        worker_results[plan.batch_index].topology_edges
        for plan in plans
    ]

    merged_master = pd.concat(master_frames, ignore_index=True).copy(deep=True)
    merged_edges = pd.concat(edge_frames, ignore_index=True).copy(deep=True)

    merged_master = (
        merged_master.set_index("topology_id", drop=False)
        .loc[list(ordered_master["topology_id"].astype(str))]
        .reset_index(drop=True)
    )

    merged_edges = (
        merged_edges.sort_values(
            ["readable_id", "edge_index", "topology_id"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    merged_tables = TopologyLibraryTables(
        topology_master=merged_master,
        topology_edges=merged_edges,
    )

    validate_topology_library_tables(merged_tables)

    if not merged_master["metrics_complete"].all():
        raise RuntimeError("Merged parallel metric results are incomplete.")

    return merged_tables


def run_parallel_metric_enrichment(
    tables: TopologyLibraryTables,
    *,
    workspace: str | Path,
    batch_size: int,
    max_workers: int | None = None,
    time_tolerance: float = FORMAL_SETTLING_TIME_TOLERANCE,
    progress_callback: Callable[[ParallelMetricProgress], None] | None = None,
) -> ParallelMetricResult:
    """Compute formal metrics with deterministic spawned worker processes.

    Worker count can change execution time only. Final topology order, values,
    identities, and per-batch checkpoint contents remain deterministic.
    """

    validate_topology_library_tables(tables)

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None.")

    requested_worker_count = resolve_parallel_worker_count(max_workers)
    ordered_master = _ordered_master(tables)

    node_counts = tuple(int(value) for value in ordered_master["node_count"].unique())

    if len(node_counts) != 1:
        raise ValueError("One parallel metric run must contain one node count.")

    node_count = node_counts[0]
    plans = build_metric_batch_plans(tables, batch_size=batch_size)
    source_digest = source_structure_sha256(tables)

    if ordered_master["metrics_complete"].all():
        for plan in plans:
            if progress_callback is not None:
                progress_callback(
                    ParallelMetricProgress(
                        batch_id=plan.batch_id,
                        batch_index=plan.batch_index,
                        batch_count=len(plans),
                        topology_count=len(plan.topology_ids),
                        status="resumed",
                    )
                )

        copied_tables = TopologyLibraryTables(
            topology_master=ordered_master,
            topology_edges=tables.topology_edges.copy(deep=True),
        )

        validate_topology_library_tables(copied_tables)

        return ParallelMetricResult(
            tables=copied_tables,
            summary=ParallelMetricSummary(
                engine_version=PARALLEL_METRIC_ENGINE_VERSION,
                source_structure_sha256=source_digest,
                node_count=node_count,
                topology_count=len(ordered_master),
                batch_count=len(plans),
                computed_batch_count=0,
                resumed_batch_count=len(plans),
                requested_worker_count=requested_worker_count,
                active_worker_count=0,
                execution_mode="already_complete",
                metrics_complete=True,
            ),
        )

    task_workspace = (
        Path(workspace)
        / f"node_count={node_count}"
        / PARALLEL_METRIC_ENGINE_VERSION
        / source_digest[:16]
    )

    tasks = tuple(
        _ParallelMetricTask(
            plan=plan,
            tables=_build_batch_tables(tables, ordered_master, plan),
            workspace=str(task_workspace / plan.batch_id),
            time_tolerance=float(time_tolerance),
        )
        for plan in plans
    )

    active_worker_count = min(requested_worker_count, len(tasks))
    worker_results: dict[int, _ParallelMetricWorkerResult] = {}

    if active_worker_count == 1:
        execution_mode = "sequential"

        for task in tasks:
            worker_result = _run_parallel_metric_task(task)
            worker_results[worker_result.batch_index] = worker_result

            if progress_callback is not None:
                progress_callback(
                    ParallelMetricProgress(
                        batch_id=worker_result.batch_id,
                        batch_index=worker_result.batch_index,
                        batch_count=len(plans),
                        topology_count=len(task.plan.topology_ids),
                        status=worker_result.status,
                    )
                )
    else:
        execution_mode = "parallel"
        spawn_context = multiprocessing.get_context("spawn")
        task_iterator = iter(tasks)
        in_flight: dict[Future[_ParallelMetricWorkerResult], _ParallelMetricTask] = {}

        def submit_next(executor: ProcessPoolExecutor) -> bool:
            try:
                task = next(task_iterator)
            except StopIteration:
                return False

            future = executor.submit(_run_parallel_metric_task, task)
            in_flight[future] = task
            return True

        with ProcessPoolExecutor(
            max_workers=active_worker_count,
            mp_context=spawn_context,
        ) as executor:
            submission_limit = min(
                len(tasks),
                active_worker_count * PARALLEL_SUBMISSION_FACTOR,
            )

            for _ in range(submission_limit):
                submit_next(executor)

            while in_flight:
                completed_futures, _ = wait(
                    tuple(in_flight),
                    return_when=FIRST_COMPLETED,
                )

                for future in sorted(
                    completed_futures,
                    key=lambda item: in_flight[item].plan.batch_index,
                ):
                    task = in_flight.pop(future)

                    try:
                        worker_result = future.result()
                    except Exception as error:
                        for pending_future in in_flight:
                            pending_future.cancel()
                        raise RuntimeError(
                            f"Parallel metric worker failed for {task.plan.batch_id}."
                        ) from error

                    if (
                        worker_result.batch_index != task.plan.batch_index
                        or worker_result.batch_id != task.plan.batch_id
                    ):
                        raise RuntimeError("Worker returned mismatched batch identity.")

                    worker_results[worker_result.batch_index] = worker_result

                    if progress_callback is not None:
                        progress_callback(
                            ParallelMetricProgress(
                                batch_id=worker_result.batch_id,
                                batch_index=worker_result.batch_index,
                                batch_count=len(plans),
                                topology_count=len(task.plan.topology_ids),
                                status=worker_result.status,
                            )
                        )

                    submit_next(executor)

    merged_tables = _merge_worker_results(
        ordered_master=ordered_master,
        worker_results=worker_results,
        plans=plans,
    )

    computed_batch_count = sum(
        result.status == "computed" for result in worker_results.values()
    )
    resumed_batch_count = sum(
        result.status == "resumed" for result in worker_results.values()
    )

    if computed_batch_count == 0:
        final_mode = "resumed_only"
        final_active_worker_count = 0
    else:
        final_mode = execution_mode
        final_active_worker_count = active_worker_count

    return ParallelMetricResult(
        tables=merged_tables,
        summary=ParallelMetricSummary(
            engine_version=PARALLEL_METRIC_ENGINE_VERSION,
            source_structure_sha256=source_digest,
            node_count=node_count,
            topology_count=len(merged_tables.topology_master),
            batch_count=len(plans),
            computed_batch_count=int(computed_batch_count),
            resumed_batch_count=int(resumed_batch_count),
            requested_worker_count=requested_worker_count,
            active_worker_count=final_active_worker_count,
            execution_mode=final_mode,
            metrics_complete=bool(
                merged_tables.topology_master["metrics_complete"].all()
            ),
        ),
    )
