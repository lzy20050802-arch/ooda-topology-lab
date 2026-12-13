"""Checkpointed deterministic metric enrichment for a complete node-size library."""

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from ooda_topology.metrics.energy import (
    LOGICAL_METRIC_POLICY_VERSION,
    enrich_topology_library_energy,
)
from ooda_topology.metrics.numerical_policy import (
    FORMAL_SETTLING_TIME_TOLERANCE,
    NUMERICAL_POLICY_VERSION,
)
from ooda_topology.metrics.robustness import (
    enrich_topology_library_robustness,
)
from ooda_topology.metrics.settling_library import (
    SETTLING_BUNDLE_POLICY_VERSION,
    enrich_topology_library_settling,
)
from ooda_topology.storage import (
    TopologyLibraryTables,
    validate_topology_library_tables,
)


METRIC_PIPELINE_VERSION: Final[str] = "metric-pipeline-1.0.0"


@dataclass(frozen=True, slots=True)
class MetricBatchPlan:
    """One deterministic contiguous batch in canonical master-table order."""

    batch_id: str
    batch_index: int
    start_index: int
    stop_index: int
    topology_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject malformed batch plans."""

        if (
            not isinstance(self.batch_id, str)
            or not self.batch_id
        ):
            raise ValueError(
                "batch_id must be non-empty."
            )

        if (
            type(self.batch_index) is not int
            or self.batch_index <= 0
        ):
            raise ValueError(
                "batch_index must be a positive integer."
            )

        if (
            type(self.start_index) is not int
            or type(self.stop_index) is not int
            or self.start_index < 0
            or self.stop_index <= self.start_index
        ):
            raise ValueError(
                "Batch index bounds are invalid."
            )

        if len(self.topology_ids) != (
            self.stop_index
            - self.start_index
        ):
            raise ValueError(
                "Topology count does not match the batch index interval."
            )

        if len(self.topology_ids) != len(
            set(self.topology_ids)
        ):
            raise ValueError(
                "A metric batch cannot contain duplicate topology IDs."
            )

        if any(
            not isinstance(topology_id, str)
            or len(topology_id) != 64
            for topology_id in self.topology_ids
        ):
            raise ValueError(
                "Every topology ID must be a complete SHA-256 digest."
            )


@dataclass(frozen=True, slots=True)
class MetricBatchProgress:
    """One progress event emitted after a batch is available."""

    batch_id: str
    batch_index: int
    batch_count: int
    topology_count: int
    status: str

    def __post_init__(self) -> None:
        """Validate progress event values."""

        if self.status not in {
            "computed",
            "resumed",
        }:
            raise ValueError(
                "Metric batch status must be computed or resumed."
            )

        if not (
            1
            <= self.batch_index
            <= self.batch_count
        ):
            raise ValueError(
                "Metric batch progress indices are invalid."
            )

        if (
            type(self.topology_count) is not int
            or self.topology_count <= 0
        ):
            raise ValueError(
                "topology_count must be a positive integer."
            )


@dataclass(frozen=True, slots=True)
class MetricPipelineSummary:
    """Audit summary for one complete checkpointed enrichment run."""

    pipeline_version: str
    numerical_policy_version: str
    logical_metric_policy_version: str
    settling_bundle_policy_version: str
    source_structure_sha256: str
    node_count: int
    topology_count: int
    batch_count: int
    computed_batch_count: int
    resumed_batch_count: int
    robustness_complete: bool
    energy_complete: bool
    settling_complete: bool
    metrics_complete: bool

    def __post_init__(self) -> None:
        """Reject incomplete metric-pipeline summaries."""

        if self.pipeline_version != METRIC_PIPELINE_VERSION:
            raise ValueError(
                "Unexpected metric-pipeline version."
            )

        if self.numerical_policy_version != NUMERICAL_POLICY_VERSION:
            raise ValueError(
                "Unexpected numerical-policy version."
            )

        if (
            self.logical_metric_policy_version
            != LOGICAL_METRIC_POLICY_VERSION
        ):
            raise ValueError(
                "Unexpected logical-metric policy version."
            )

        if (
            self.settling_bundle_policy_version
            != SETTLING_BUNDLE_POLICY_VERSION
        ):
            raise ValueError(
                "Unexpected settling-bundle policy version."
            )

        if (
            len(self.source_structure_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.source_structure_sha256
            )
        ):
            raise ValueError(
                "source_structure_sha256 must be a lowercase SHA-256 digest."
            )

        for field_name, value in {
            "node_count": self.node_count,
            "topology_count": self.topology_count,
            "batch_count": self.batch_count,
        }.items():
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer."
                )

        for field_name, value in {
            "computed_batch_count": self.computed_batch_count,
            "resumed_batch_count": self.resumed_batch_count,
        }.items():
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )

        if (
            self.computed_batch_count
            + self.resumed_batch_count
            != self.batch_count
        ):
            raise ValueError(
                "Computed and resumed batch counts do not conserve batches."
            )

        if not (
            self.robustness_complete
            and self.energy_complete
            and self.settling_complete
            and self.metrics_complete
        ):
            raise ValueError(
                "A completed metric pipeline must close every metric family."
            )


@dataclass(frozen=True, slots=True)
class MetricPipelineResult:
    """Complete enriched tables and their checkpoint audit summary."""

    tables: TopologyLibraryTables
    summary: MetricPipelineSummary

    def __post_init__(self) -> None:
        """Validate final table and summary conservation."""

        validate_topology_library_tables(
            self.tables
        )

        if len(
            self.tables.topology_master
        ) != self.summary.topology_count:
            raise ValueError(
                "Summary topology count does not match the formal master."
            )


def _validate_batch_size(
    batch_size: int,
) -> int:
    """Validate one positive batch size."""

    if (
        type(batch_size) is not int
        or batch_size <= 0
    ):
        raise ValueError(
            "batch_size must be a positive integer."
        )

    return batch_size


def _validate_formal_time_tolerance(
    time_tolerance: float,
) -> float:
    """Require the frozen production settling-time tolerance."""

    if isinstance(time_tolerance, bool):
        raise ValueError(
            "time_tolerance must be a finite positive real number."
        )

    try:
        validated_tolerance = float(
            time_tolerance
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "time_tolerance must be a finite positive real number."
        ) from error

    if (
        not np.isfinite(validated_tolerance)
        or validated_tolerance <= 0.0
    ):
        raise ValueError(
            "time_tolerance must be a finite positive real number."
        )

    if (
        validated_tolerance
        != FORMAL_SETTLING_TIME_TOLERANCE
    ):
        raise ValueError(
            "Formal library enrichment must use the frozen production "
            "settling-time tolerance."
        )

    return validated_tolerance


def _ordered_master(
    tables: TopologyLibraryTables,
) -> pd.DataFrame:
    """Return deterministic node-size master-table order."""

    validate_topology_library_tables(
        tables
    )

    return (
        tables.topology_master.sort_values(
            [
                "node_count",
                "configuration_id",
                "readable_id",
                "topology_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
        .copy(deep=True)
    )


def source_structure_sha256(
    tables: TopologyLibraryTables,
) -> str:
    """Hash only stable topology identities and edge structures."""

    validate_topology_library_tables(
        tables
    )

    digest = hashlib.sha256()

    ordered_master = _ordered_master(
        tables
    )

    ordered_edges = (
        tables.topology_edges.sort_values(
            [
                "topology_id",
                "edge_index",
                "source_node",
                "target_node",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    for row in ordered_master[
        [
            "topology_id",
            "readable_id",
            "node_count",
            "configuration_id",
            "edge_count",
        ]
    ].itertuples(
        index=False,
        name=None,
    ):
        digest.update(
            json.dumps(
                row,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")

    digest.update(b"--edges--\n")

    for row in ordered_edges[
        [
            "topology_id",
            "edge_index",
            "source_node",
            "target_node",
        ]
    ].itertuples(
        index=False,
        name=None,
    ):
        digest.update(
            json.dumps(
                row,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")

    return digest.hexdigest()


def build_metric_batch_plans(
    tables: TopologyLibraryTables,
    *,
    batch_size: int,
) -> tuple[MetricBatchPlan, ...]:
    """Partition the deterministic master order into contiguous batches."""

    validated_batch_size = _validate_batch_size(
        batch_size
    )

    ordered_master = _ordered_master(
        tables
    )

    node_counts = tuple(
        int(value)
        for value in ordered_master[
            "node_count"
        ].unique()
    )

    if len(node_counts) != 1:
        raise ValueError(
            "One metric-pipeline run must contain exactly one node count."
        )

    node_count = node_counts[0]
    topology_count = len(
        ordered_master
    )

    plans: list[MetricBatchPlan] = []

    for batch_index, start_index in enumerate(
        range(
            0,
            topology_count,
            validated_batch_size,
        ),
        start=1,
    ):
        stop_index = min(
            topology_count,
            start_index
            + validated_batch_size,
        )

        topology_ids = tuple(
            str(value)
            for value in ordered_master.iloc[
                start_index:stop_index
            ][
                "topology_id"
            ]
        )

        plans.append(
            MetricBatchPlan(
                batch_id=(
                    f"N{node_count}_METRICS_"
                    f"B{batch_index:06d}"
                ),
                batch_index=batch_index,
                start_index=start_index,
                stop_index=stop_index,
                topology_ids=topology_ids,
            )
        )

    plan_tuple = tuple(
        plans
    )

    covered_ids = tuple(
        topology_id
        for plan in plan_tuple
        for topology_id in plan.topology_ids
    )

    expected_ids = tuple(
        str(value)
        for value in ordered_master[
            "topology_id"
        ]
    )

    if covered_ids != expected_ids:
        raise RuntimeError(
            "Metric batches do not cover the master topology order exactly."
        )

    return plan_tuple


def _sha256_file(
    file_path: Path,
) -> str:
    """Return one lowercase file SHA-256 digest."""

    digest = hashlib.sha256()

    with file_path.open(
        "rb"
    ) as file_handle:
        for block in iter(
            lambda: file_handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                block
            )

    return digest.hexdigest()


def _write_parquet_atomic(
    dataframe: pd.DataFrame,
    destination: Path,
) -> Path:
    """Atomically write one Parquet checkpoint."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )

    os.close(
        file_descriptor
    )
    temporary_path = Path(
        temporary_name
    )

    try:
        dataframe.to_parquet(
            temporary_path,
            index=False,
            engine="pyarrow",
        )

        os.replace(
            temporary_path,
            destination,
        )

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise

    return destination


def _write_json_atomic(
    payload: dict[str, object],
    destination: Path,
) -> Path:
    """Atomically write stable checkpoint audit JSON."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )

    os.close(
        file_descriptor
    )
    temporary_path = Path(
        temporary_name
    )

    try:
        temporary_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        os.replace(
            temporary_path,
            destination,
        )

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise

    return destination


def _batch_paths(
    checkpoint_directory: Path,
    plan: MetricBatchPlan,
) -> tuple[Path, Path]:
    """Return Parquet and audit paths for one batch."""

    return (
        checkpoint_directory
        / f"{plan.batch_id}.parquet",
        checkpoint_directory
        / f"{plan.batch_id}.json",
    )


def _batch_edges(
    topology_edges: pd.DataFrame,
    topology_ids: tuple[str, ...],
) -> pd.DataFrame:
    """Select and deterministically order edge rows for one batch."""

    topology_id_set = set(
        topology_ids
    )

    selected = topology_edges.loc[
        topology_edges[
            "topology_id"
        ].astype(str).isin(
            topology_id_set
        )
    ].copy(
        deep=True
    )

    return (
        selected.sort_values(
            [
                "readable_id",
                "edge_index",
                "topology_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def _load_valid_checkpoint(
    *,
    original_master_columns: tuple[str, ...],
    batch_edges: pd.DataFrame,
    plan: MetricBatchPlan,
    parquet_path: Path,
    audit_path: Path,
    source_digest: str,
    time_tolerance: float,
) -> pd.DataFrame | None:
    """Return a verified checkpoint, or None when recomputation is required."""

    if (
        not parquet_path.is_file()
        or not audit_path.is_file()
    ):
        return None

    try:
        audit = json.loads(
            audit_path.read_text(
                encoding="utf-8"
            )
        )

        if not isinstance(
            audit,
            dict,
        ):
            return None

        expected_audit_values = {
            "pipeline_version": METRIC_PIPELINE_VERSION,
            "batch_id": plan.batch_id,
            "batch_index": plan.batch_index,
            "source_structure_sha256": source_digest,
            "time_tolerance": time_tolerance,
            "logical_metric_policy_version": (
                LOGICAL_METRIC_POLICY_VERSION
            ),
            "settling_bundle_policy_version": (
                SETTLING_BUNDLE_POLICY_VERSION
            ),
            "numerical_policy_version": (
                NUMERICAL_POLICY_VERSION
            ),
        }

        if any(
            audit.get(field_name) != expected_value
            for field_name, expected_value
            in expected_audit_values.items()
        ):
            return None

        if audit.get(
            "topology_ids"
        ) != list(
            plan.topology_ids
        ):
            return None

        if audit.get(
            "row_count"
        ) != len(
            plan.topology_ids
        ):
            return None

        expected_sha256 = audit.get(
            "parquet_sha256"
        )

        if (
            not isinstance(
                expected_sha256,
                str,
            )
            or _sha256_file(
                parquet_path
            )
            != expected_sha256
        ):
            return None

        checkpoint_master = pd.read_parquet(
            parquet_path,
            engine="pyarrow",
        )

        if tuple(
            checkpoint_master.columns
        ) != original_master_columns:
            return None

        if tuple(
            checkpoint_master[
                "topology_id"
            ].astype(str)
        ) != plan.topology_ids:
            return None

        checkpoint_tables = TopologyLibraryTables(
            topology_master=checkpoint_master,
            topology_edges=batch_edges,
        )

        validate_topology_library_tables(
            checkpoint_tables
        )

        if not checkpoint_master[
            "metrics_complete"
        ].all():
            return None

        if not checkpoint_master[
            "settling_metric_complete"
        ].all():
            return None

        if not checkpoint_master[
            "energy_metric_complete"
        ].all():
            return None

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ):
        return None

    return checkpoint_master


def _compute_batch(
    *,
    batch_master: pd.DataFrame,
    batch_edges: pd.DataFrame,
    time_tolerance: float,
) -> pd.DataFrame:
    """Compute every formal metric family for one batch."""

    base_tables = TopologyLibraryTables(
        topology_master=batch_master,
        topology_edges=batch_edges,
    )

    validate_topology_library_tables(
        base_tables
    )

    robustness_tables = enrich_topology_library_robustness(
        base_tables
    )

    energy_tables = enrich_topology_library_energy(
        robustness_tables
    )

    complete_tables = enrich_topology_library_settling(
        energy_tables,
        time_tolerance=time_tolerance,
    )

    validate_topology_library_tables(
        complete_tables
    )

    if not complete_tables.topology_master[
        "metrics_complete"
    ].all():
        raise RuntimeError(
            "A computed metric batch is incomplete."
        )

    return complete_tables.topology_master.copy(
        deep=True
    )


def run_checkpointed_metric_enrichment(
    tables: TopologyLibraryTables,
    *,
    workspace: str | Path,
    batch_size: int,
    time_tolerance: float = (
        FORMAL_SETTLING_TIME_TOLERANCE
    ),
    progress_callback: Callable[
        [MetricBatchProgress],
        None,
    ]
    | None = None,
) -> MetricPipelineResult:
    """Compute all metrics with deterministic safe batch checkpoints."""

    validate_topology_library_tables(
        tables
    )

    validated_batch_size = _validate_batch_size(
        batch_size
    )

    validated_time_tolerance = (
        _validate_formal_time_tolerance(
            time_tolerance
        )
    )

    if (
        progress_callback is not None
        and not callable(
            progress_callback
        )
    ):
        raise ValueError(
            "progress_callback must be callable or None."
        )

    ordered_master = _ordered_master(
        tables
    )

    node_counts = tuple(
        int(value)
        for value in ordered_master[
            "node_count"
        ].unique()
    )

    if len(node_counts) != 1:
        raise ValueError(
            "One metric-pipeline run must contain one node count."
        )

    node_count = node_counts[0]

    if not ordered_master[
        "configuration_search_complete"
    ].all():
        raise ValueError(
            "Metric enrichment requires complete configuration searches."
        )

    if not ordered_master[
        "node_size_global_complete"
    ].all():
        raise ValueError(
            "Metric enrichment requires a globally complete node-size library."
        )

    plans = build_metric_batch_plans(
        tables,
        batch_size=validated_batch_size,
    )

    source_digest = source_structure_sha256(
        tables
    )

    checkpoint_directory = (
        Path(workspace)
        / f"node_count={node_count}"
        / (
            f"{METRIC_PIPELINE_VERSION}_"
            f"{source_digest[:16]}"
        )
    )

    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_payload = {
        "pipeline_version": METRIC_PIPELINE_VERSION,
        "numerical_policy_version": NUMERICAL_POLICY_VERSION,
        "logical_metric_policy_version": (
            LOGICAL_METRIC_POLICY_VERSION
        ),
        "settling_bundle_policy_version": (
            SETTLING_BUNDLE_POLICY_VERSION
        ),
        "source_structure_sha256": source_digest,
        "node_count": node_count,
        "topology_count": len(
            ordered_master
        ),
        "batch_size": validated_batch_size,
        "batch_count": len(
            plans
        ),
        "time_tolerance": validated_time_tolerance,
        "batch_ids": [
            plan.batch_id
            for plan in plans
        ],
    }

    manifest_path = (
        checkpoint_directory
        / "metric_pipeline_manifest.json"
    )

    if manifest_path.is_file():
        existing_manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if existing_manifest != manifest_payload:
            raise ValueError(
                "Existing metric-pipeline manifest does not match this run."
            )
    else:
        _write_json_atomic(
            manifest_payload,
            manifest_path,
        )

    completed_batch_masters: list[
        pd.DataFrame
    ] = []

    computed_batch_count = 0
    resumed_batch_count = 0

    topology_edges = tables.topology_edges.copy(
        deep=True
    )

    master_columns = tuple(
        ordered_master.columns
    )

    for plan in plans:
        batch_master = ordered_master.iloc[
            plan.start_index:plan.stop_index
        ].copy(
            deep=True
        )

        batch_edges = _batch_edges(
            topology_edges,
            plan.topology_ids,
        )

        parquet_path, audit_path = _batch_paths(
            checkpoint_directory,
            plan,
        )

        checkpoint_master = _load_valid_checkpoint(
            original_master_columns=master_columns,
            batch_edges=batch_edges,
            plan=plan,
            parquet_path=parquet_path,
            audit_path=audit_path,
            source_digest=source_digest,
            time_tolerance=validated_time_tolerance,
        )

        if checkpoint_master is None:
            completed_master = _compute_batch(
                batch_master=batch_master,
                batch_edges=batch_edges,
                time_tolerance=validated_time_tolerance,
            )

            _write_parquet_atomic(
                completed_master,
                parquet_path,
            )

            audit_payload = {
                "pipeline_version": METRIC_PIPELINE_VERSION,
                "batch_id": plan.batch_id,
                "batch_index": plan.batch_index,
                "source_structure_sha256": source_digest,
                "time_tolerance": validated_time_tolerance,
                "logical_metric_policy_version": (
                    LOGICAL_METRIC_POLICY_VERSION
                ),
                "settling_bundle_policy_version": (
                    SETTLING_BUNDLE_POLICY_VERSION
                ),
                "numerical_policy_version": (
                    NUMERICAL_POLICY_VERSION
                ),
                "topology_ids": list(
                    plan.topology_ids
                ),
                "row_count": len(
                    completed_master
                ),
                "parquet_sha256": _sha256_file(
                    parquet_path
                ),
                "status": "complete",
            }

            _write_json_atomic(
                audit_payload,
                audit_path,
            )

            status = "computed"
            computed_batch_count += 1

        else:
            completed_master = checkpoint_master
            status = "resumed"
            resumed_batch_count += 1

        completed_batch_masters.append(
            completed_master
        )

        if progress_callback is not None:
            progress_callback(
                MetricBatchProgress(
                    batch_id=plan.batch_id,
                    batch_index=plan.batch_index,
                    batch_count=len(plans),
                    topology_count=len(
                        plan.topology_ids
                    ),
                    status=status,
                )
            )

    merged_master = pd.concat(
        completed_batch_masters,
        axis=0,
        ignore_index=True,
    ).copy(
        deep=True
    )

    merged_master = (
        merged_master.set_index(
            "topology_id",
            drop=False,
        )
        .loc[
            list(
                ordered_master[
                    "topology_id"
                ].astype(str)
            )
        ]
        .reset_index(
            drop=True
        )
    )

    if merged_master[
        "topology_id"
    ].duplicated().any():
        raise RuntimeError(
            "Merged metric checkpoints contain duplicate topology IDs."
        )

    final_tables = TopologyLibraryTables(
        topology_master=merged_master,
        topology_edges=topology_edges,
    )

    validate_topology_library_tables(
        final_tables
    )

    robustness_columns = [
        "single_edge_survive_count",
        "single_edge_survival_total",
        "single_edge_survival_rate",
        "effective_single_edge_survive_count",
        "effective_single_edge_survival_total",
        "effective_single_edge_survival_rate",
    ]

    robustness_complete = bool(
        merged_master[
            robustness_columns
        ].notna().all().all()
    )

    energy_complete = bool(
        merged_master[
            "energy_metric_complete"
        ].all()
    )

    settling_complete = bool(
        merged_master[
            "settling_metric_complete"
        ].all()
    )

    metrics_complete = bool(
        merged_master[
            "metrics_complete"
        ].all()
    )

    summary = MetricPipelineSummary(
        pipeline_version=METRIC_PIPELINE_VERSION,
        numerical_policy_version=(
            NUMERICAL_POLICY_VERSION
        ),
        logical_metric_policy_version=(
            LOGICAL_METRIC_POLICY_VERSION
        ),
        settling_bundle_policy_version=(
            SETTLING_BUNDLE_POLICY_VERSION
        ),
        source_structure_sha256=source_digest,
        node_count=node_count,
        topology_count=len(
            merged_master
        ),
        batch_count=len(
            plans
        ),
        computed_batch_count=computed_batch_count,
        resumed_batch_count=resumed_batch_count,
        robustness_complete=robustness_complete,
        energy_complete=energy_complete,
        settling_complete=settling_complete,
        metrics_complete=metrics_complete,
    )

    return MetricPipelineResult(
        tables=final_tables,
        summary=summary,
    )
