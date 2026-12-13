"""Build a leakage-safe matched discovery cohort from sealed 4--6 libraries.

The module never reads seven-node data.  It constructs three case categories:

* global Pareto topologies;
* configuration-Pareto-only topologies;
* exact second global Pareto layer topologies.

Each case is matched only to ordinary dominated controls with the same node count,
OODA configuration, and edge count.  Matching is deterministic and balanced within
strata, so repeated runs produce identical pair assignments.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Iterable, Mapping

import pandas as pd

from ooda_topology.analysis.pareto import TopologyObjectiveRecord
from ooda_topology.analysis.scalable_pareto import scalable_pareto_topology_ids
from ooda_topology.property_discovery.protocol import (
    DISCOVERY_NODE_COUNTS,
    PropertyDiscoveryPhase,
    PropertyDiscoveryProtocol,
)
from ooda_topology.property_discovery.source_audit import detect_library_layout


PROPERTY_DISCOVERY_MATCHING_VERSION: Final[str] = (
    "property-discovery-matching-1.0.0"
)
DEFAULT_CONTROLS_PER_CASE: Final[int] = 10
DEFAULT_MATCHING_SEED: Final[str] = "ooda-property-discovery-20260726"

DISCOVERY_MASTER_COLUMNS: Final[tuple[str, ...]] = (
    "topology_id",
    "readable_id",
    "node_count",
    "configuration_id",
    "observe_count",
    "orient_count",
    "decide_count",
    "act_count",
    "edge_count",
    "allowed_edge_count",
    "edge_density",
    "single_edge_survive_count",
    "single_edge_survival_total",
    "single_edge_survival_rate",
    "settling_time_math_eps_0_02",
    "worst_case_error_energy",
    "is_config_pareto",
    "is_node_size_global_pareto",
    "metrics_complete",
    "pareto_complete",
    "configuration_search_complete",
    "node_size_global_complete",
)

CASE_CATEGORY_ORDER: Final[dict[str, int]] = {
    "global_pareto": 0,
    "configuration_pareto_only": 1,
    "global_pareto_layer_2": 2,
}


@dataclass(frozen=True, slots=True)
class MatchingPolicy:
    """Frozen exact-matching policy for Step 41."""

    matching_version: str = PROPERTY_DISCOVERY_MATCHING_VERSION
    controls_per_case: int = DEFAULT_CONTROLS_PER_CASE
    matching_seed: str = DEFAULT_MATCHING_SEED
    exact_match_node_count: bool = True
    exact_match_configuration_id: bool = True
    exact_match_edge_count: bool = True
    include_global_pareto: bool = True
    include_configuration_pareto_only: bool = True
    include_second_global_pareto_layer: bool = True
    controls_must_be_ordinary_dominated: bool = True
    control_reuse_allowed_across_cases: bool = True

    def __post_init__(self) -> None:
        if self.matching_version != PROPERTY_DISCOVERY_MATCHING_VERSION:
            raise ValueError("Unexpected property-discovery matching version.")
        if type(self.controls_per_case) is not int or self.controls_per_case <= 0:
            raise ValueError("controls_per_case must be a positive integer.")
        if not self.matching_seed:
            raise ValueError("matching_seed must be non-empty.")
        if not all(
            (
                self.exact_match_node_count,
                self.exact_match_configuration_id,
                self.exact_match_edge_count,
                self.controls_must_be_ordinary_dominated,
            )
        ):
            raise ValueError(
                "Step 41 requires strict exact matching and ordinary controls."
            )

    def to_payload(self) -> dict[str, object]:
        payload = asdict(self)
        payload["case_category_order"] = CASE_CATEGORY_ORDER
        payload["near_pareto_definition"] = (
            "Exact second global Pareto layer after removing the verified global "
            "Pareto front; configuration-Pareto-only cases retain a separate label."
        )
        payload["matching_stratum"] = [
            "node_count",
            "configuration_id",
            "edge_count",
        ]
        return payload


@dataclass(frozen=True, slots=True)
class MatchedDiscoveryDatasetResult:
    """Output paths and conservation counts for one matched-cohort build."""

    matching_version: str
    cases_parquet: Path
    controls_parquet: Path
    pairs_parquet: Path
    cohort_parquet: Path
    case_summary_csv: Path
    match_summary_csv: Path
    policy_json: Path
    audit_json: Path
    manifest_json: Path
    source_topology_count: int
    case_count: int
    unique_control_count: int
    matched_pair_count: int
    unmatched_case_count: int
    exact_match_rate: float

    def __post_init__(self) -> None:
        if self.matching_version != PROPERTY_DISCOVERY_MATCHING_VERSION:
            raise ValueError("Unexpected result matching version.")
        if self.source_topology_count <= 0 or self.case_count <= 0:
            raise ValueError("Source and case counts must be positive.")
        if self.unique_control_count < 0 or self.matched_pair_count < 0:
            raise ValueError("Control and pair counts cannot be negative.")
        if not 0 <= self.unmatched_case_count <= self.case_count:
            raise ValueError("unmatched_case_count is invalid.")
        if not 0.0 <= self.exact_match_rate <= 1.0:
            raise ValueError("exact_match_rate is invalid.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_digest(*parts: object) -> str:
    text = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(text: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return destination


def _atomic_write_json(payload: Mapping[str, object], destination: Path) -> Path:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return _atomic_write_text(text, destination)


def _atomic_write_csv(rows: list[dict[str, object]], destination: Path) -> Path:
    if not rows:
        raise ValueError("CSV output requires at least one row.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return destination


def _atomic_write_parquet(frame: pd.DataFrame, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".parquet.tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink(missing_ok=True)
    try:
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def _normalize_topology_id(value: object) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        resolved = bytes(value).hex()
    else:
        resolved = str(value)
    if len(resolved) != 64:
        raise ValueError("topology_id must normalize to a complete SHA-256 digest.")
    return resolved


def _validate_and_normalize_master(
    frame: pd.DataFrame,
    *,
    expected_node_count: int,
) -> pd.DataFrame:
    missing = [column for column in DISCOVERY_MASTER_COLUMNS if column not in frame]
    if missing:
        raise ValueError("Discovery master is missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Discovery master cannot be empty.")

    result = frame.loc[:, DISCOVERY_MASTER_COLUMNS].copy()
    result["topology_id"] = result["topology_id"].map(_normalize_topology_id)
    if result["topology_id"].duplicated().any():
        raise ValueError("Discovery master contains duplicate topology IDs.")
    if set(result["node_count"].astype(int)) != {expected_node_count}:
        raise ValueError("Discovery master node_count does not match its source.")

    completion_columns = (
        "metrics_complete",
        "pareto_complete",
        "configuration_search_complete",
        "node_size_global_complete",
    )
    if not all(
        bool(result[column].astype(bool).all()) for column in completion_columns
    ):
        raise ValueError("Discovery matching requires complete sealed source rows.")

    objective_columns = (
        "edge_count",
        "single_edge_survive_count",
        "single_edge_survival_total",
        "settling_time_math_eps_0_02",
        "worst_case_error_energy",
    )
    if result[list(objective_columns)].isna().any().any():
        raise ValueError("Formal objective columns cannot contain missing values.")
    if not (
        result["single_edge_survival_total"].astype(int)
        == result["edge_count"].astype(int)
    ).all():
        raise ValueError("Single-edge survival denominator must equal edge_count.")

    result["node_count"] = result["node_count"].astype(int)
    result["edge_count"] = result["edge_count"].astype(int)
    result["single_edge_survive_count"] = result[
        "single_edge_survive_count"
    ].astype(int)
    result["single_edge_survival_total"] = result[
        "single_edge_survival_total"
    ].astype(int)
    result["is_config_pareto"] = result["is_config_pareto"].astype(bool)
    result["is_node_size_global_pareto"] = result[
        "is_node_size_global_pareto"
    ].astype(bool)
    result["matching_stratum"] = (
        result["node_count"].astype(str)
        + "|"
        + result["configuration_id"].astype(str)
        + "|"
        + result["edge_count"].astype(str)
    )
    return result


def _objective_records(frame: pd.DataFrame) -> tuple[TopologyObjectiveRecord, ...]:
    return tuple(
        TopologyObjectiveRecord(
            topology_id=str(row.topology_id),
            readable_id=str(row.readable_id),
            node_count=int(row.node_count),
            configuration_id=str(row.configuration_id),
            edge_count=int(row.edge_count),
            survival_numerator=int(row.single_edge_survive_count),
            survival_denominator=int(row.single_edge_survival_total),
            settling_time=float(row.settling_time_math_eps_0_02),
            worst_case_error_energy=float(row.worst_case_error_energy),
        )
        for row in frame.itertuples(index=False)
    )


def exact_first_two_global_pareto_layers(frame: pd.DataFrame) -> pd.Series:
    """Return exact Pareto ranks 1, 2, or 0 and verify sealed rank-one labels."""

    records = _objective_records(frame)
    first = scalable_pareto_topology_ids(records).topology_ids
    sealed_first = frozenset(
        frame.loc[frame["is_node_size_global_pareto"], "topology_id"].astype(str)
    )
    if first != sealed_first:
        missing = sorted(sealed_first - first)[:3]
        extra = sorted(first - sealed_first)[:3]
        raise RuntimeError(
            "Recomputed global Pareto front disagrees with sealed labels: "
            f"missing={missing}, extra={extra}."
        )

    remaining = tuple(record for record in records if record.topology_id not in first)
    second = (
        scalable_pareto_topology_ids(remaining).topology_ids
        if remaining
        else frozenset()
    )
    ranks = pd.Series(0, index=frame.index, dtype="int8")
    ranks.loc[frame["topology_id"].isin(first)] = 1
    ranks.loc[frame["topology_id"].isin(second)] = 2
    return ranks


def classify_discovery_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign mutually exclusive case and ordinary-control eligibility labels."""

    result = frame.copy()
    result["global_pareto_layer"] = exact_first_two_global_pareto_layers(result)
    result["case_category"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result.loc[
        result["is_node_size_global_pareto"], "case_category"
    ] = "global_pareto"
    result.loc[
        result["is_config_pareto"]
        & ~result["is_node_size_global_pareto"],
        "case_category",
    ] = "configuration_pareto_only"
    result.loc[
        (result["global_pareto_layer"] == 2)
        & ~result["is_config_pareto"],
        "case_category",
    ] = "global_pareto_layer_2"
    result["is_discovery_case"] = result["case_category"].notna()
    result["is_ordinary_control_eligible"] = (
        ~result["is_node_size_global_pareto"]
        & ~result["is_config_pareto"]
        & (result["global_pareto_layer"] == 0)
    )
    return result


def _deterministic_control_order(
    controls: pd.DataFrame,
    *,
    matching_seed: str,
    stratum: str,
) -> list[str]:
    identifiers = controls["topology_id"].astype(str).tolist()
    return sorted(
        identifiers,
        key=lambda topology_id: (
            _stable_digest(matching_seed, stratum, topology_id),
            topology_id,
        ),
    )


def match_cases_to_ordinary_controls(
    classified: pd.DataFrame,
    *,
    policy: MatchingPolicy | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic exact pairs and return cases, controls, pairs, cohort."""

    resolved = policy or MatchingPolicy()
    cases = classified.loc[classified["is_discovery_case"]].copy()
    controls = classified.loc[classified["is_ordinary_control_eligible"]].copy()
    if cases.empty:
        raise ValueError("At least one discovery case is required.")

    cases["case_category_order"] = cases["case_category"].map(CASE_CATEGORY_ORDER)
    cases = cases.sort_values(
        [
            "node_count",
            "configuration_id",
            "edge_count",
            "case_category_order",
            "topology_id",
        ],
        kind="mergesort",
    ).drop(columns="case_category_order")

    pair_rows: list[dict[str, object]] = []
    matched_case_ids: set[str] = set()
    use_counts: dict[str, int] = {}

    for stratum, stratum_cases in cases.groupby("matching_stratum", sort=True):
        pool = controls.loc[controls["matching_stratum"] == stratum]
        ordered_controls = _deterministic_control_order(
            pool, matching_seed=resolved.matching_seed, stratum=str(stratum)
        )
        if not ordered_controls:
            continue
        selections_per_case = min(resolved.controls_per_case, len(ordered_controls))
        for case_index, case in enumerate(stratum_cases.itertuples(index=False)):
            start = (case_index * resolved.controls_per_case) % len(ordered_controls)
            selected = [
                ordered_controls[(start + offset) % len(ordered_controls)]
                for offset in range(selections_per_case)
            ]
            case_id = str(case.topology_id)
            matched_case_ids.add(case_id)
            for slot, control_id in enumerate(selected, start=1):
                use_counts[control_id] = use_counts.get(control_id, 0) + 1
                pair_rows.append(
                    {
                        "pair_id": _stable_digest(
                            resolved.matching_version,
                            case_id,
                            control_id,
                            slot,
                        ),
                        "case_topology_id": case_id,
                        "control_topology_id": control_id,
                        "case_category": str(case.case_category),
                        "node_count": int(case.node_count),
                        "configuration_id": str(case.configuration_id),
                        "edge_count": int(case.edge_count),
                        "matching_stratum": str(case.matching_stratum),
                        "control_slot": slot,
                        "exact_node_count_match": True,
                        "exact_configuration_match": True,
                        "exact_edge_count_match": True,
                        "matching_version": resolved.matching_version,
                    }
                )

    pairs = pd.DataFrame(pair_rows)
    if pairs.empty:
        pairs = pd.DataFrame(
            columns=[
                "pair_id",
                "case_topology_id",
                "control_topology_id",
                "case_category",
                "node_count",
                "configuration_id",
                "edge_count",
                "matching_stratum",
                "control_slot",
                "exact_node_count_match",
                "exact_configuration_match",
                "exact_edge_count_match",
                "matching_version",
            ]
        )

    cases["matched_control_count"] = cases["topology_id"].map(
        pairs.groupby("case_topology_id").size() if not pairs.empty else {}
    ).fillna(0).astype(int)
    cases["is_exactly_matched"] = cases["topology_id"].isin(matched_case_ids)
    cases["dataset_role"] = "case"

    selected_ids = (
        set(pairs["control_topology_id"].astype(str)) if not pairs.empty else set()
    )
    selected_controls = controls.loc[controls["topology_id"].isin(selected_ids)].copy()
    selected_controls["control_use_count"] = selected_controls["topology_id"].map(
        use_counts
    ).fillna(0).astype(int)
    selected_controls["dataset_role"] = "control"
    selected_controls["case_category"] = pd.NA

    cases["control_use_count"] = 0
    selected_controls["matched_control_count"] = 0
    selected_controls["is_exactly_matched"] = False
    cohort_columns = list(classified.columns) + [
        "dataset_role",
        "matched_control_count",
        "is_exactly_matched",
        "control_use_count",
    ]
    cohort = pd.concat(
        [
            cases.reindex(columns=cohort_columns),
            selected_controls.reindex(columns=cohort_columns),
        ],
        ignore_index=True,
    ).sort_values(
        ["node_count", "configuration_id", "edge_count", "dataset_role", "topology_id"],
        kind="mergesort",
    )
    return (
        cases.reset_index(drop=True),
        selected_controls.reset_index(drop=True),
        pairs,
        cohort.reset_index(drop=True),
    )



def _validate_step40_contract(project_root: Path) -> dict[str, object]:
    audit_path = (
        project_root
        / "results"
        / "logs"
        / "property_discovery_source_audit.json"
    )
    protocol_path = (
        project_root
        / "data"
        / "property_discovery"
        / "protocol"
        / "property_discovery_protocol.json"
    )
    if not audit_path.is_file() or not protocol_path.is_file():
        raise FileNotFoundError(
            "Step 40 source audit and frozen protocol must exist before Step 41."
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if audit.get("completion_status") != "complete":
        raise RuntimeError("Step 40 source audit is not complete.")
    if audit.get("all_sources_passed") is not True:
        raise RuntimeError("Step 40 source audit did not pass all sources.")
    if audit.get("formal_libraries_read_only") is not True:
        raise RuntimeError("Step 40 did not lock formal libraries as read-only.")
    if audit.get("formal_libraries_modified") is not False:
        raise RuntimeError("Step 40 reports modified formal libraries.")
    if protocol.get("discovery_node_counts") != list(DISCOVERY_NODE_COUNTS):
        raise RuntimeError("The frozen discovery split is not nodes 4--6.")
    if protocol.get("holdout_node_counts") != [7]:
        raise RuntimeError("The frozen holdout split is not node 7.")
    if protocol.get("holdout_labels_locked_during_discovery") is not True:
        raise RuntimeError("Seven-node holdout labels are not locked.")
    return {
        "source_audit_path": str(audit_path),
        "source_audit_sha256": _sha256_file(audit_path),
        "protocol_path": str(protocol_path),
        "protocol_sha256": _sha256_file(protocol_path),
    }

def _load_discovery_master(
    project_root: Path,
    node_count: int,
) -> tuple[pd.DataFrame, Path]:
    protocol = PropertyDiscoveryProtocol()
    protocol.assert_access(
        node_count=node_count,
        phase=PropertyDiscoveryPhase.DISCOVERY,
        columns=DISCOVERY_MASTER_COLUMNS,
    )
    library_root = (
        project_root
        / "data"
        / "topology_library"
        / f"node_count={node_count}"
    )
    layout, master_path, _ = detect_library_layout(library_root)
    if layout != "single_file_parquet_v1":
        raise RuntimeError("Nodes 4--6 must use the sealed single-file Parquet layout.")
    frame = pd.read_parquet(master_path, columns=list(DISCOVERY_MASTER_COLUMNS))
    normalized = _validate_and_normalize_master(
        frame,
        expected_node_count=node_count,
    )
    return normalized, master_path


def _case_summary_rows(cases: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    grouped = cases.groupby(["node_count", "case_category"], dropna=False, sort=True)
    for (node_count, category), group in grouped:
        rows.append(
            {
                "node_count": int(node_count),
                "case_category": str(category),
                "case_count": len(group),
                "matched_case_count": int(group["is_exactly_matched"].sum()),
                "unmatched_case_count": int((~group["is_exactly_matched"]).sum()),
                "matched_pair_count": int(group["matched_control_count"].sum()),
                "exact_match_rate": float(group["is_exactly_matched"].mean()),
            }
        )
    return rows


def _match_summary_rows(
    cases: pd.DataFrame,
    controls: pd.DataFrame,
    pairs: pd.DataFrame,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for node_count in sorted(cases["node_count"].unique()):
        node_cases = cases.loc[cases["node_count"] == node_count]
        node_controls = controls.loc[controls["node_count"] == node_count]
        node_pairs = (
            pairs.loc[pairs["node_count"] == node_count]
            if not pairs.empty
            else pairs
        )
        rows.append(
            {
                "node_count": int(node_count),
                "case_count": len(node_cases),
                "matched_case_count": int(node_cases["is_exactly_matched"].sum()),
                "unmatched_case_count": int((~node_cases["is_exactly_matched"]).sum()),
                "unique_control_count": len(node_controls),
                "matched_pair_count": len(node_pairs),
                "matching_stratum_count": int(node_cases["matching_stratum"].nunique()),
                "matched_stratum_count": int(
                    node_cases.loc[
                        node_cases["is_exactly_matched"],
                        "matching_stratum",
                    ].nunique()
                ),
                "max_control_reuse_count": int(
                    node_controls["control_use_count"].max()
                    if not node_controls.empty
                    else 0
                ),
                "exact_match_rate": float(node_cases["is_exactly_matched"].mean()),
            }
        )
    return rows


def build_matched_discovery_dataset(
    project_root: str | Path,
    *,
    artifact_root: str | Path | None = None,
    policy: MatchingPolicy | None = None,
    node_counts: Iterable[int] = DISCOVERY_NODE_COUNTS,
) -> MatchedDiscoveryDatasetResult:
    """Build and audit the Step 41 matched cohort without reading holdout data."""

    project_path = Path(project_root).resolve()
    output_root = (
        project_path if artifact_root is None else Path(artifact_root).resolve()
    )
    resolved_policy = policy or MatchingPolicy()
    step40_contract = _validate_step40_contract(project_path)
    resolved_node_counts = tuple(int(value) for value in node_counts)
    if resolved_node_counts != DISCOVERY_NODE_COUNTS:
        raise ValueError("Step 41 must use the frozen 4--6 discovery environments.")

    source_frames: list[pd.DataFrame] = []
    source_paths: list[Path] = []
    source_hashes_before: dict[str, str] = {}
    per_node_front_counts: dict[str, dict[str, int]] = {}
    for node_count in resolved_node_counts:
        master, master_path = _load_discovery_master(project_path, node_count)
        source_paths.append(master_path)
        source_hashes_before[str(master_path)] = _sha256_file(master_path)
        classified = classify_discovery_rows(master)
        source_frames.append(classified)
        per_node_front_counts[str(node_count)] = {
            "source_topology_count": len(classified),
            "sealed_global_pareto_count": int(
                classified["is_node_size_global_pareto"].sum()
            ),
            "configuration_pareto_only_count": int(
                (
                    classified["is_config_pareto"]
                    & ~classified["is_node_size_global_pareto"]
                ).sum()
            ),
            "global_pareto_layer_2_count": int(
                (classified["global_pareto_layer"] == 2).sum()
            ),
            "ordinary_control_pool_count": int(
                classified["is_ordinary_control_eligible"].sum()
            ),
        }

    classified_all = pd.concat(source_frames, ignore_index=True)
    cases, controls, pairs, cohort = match_cases_to_ordinary_controls(
        classified_all, policy=resolved_policy
    )

    data_root = output_root / "data" / "property_discovery" / "matched_discovery_v1"
    results_tables = output_root / "results" / "tables"
    results_logs = output_root / "results" / "logs"

    cases_path = _atomic_write_parquet(cases, data_root / "discovery_cases.parquet")
    controls_path = _atomic_write_parquet(
        controls, data_root / "matched_ordinary_controls.parquet"
    )
    pairs_path = _atomic_write_parquet(pairs, data_root / "matched_pairs.parquet")
    cohort_path = _atomic_write_parquet(cohort, data_root / "matched_cohort.parquet")
    policy_path = _atomic_write_json(
        resolved_policy.to_payload(),
        data_root / "matching_policy.json",
    )
    case_summary_rows = _case_summary_rows(cases)
    match_summary_rows = _match_summary_rows(cases, controls, pairs)
    case_summary_path = _atomic_write_csv(
        case_summary_rows,
        results_tables / "property_discovery_case_summary.csv",
    )
    match_summary_path = _atomic_write_csv(
        match_summary_rows,
        results_tables / "property_discovery_match_summary.csv",
    )

    source_hashes_after = {str(path): _sha256_file(path) for path in source_paths}
    formal_libraries_modified = source_hashes_before != source_hashes_after
    if formal_libraries_modified:
        raise RuntimeError("A sealed discovery master changed during matching.")

    unmatched_case_count = int((~cases["is_exactly_matched"]).sum())
    exact_match_rate = float(cases["is_exactly_matched"].mean())
    output_paths = [
        cases_path,
        controls_path,
        pairs_path,
        cohort_path,
        policy_path,
        case_summary_path,
        match_summary_path,
    ]
    output_hashes = {str(path): _sha256_file(path) for path in output_paths}
    audit_payload: dict[str, object] = {
        "matching_version": PROPERTY_DISCOVERY_MATCHING_VERSION,
        "completion_status": "complete",
        "property_discovery_started": True,
        "seven_node_holdout_evaluation_started": False,
        "holdout_labels_accessed": False,
        "discovery_node_counts": list(DISCOVERY_NODE_COUNTS),
        "source_topology_count": len(classified_all),
        "case_count": len(cases),
        "global_pareto_case_count": int(
            (cases["case_category"] == "global_pareto").sum()
        ),
        "configuration_pareto_only_case_count": int(
            (cases["case_category"] == "configuration_pareto_only").sum()
        ),
        "second_layer_case_count": int(
            (cases["case_category"] == "global_pareto_layer_2").sum()
        ),
        "unique_control_count": len(controls),
        "matched_pair_count": len(pairs),
        "unmatched_case_count": unmatched_case_count,
        "exact_match_rate": exact_match_rate,
        "exact_match_contract": {
            "node_count": True,
            "configuration_id": True,
            "edge_count": True,
        },
        "ordinary_control_contract": (
            "Controls are neither global Pareto, configuration Pareto, nor exact "
            "second global Pareto layer members."
        ),
        "per_node_front_counts": per_node_front_counts,
        "source_master_sha256_before": source_hashes_before,
        "source_master_sha256_after": source_hashes_after,
        "formal_libraries_modified": formal_libraries_modified,
        "policy": resolved_policy.to_payload(),
        "step40_contract": step40_contract,
        "outputs": output_hashes,
        "research_boundary": (
            "This matched cohort is built from nodes 4--6 only. Seven-node targets "
            "remain sealed until a future rule manifest is frozen."
        ),
    }
    audit_path = _atomic_write_json(
        audit_payload,
        results_logs / "property_discovery_matched_dataset_audit.json",
    )
    manifest_payload = {
        "manifest_version": "property-discovery-matched-manifest-1.0.0",
        "matching_version": PROPERTY_DISCOVERY_MATCHING_VERSION,
        "artifact_count": len(output_paths) + 1,
        "artifacts": {
            **output_hashes,
            str(audit_path): _sha256_file(audit_path),
        },
        "formal_libraries_modified": False,
    }
    manifest_path = _atomic_write_json(
        manifest_payload,
        results_logs / "property_discovery_matched_dataset_manifest.json",
    )

    return MatchedDiscoveryDatasetResult(
        matching_version=PROPERTY_DISCOVERY_MATCHING_VERSION,
        cases_parquet=cases_path,
        controls_parquet=controls_path,
        pairs_parquet=pairs_path,
        cohort_parquet=cohort_path,
        case_summary_csv=case_summary_path,
        match_summary_csv=match_summary_path,
        policy_json=policy_path,
        audit_json=audit_path,
        manifest_json=manifest_path,
        source_topology_count=len(classified_all),
        case_count=len(cases),
        unique_control_count=len(controls),
        matched_pair_count=len(pairs),
        unmatched_case_count=unmatched_case_count,
        exact_match_rate=exact_match_rate,
    )


__all__ = [
    "CASE_CATEGORY_ORDER",
    "DEFAULT_CONTROLS_PER_CASE",
    "DEFAULT_MATCHING_SEED",
    "DISCOVERY_MASTER_COLUMNS",
    "PROPERTY_DISCOVERY_MATCHING_VERSION",
    "MatchedDiscoveryDatasetResult",
    "MatchingPolicy",
    "build_matched_discovery_dataset",
    "classify_discovery_rows",
    "exact_first_two_global_pareto_layers",
    "match_cases_to_ordinary_controls",
]
