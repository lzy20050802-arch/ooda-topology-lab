"""First exact objective reveal for the frozen Step 53 eight-node cohort.

Phase D is the first phase permitted to compute eight-node R1, strict
T_0.02^math, and J_wc.  Candidate membership and validation interpretation are
already sealed by Phases B/C and cannot be changed here.  Any Pareto result is
therefore a candidate-cohort Pareto result only.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Mapping, Sequence

import numpy as np
from scipy.linalg import eigvals, solve_continuous_lyapunov

from ooda_topology.analysis.pareto import compare_exact_fractions
from ooda_topology.metrics import (
    FORMAL_SETTLING_TIME_TOLERANCE,
    compare_error_energies,
    compare_settling_times,
    strict_worst_case_settling_time,
)
from ooda_topology.property_discovery.pipeline_utils import (
    atomic_write_json,
    sha256_file,
    validate_artifact_manifest,
)
from ooda_topology.search.eight_node_candidate_cohort import (
    FOLLOWER_COUNT,
    grounded_laplacian_from_core,
    verify_frozen_candidate_cohort,
)
from ooda_topology.search.eight_node_validation_policy import (
    CANDIDATE_CODES_RELATIVE_PATH,
    CANDIDATE_TABLE_RELATIVE_PATH,
    EXPECTED_CANDIDATE_COUNT,
    EXPECTED_CANDIDATE_MEMBERSHIP_SHA256,
    EXPECTED_CANDIDATE_TABLE_SHA256,
    EXPECTED_FEATURE_DIRECTIONS,
    PRIMARY_CONSTRUCTION_CONTROLS,
    SELECTOR_BASELINE_PLAN,
    STEP53_PHASE_C_VERSION,
)
from ooda_topology.search.performance_core_factorization import (
    is_root_reachable_core,
)

STEP53_PHASE_D_VERSION: Final[str] = "eight-node-objective-reveal-1.0.3"
THRESHOLD: Final[float] = 0.02
DEFAULT_WORKERS: Final[int] = 8
DEFAULT_BATCH_SIZE: Final[int] = 50
SETTLING_SUBDIVISION_BUDGETS: Final[tuple[int, ...]] = (
    200_000,
    1_000_000,
    5_000_000,
    25_000_000,
    100_000_000,
)
_MAXIMUM_SUBDIVISIONS_ERROR: Final[str] = (
    "The strict settling-time search exceeded maximum_subdivisions."
)
COMPATIBLE_CHECKPOINT_VERSIONS: Final[frozenset[str]] = frozenset(
    {
        "eight-node-objective-reveal-1.0.1",
        "eight-node-objective-reveal-1.0.2",
        STEP53_PHASE_D_VERSION,
    }
)

PHASE_C_POLICY_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_validation_policy.json"
)
PHASE_C_AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_validation_policy_audit.json"
)
PHASE_C_MANIFEST_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_validation_policy_manifest.json"
)
CHECKPOINT_RELATIVE_DIR: Final[str] = (
    "data/intermediate/step53_phase_d_objective_reveal/checkpoints"
)
OBJECTIVE_TABLE_RELATIVE_PATH: Final[str] = (
    "results/tables/step53_eight_node_objective_reveal.csv"
)
PARETO_TABLE_RELATIVE_PATH: Final[str] = (
    "results/tables/step53_eight_node_candidate_pareto.csv"
)
FEATURE_TABLE_RELATIVE_PATH: Final[str] = (
    "results/tables/step53_eight_node_feature_replication.csv"
)
SELECTOR_TABLE_RELATIVE_PATH: Final[str] = (
    "results/tables/step53_eight_node_selector_validation.csv"
)
AUDIT_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_objective_reveal_audit.json"
)
MANIFEST_RELATIVE_PATH: Final[str] = (
    "results/logs/step53_eight_node_objective_reveal_manifest.json"
)

OBJECTIVE_FIELDS: Final[tuple[str, ...]] = (
    "phase_d_version",
    "candidate_id",
    "canonical_core_code",
    "core_edge_count",
    "single_edge_survive_count",
    "single_edge_survival_total",
    "single_edge_failure_retention_R1",
    "strict_settling_time_T_0.02_math",
    "strict_settling_crossing_estimate",
    "strict_settling_interval_width",
    "strict_settling_function_evaluations",
    "worst_case_error_energy_J_wc",
    "lyapunov_min_eigenvalue",
    "lyapunov_residual_relative",
)


@dataclass(frozen=True, slots=True)
class ObjectiveRecord:
    """Exact formal objectives and numerical certification diagnostics."""

    candidate_id: str
    code: int
    edge_count: int
    survive_count: int
    settling_time: float
    crossing_estimate: float
    settling_interval_width: float
    settling_function_evaluations: int
    energy: float
    lyapunov_min_eigenvalue: float
    lyapunov_residual_relative: float

    @property
    def retention(self) -> float:
        return self.survive_count / self.edge_count


def single_edge_survive_count(code: int) -> int:
    """Return the exact number of core-edge deletions preserving reachability."""

    remaining = int(code)
    survive = 0
    while remaining:
        edge_bit = remaining & -remaining
        if is_root_reachable_core(int(code) ^ edge_bit, FOLLOWER_COUNT):
            survive += 1
        remaining ^= edge_bit
    return survive


def energy_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """Compute J_wc with the frozen energy-1.0.0 numerical checks."""

    follower_count = matrix.shape[0]
    eigenvalues = eigvals(matrix)
    margin = float(np.min(np.real(eigenvalues)))
    matrix_norm = float(np.linalg.norm(matrix, ord=2))
    machine_epsilon = np.finfo(np.float64).eps
    stability_tolerance = (
        512.0
        * machine_epsilon
        * follower_count
        * max(1.0, matrix_norm)
    )
    if margin <= stability_tolerance:
        raise RuntimeError("Grounded Laplacian is not certified positive stable.")

    condition_number = float(np.linalg.cond(matrix, p=2))
    if not math.isfinite(condition_number):
        raise RuntimeError("Grounded Laplacian condition number is not finite.")

    identity = np.eye(follower_count, dtype=np.float64)
    raw_solution = solve_continuous_lyapunov(matrix.T, identity)
    solution = 0.5 * (raw_solution + raw_solution.T)
    lyapunov_eigenvalues = np.linalg.eigvalsh(solution)
    minimum = float(lyapunov_eigenvalues[0])
    maximum = float(lyapunov_eigenvalues[-1])
    solution_norm = float(np.linalg.norm(solution, ord=2))
    positive_tolerance = (
        4096.0
        * machine_epsilon
        * follower_count
        * max(1.0, solution_norm)
    )
    if minimum <= positive_tolerance or maximum <= 0.0:
        raise RuntimeError("Lyapunov solution is not certified positive definite.")

    left_term = matrix.T @ solution
    right_term = solution @ matrix
    residual = left_term + right_term - identity
    residual_norm = float(np.linalg.norm(residual, ord="fro"))
    residual_scale = max(
        float(np.linalg.norm(identity, ord="fro")),
        float(
            np.linalg.norm(left_term, ord="fro")
            + np.linalg.norm(right_term, ord="fro")
        ),
    )
    relative_residual = residual_norm / residual_scale
    residual_tolerance = (
        4096.0
        * machine_epsilon
        * follower_count
        * max(1.0, condition_number)
    )
    if relative_residual > residual_tolerance:
        raise RuntimeError("Lyapunov residual exceeds frozen numerical tolerance.")
    return maximum, minimum, relative_residual


def _strict_settling_with_escalating_subdivision_budget(
    matrix: np.ndarray,
):
    """Run the frozen strict solver with deterministic resource escalation.

    ``maximum_subdivisions`` limits proof-search work only. Increasing it does
    not relax the threshold, the formal time tolerance, or any certification
    condition. This is the same recovery principle used by the sealed
    seven-node formal strict-dynamics stage.
    """

    for attempt_index, subdivision_budget in enumerate(
        SETTLING_SUBDIVISION_BUDGETS
    ):
        try:
            return strict_worst_case_settling_time(
                matrix,
                THRESHOLD,
                time_tolerance=FORMAL_SETTLING_TIME_TOLERANCE,
                maximum_subdivisions=subdivision_budget,
            )
        except RuntimeError as error:
            is_budget_exhaustion = str(error) == _MAXIMUM_SUBDIVISIONS_ERROR
            is_last_attempt = (
                attempt_index == len(SETTLING_SUBDIVISION_BUDGETS) - 1
            )
            if not is_budget_exhaustion or is_last_attempt:
                raise

    raise RuntimeError("Unreachable subdivision-budget escalation state.")


def evaluate_candidate(candidate_id: str, code: int) -> ObjectiveRecord:
    """Compute the three revealed objectives for one frozen core."""

    edge_count = int(code).bit_count()
    if edge_count <= 0:
        raise ValueError("Frozen candidate must contain at least one core edge.")
    if not is_root_reachable_core(int(code), FOLLOWER_COUNT):
        raise ValueError("Frozen candidate must remain root reachable.")

    matrix = grounded_laplacian_from_core(int(code))
    energy, lyapunov_minimum, lyapunov_residual = energy_from_matrix(matrix)
    settling = _strict_settling_with_escalating_subdivision_budget(matrix)
    interval_width = float(
        settling.settling_time_upper_bound
        - settling.last_uncertified_interval_start
    )
    allowed_width = FORMAL_SETTLING_TIME_TOLERANCE * (1.0 + 1e-9)
    if interval_width > allowed_width:
        raise RuntimeError("Strict settling interval exceeds frozen tolerance.")

    return ObjectiveRecord(
        candidate_id=candidate_id,
        code=int(code),
        edge_count=edge_count,
        survive_count=single_edge_survive_count(int(code)),
        settling_time=float(settling.settling_time_upper_bound),
        crossing_estimate=float(settling.crossing_estimate),
        settling_interval_width=interval_width,
        settling_function_evaluations=int(settling.function_evaluation_count),
        energy=energy,
        lyapunov_min_eigenvalue=lyapunov_minimum,
        lyapunov_residual_relative=lyapunov_residual,
    )


def objective_record_to_row(record: ObjectiveRecord) -> dict[str, object]:
    """Convert one result to the frozen objective-table schema."""

    return {
        "phase_d_version": STEP53_PHASE_D_VERSION,
        "candidate_id": record.candidate_id,
        "canonical_core_code": record.code,
        "core_edge_count": record.edge_count,
        "single_edge_survive_count": record.survive_count,
        "single_edge_survival_total": record.edge_count,
        "single_edge_failure_retention_R1": record.retention,
        "strict_settling_time_T_0.02_math": record.settling_time,
        "strict_settling_crossing_estimate": record.crossing_estimate,
        "strict_settling_interval_width": record.settling_interval_width,
        "strict_settling_function_evaluations": (
            record.settling_function_evaluations
        ),
        "worst_case_error_energy_J_wc": record.energy,
        "lyapunov_min_eigenvalue": record.lyapunov_min_eigenvalue,
        "lyapunov_residual_relative": record.lyapunov_residual_relative,
    }


def _worker(payload: tuple[str, int]) -> dict[str, object]:
    return objective_record_to_row(evaluate_candidate(*payload))


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    fields: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        delete=False,
        dir=path.parent,
    )
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(stream.name, path)
    finally:
        if os.path.exists(stream.name):
            os.unlink(stream.name)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_reveal_inputs(project_root: Path) -> dict[str, object]:
    """Verify Phase B/C seals before the first objective access."""

    root = project_root.resolve()
    cohort = verify_frozen_candidate_cohort(root)
    if int(cohort["candidate_count"]) != EXPECTED_CANDIDATE_COUNT:
        raise RuntimeError("Frozen candidate count changed before reveal.")

    codes_path = root / CANDIDATE_CODES_RELATIVE_PATH
    table_path = root / CANDIDATE_TABLE_RELATIVE_PATH
    if sha256_file(codes_path) != EXPECTED_CANDIDATE_MEMBERSHIP_SHA256:
        raise RuntimeError("Candidate membership changed before reveal.")
    if sha256_file(table_path) != EXPECTED_CANDIDATE_TABLE_SHA256:
        raise RuntimeError("Candidate table changed before reveal.")

    policy_path = root / PHASE_C_POLICY_RELATIVE_PATH
    audit_path = root / PHASE_C_AUDIT_RELATIVE_PATH
    manifest_path = root / PHASE_C_MANIFEST_RELATIVE_PATH
    for path in (policy_path, audit_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest = validate_artifact_manifest(
        manifest_path,
        project_root=root,
        required_artifact_count=2,
    )
    policy = json.loads(policy_path.read_text(encoding="utf-8-sig"))
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    if policy.get("phase_c_version") != STEP53_PHASE_C_VERSION:
        raise RuntimeError("Phase-C validation-policy version changed.")
    if policy.get("validation_policy_frozen") is not True:
        raise RuntimeError("Phase-C validation policy is not frozen.")
    if audit.get("eight_node_objective_metrics_computed") is not False:
        raise RuntimeError("Pre-reveal Phase-C audit boundary changed.")
    return {"cohort": cohort, "phase_c_manifest": manifest}


def dominates(
    first: Mapping[str, object],
    second: Mapping[str, object],
) -> bool:
    """Return exact/tolerance-aware four-objective domination."""

    first_cost = int(first["core_edge_count"])
    second_cost = int(second["core_edge_count"])
    if first_cost < second_cost:
        cost_comparison = -1
    elif first_cost > second_cost:
        cost_comparison = 1
    else:
        cost_comparison = 0

    robustness_comparison = -compare_exact_fractions(
        int(first["single_edge_survive_count"]),
        int(first["single_edge_survival_total"]),
        int(second["single_edge_survive_count"]),
        int(second["single_edge_survival_total"]),
    )
    settling_comparison = compare_settling_times(
        float(first["strict_settling_time_T_0.02_math"]),
        float(second["strict_settling_time_T_0.02_math"]),
    )
    energy_comparison = compare_error_energies(
        float(first["worst_case_error_energy_J_wc"]),
        float(second["worst_case_error_energy_J_wc"]),
    )
    comparisons = (
        cost_comparison,
        robustness_comparison,
        settling_comparison,
        energy_comparison,
    )
    return all(value <= 0 for value in comparisons) and any(
        value < 0 for value in comparisons
    )


def candidate_pareto_mask(
    rows: Sequence[Mapping[str, object]],
) -> list[bool]:
    """Label Pareto members only within the frozen candidate cohort."""

    mask = [True] * len(rows)
    for target_index, target in enumerate(rows):
        for source_index, source in enumerate(rows):
            if source_index == target_index:
                continue
            if dominates(source, target):
                mask[target_index] = False
                break
    return mask


def average_tie_percentiles(values: Sequence[float]) -> list[float]:
    """Return ascending average-tie percentile ranks on [0, 1]."""

    count = len(values)
    if count <= 1:
        return [0.5] * count
    order = sorted(range(count), key=lambda index: values[index])
    ranks = [0.0] * count
    start = 0
    while start < count:
        end = start + 1
        while end < count and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = 0.5 * (start + end - 1)
        percentile = average_rank / (count - 1)
        for position in range(start, end):
            ranks[order[position]] = percentile
        start = end
    return ranks


def feature_replication_rows(
    candidate_rows: Sequence[Mapping[str, object]],
    pareto_mask: Sequence[bool],
) -> list[dict[str, object]]:
    """Apply the frozen cost-stratified direction-replication protocol."""

    output: list[dict[str, object]] = []
    edge_counts = sorted(
        {int(row["core_edge_count"]) for row in candidate_rows}
    )
    for feature, direction in EXPECTED_FEATURE_DIRECTIONS.items():
        layer_differences: list[float] = []
        informative_count = 0
        expected_direction_count = 0
        for edge_count in edge_counts:
            indices = [
                index
                for index, row in enumerate(candidate_rows)
                if int(row["core_edge_count"]) == edge_count
            ]
            pareto_indices = [index for index in indices if pareto_mask[index]]
            dominated_indices = [
                index for index in indices if not pareto_mask[index]
            ]
            if not pareto_indices or not dominated_indices:
                continue
            values = [float(candidate_rows[index][feature]) for index in indices]
            if max(values) == min(values):
                continue
            ranks = average_tie_percentiles(values)
            rank_by_index = {
                index: ranks[position]
                for position, index in enumerate(indices)
            }
            pareto_mean = float(
                np.mean([rank_by_index[index] for index in pareto_indices])
            )
            dominated_mean = float(
                np.mean([rank_by_index[index] for index in dominated_indices])
            )
            difference = pareto_mean - dominated_mean
            layer_differences.append(difference)
            informative_count += 1
            expected = (
                direction.startswith("higher") and difference > 0.0
            ) or (
                direction.startswith("lower") and difference < 0.0
            )
            if expected:
                expected_direction_count += 1

        pooled_difference = (
            float(np.median(layer_differences)) if layer_differences else 0.0
        )
        pooled_replication = (
            direction.startswith("higher") and pooled_difference > 0.0
        ) or (
            direction.startswith("lower") and pooled_difference < 0.0
        )
        strict_replication = (
            informative_count >= 2
            and expected_direction_count == informative_count
        )
        output.append(
            {
                "feature_name": feature,
                "expected_direction": direction,
                "informative_edge_layer_count": informative_count,
                "expected_direction_edge_layer_count": expected_direction_count,
                "median_pareto_minus_dominated_percentile_rank": (
                    pooled_difference
                ),
                "pooled_replication": pooled_replication,
                "strict_cross_edge_replication": strict_replication,
            }
        )
    return output


def _candidate_tags(row: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        item for item in str(row["selection_tags"]).split("|") if item
    )


def selector_validation_rows(
    candidate_rows: Sequence[Mapping[str, object]],
    objectives: Mapping[str, Mapping[str, object]],
) -> list[dict[str, object]]:
    """Compute frozen selector-versus-diversity objective win/tie/loss."""

    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in candidate_rows:
        grouped.setdefault(str(row["structural_stratum"]), []).append(row)

    result: list[dict[str, object]] = []
    for plan in SELECTOR_BASELINE_PLAN:
        selector = plan["selector"]
        baseline = plan["baseline"]
        counts = {metric: [0, 0, 0] for metric in ("R1", "T", "J")}
        pair_count = 0
        for rows in grouped.values():
            selector_rows = [
                row
                for row in rows
                if selector in _candidate_tags(row)
                and baseline not in _candidate_tags(row)
            ]
            baseline_rows = [
                row
                for row in rows
                if baseline in _candidate_tags(row)
                and selector not in _candidate_tags(row)
            ]
            if not selector_rows or not baseline_rows:
                continue
            for selector_row in selector_rows:
                for baseline_row in baseline_rows:
                    selector_objective = objectives[
                        str(selector_row["candidate_id"])
                    ]
                    baseline_objective = objectives[
                        str(baseline_row["candidate_id"])
                    ]
                    robustness = compare_exact_fractions(
                        int(selector_objective["single_edge_survive_count"]),
                        int(selector_objective["single_edge_survival_total"]),
                        int(baseline_objective["single_edge_survive_count"]),
                        int(baseline_objective["single_edge_survival_total"]),
                    )
                    settling = -compare_settling_times(
                        float(
                            selector_objective[
                                "strict_settling_time_T_0.02_math"
                            ]
                        ),
                        float(
                            baseline_objective[
                                "strict_settling_time_T_0.02_math"
                            ]
                        ),
                    )
                    energy = -compare_error_energies(
                        float(
                            selector_objective[
                                "worst_case_error_energy_J_wc"
                            ]
                        ),
                        float(
                            baseline_objective[
                                "worst_case_error_energy_J_wc"
                            ]
                        ),
                    )
                    for metric, comparison in (
                        ("R1", robustness),
                        ("T", settling),
                        ("J", energy),
                    ):
                        bucket = 0 if comparison > 0 else 1 if comparison == 0 else 2
                        counts[metric][bucket] += 1
                    pair_count += 1
        for metric in ("R1", "T", "J"):
            result.append(
                {
                    "selector": selector,
                    "baseline": baseline,
                    "objective": metric,
                    "comparison_pair_count": pair_count,
                    "win_count": counts[metric][0],
                    "tie_count": counts[metric][1],
                    "loss_count": counts[metric][2],
                }
            )
    return result


def _evaluate_batch(
    batch: Sequence[tuple[str, int]],
    workers: int,
) -> list[dict[str, object]]:
    expected_ids = [candidate_id for candidate_id, _ in batch]
    if workers == 1:
        return [_worker(item) for item in batch]
    completed: dict[str, dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_worker, item): item[0]
            for item in batch
        }
        for future in as_completed(futures):
            candidate_id = futures[future]
            completed[candidate_id] = future.result()
    return [completed[candidate_id] for candidate_id in expected_ids]




def _normalize_checkpoint_rows(
    batch_rows: Sequence[Mapping[str, object]],
    expected_ids: Sequence[str],
) -> list[dict[str, object]]:
    """Validate checkpoint identity/version and normalize compatible rows.

    Phase D v1.0.1 used the same objective definitions and numerical
    tolerances. Its successfully completed batches remain valid under v1.0.2;
    the only change is deterministic subdivision-budget escalation for rare
    difficult strict-settling searches.
    """

    actual_ids = [str(row["candidate_id"]) for row in batch_rows]
    if actual_ids != list(expected_ids):
        raise RuntimeError("Objective checkpoint identity mismatch.")
    versions = {str(row.get("phase_d_version", "")) for row in batch_rows}
    if len(versions) != 1 or not versions.issubset(
        COMPATIBLE_CHECKPOINT_VERSIONS
    ):
        raise RuntimeError("Objective checkpoint version mismatch.")

    normalized: list[dict[str, object]] = []
    for row in batch_rows:
        current = dict(row)
        current["phase_d_version"] = STEP53_PHASE_D_VERSION
        normalized.append(current)
    return normalized


def candidate_pairs_from_frozen_membership(
    codes: Sequence[object],
    candidate_rows: Sequence[Mapping[str, object]],
) -> list[tuple[str, int]]:
    """Align table candidate IDs to the frozen globally sorted membership vector.

    Phase B intentionally freezes membership as a globally sorted uint64 vector,
    while its human-readable CSV is ordered by edge count and then core code.
    Membership equality, not row-order equality, is the sealed contract.
    """

    rows_by_code: dict[int, Mapping[str, object]] = {}
    for row in candidate_rows:
        code = int(row["canonical_core_code"])
        if code in rows_by_code:
            raise RuntimeError("Frozen candidate table contains duplicate core codes.")
        rows_by_code[code] = row

    frozen_codes = [int(code) for code in codes]
    if len(rows_by_code) != len(candidate_rows):
        raise RuntimeError("Frozen candidate table core-code uniqueness changed.")
    if set(rows_by_code) != set(frozen_codes):
        raise RuntimeError("Candidate table membership differs from frozen NPY membership.")

    return [
        (str(rows_by_code[code]["candidate_id"]), code)
        for code in frozen_codes
    ]


def _write_json_object(path: Path, payload: Mapping[str, object]) -> None:
    """Write a JSON mapping using the shared payload-first atomic writer API."""

    atomic_write_json(payload, path)


def run_objective_reveal(
    project_root: Path,
    *,
    workers: int = DEFAULT_WORKERS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Compute, checkpoint, interpret, and seal the first objective reveal."""

    root = project_root.resolve()
    verify_reveal_inputs(root)
    if workers <= 0 or batch_size <= 0:
        raise ValueError("workers and batch_size must be positive.")

    codes = np.load(root / CANDIDATE_CODES_RELATIVE_PATH, allow_pickle=False)
    candidate_rows = _read_csv(root / CANDIDATE_TABLE_RELATIVE_PATH)
    if len(codes) != EXPECTED_CANDIDATE_COUNT:
        raise RuntimeError("Frozen candidate membership length changed.")
    if len(candidate_rows) != EXPECTED_CANDIDATE_COUNT:
        raise RuntimeError("Frozen candidate table length changed.")

    candidate_pairs = candidate_pairs_from_frozen_membership(codes, candidate_rows)

    checkpoint_dir = root / CHECKPOINT_RELATIVE_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    batches = [
        candidate_pairs[start : start + batch_size]
        for start in range(0, len(candidate_pairs), batch_size)
    ]
    rows_by_id: dict[str, dict[str, object]] = {}
    computed_count = 0
    resumed_count = 0

    for batch_index, batch in enumerate(batches):
        checkpoint_path = checkpoint_dir / f"batch_{batch_index:04d}.csv"
        expected_ids = [candidate_id for candidate_id, _ in batch]
        if checkpoint_path.is_file():
            batch_rows = _normalize_checkpoint_rows(
                _read_csv(checkpoint_path),
                expected_ids,
            )
            resumed_count += 1
        else:
            batch_rows = _evaluate_batch(batch, workers)
            _write_csv(checkpoint_path, batch_rows, OBJECTIVE_FIELDS)
            computed_count += 1

        for row in batch_rows:
            rows_by_id[str(row["candidate_id"])] = dict(row)
        print(
            "[step53 phase-d objective progress] "
            f"batches={batch_index + 1}/{len(batches)} "
            f"computed={computed_count} resumed={resumed_count}",
            flush=True,
        )

    objective_rows = [
        rows_by_id[candidate_id] for candidate_id, _ in candidate_pairs
    ]
    objective_path = root / OBJECTIVE_TABLE_RELATIVE_PATH
    _write_csv(objective_path, objective_rows, OBJECTIVE_FIELDS)

    pareto_mask = candidate_pareto_mask(objective_rows)
    pareto_rows: list[dict[str, object]] = []
    for candidate_row, objective_row, is_pareto in zip(
        candidate_rows,
        objective_rows,
        pareto_mask,
        strict=True,
    ):
        combined: dict[str, object] = dict(candidate_row)
        combined.update(objective_row)
        combined["is_candidate_cohort_pareto"] = bool(is_pareto)
        pareto_rows.append(combined)
    pareto_path = root / PARETO_TABLE_RELATIVE_PATH
    _write_csv(pareto_path, pareto_rows, list(pareto_rows[0]))

    feature_rows = feature_replication_rows(candidate_rows, pareto_mask)
    feature_path = root / FEATURE_TABLE_RELATIVE_PATH
    _write_csv(feature_path, feature_rows, list(feature_rows[0]))

    objective_by_id = {
        str(row["candidate_id"]): row for row in objective_rows
    }
    selector_rows = selector_validation_rows(candidate_rows, objective_by_id)
    selector_path = root / SELECTOR_TABLE_RELATIVE_PATH
    _write_csv(selector_path, selector_rows, list(selector_rows[0]))

    feature_by_name = {
        str(row["feature_name"]): row for row in feature_rows
    }
    primary_directional = all(
        bool(feature_by_name[name]["pooled_replication"])
        for name in PRIMARY_CONSTRUCTION_CONTROLS
    )
    primary_strict = all(
        bool(feature_by_name[name]["strict_cross_edge_replication"])
        for name in PRIMARY_CONSTRUCTION_CONTROLS
    )
    all_ten_directional = all(
        bool(row["pooled_replication"]) for row in feature_rows
    )

    audit_path = root / AUDIT_RELATIVE_PATH
    maximum_interval_width = max(
        float(row["strict_settling_interval_width"]) for row in objective_rows
    )
    maximum_lyapunov_residual = max(
        float(row["lyapunov_residual_relative"]) for row in objective_rows
    )
    audit: dict[str, object] = {
        "phase_d_version": STEP53_PHASE_D_VERSION,
        "compatible_checkpoint_versions": sorted(
            COMPATIBLE_CHECKPOINT_VERSIONS
        ),
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "candidate_membership_sha256": EXPECTED_CANDIDATE_MEMBERSHIP_SHA256,
        "objective_reveal_performed": True,
        "eight_node_objective_labels_accessed": True,
        "eight_node_objective_metrics_computed": True,
        "objective_batch_count": len(batches),
        "computed_batch_count": computed_count,
        "resumed_batch_count": resumed_count,
        "maximum_strict_settling_interval_width": maximum_interval_width,
        "maximum_lyapunov_residual_relative": maximum_lyapunov_residual,
        "candidate_cohort_pareto_count": int(sum(pareto_mask)),
        "primary_controls_directionally_supported": primary_directional,
        "primary_controls_strictly_supported": primary_strict,
        "all_ten_features_directionally_replicated": all_ten_directional,
        "candidate_pareto_claim_scope": "frozen_candidate_cohort_only",
        "global_eight_node_pareto_claim_allowed": False,
        "global_optimality_claim_allowed": False,
        "universal_theorem_claim_allowed": False,
        "formal_libraries_modified": False,
        "formal_evidence_modified": False,
        "theorem_candidate_proof_status_modified": False,
        "full_performance_core_count_known": False,
        "formal_eight_node_search_started": False,
        "global_eight_node_production_authorized": False,
    }
    _write_json_object(audit_path, audit)

    artifacts = (
        objective_path,
        pareto_path,
        feature_path,
        selector_path,
        audit_path,
    )
    manifest = {
        "phase_d_version": STEP53_PHASE_D_VERSION,
        "artifact_count": len(artifacts),
        "artifacts": {
            str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
            for path in artifacts
        },
    }
    manifest_path = root / MANIFEST_RELATIVE_PATH
    _write_json_object(manifest_path, manifest)

    return {
        **audit,
        "objective_table_sha256": sha256_file(objective_path),
        "pareto_table_sha256": sha256_file(pareto_path),
        "manifest_path": str(manifest_path),
    }
