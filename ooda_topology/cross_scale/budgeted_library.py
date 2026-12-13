"""Budget-aware strict evaluation and resumable library acceptance.

This layer consumes target-free candidate batches from any generator. It does
not rank candidates using true metrics: candidates are evaluated in the given
order and accepted only after the common strict evaluator confirms them.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Literal, Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.constructive_certificate import evaluate_certified_or_strict
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.core import is_root_reachable
from ooda_topology.search.performance_core_factorization import edges_to_performance_core


@dataclass(frozen=True, slots=True)
class BudgetedLibraryResult:
    status: str
    target_k: int
    qualified_count: int
    strict_evaluations: int
    unique_candidate_count: int
    first_qualified_active_seconds: float | None
    active_seconds: float
    strict_rows: tuple[dict[str, object], ...]
    checkpoint_path: str | None


@dataclass(frozen=True, slots=True)
class EndToEndLibraryResult:
    route: str
    generation_seconds: float
    generation_attempted_count: int
    candidate_count: int
    total_active_seconds: float
    evaluation: BudgetedLibraryResult


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    integrity_payload = dict(payload)
    integrity_payload["state_sha256"] = _sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8"))
    encoded = json.dumps(integrity_payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _qualifies(row: dict[str, object], profile: TaskProfile, edge_count: int) -> bool:
    constraints = profile.constraints
    if constraints.minimum_r1 is not None:
        from fractions import Fraction

        if Fraction(int(row["survive_count"]), edge_count) < constraints.minimum_r1:
            return False
    if (constraints.maximum_settling_time is not None
            and float(row["T_0.02_math"]) > constraints.maximum_settling_time):
        return False
    if (constraints.maximum_error_energy is not None
            and float(row["J_wc"]) > constraints.maximum_error_energy):
        return False
    return constraints.maximum_edge_count is None or edge_count <= constraints.maximum_edge_count


def _strict_row(condition: GenerationCondition, candidate: GeneratedStructure,
                profile: TaskProfile) -> dict[str, object]:
    if len(candidate.canonical_edges) != condition.edge_budget:
        raise ValueError("Candidate edge count does not match the frozen condition")
    if not is_root_reachable(condition.configuration, candidate.canonical_edges):
        raise ValueError("Candidate is not root reachable under the frozen condition")
    incoming, code = edges_to_performance_core(condition.configuration, candidate.canonical_edges)
    record, backend = evaluate_certified_or_strict(
        candidate.topology_id, code, condition.node_count - 1
    )
    edge_count = record.edge_count + incoming
    survive_count = record.survive_count + incoming
    row: dict[str, object] = {
        "topology_id": candidate.topology_id,
        "route": candidate.route,
        "seed": candidate.seed,
        "attempt_index": candidate.attempt_index,
        "edges": [list(edge) for edge in candidate.canonical_edges],
        "edge_count": edge_count,
        "survive_count": survive_count,
        "root_incoming_edges_restored_analytically": incoming,
        "R1": survive_count / edge_count,
        "T_0.02_math": record.settling_time,
        "J_wc": record.energy,
        "backend": backend,
        "strictly_verified": True,
    }
    row["task_qualified"] = _qualifies(row, profile, edge_count)
    return row


def run_strict_library(
    condition: GenerationCondition,
    candidates: Sequence[GeneratedStructure],
    profile: TaskProfile,
    *,
    target_k: int,
    strict_budget: int,
    wall_clock_budget_seconds: float,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    initial_active_seconds: float = 0.0,
) -> BudgetedLibraryResult:
    """Strictly evaluate candidates until K, time, or evaluation budget ends.

    The wall-clock limit is checked between strict calls; an in-flight strict
    evaluation is never interrupted and can overrun the soft time limit.
    Checkpoints are atomic and bind the exact condition, task, candidate IDs,
    and K. Later invocations may extend (but not shrink below consumed work)
    the strict/time budgets. Resumed timing is cumulative active compute time;
    downtime between invocations is excluded.
    """
    if type(target_k) is not int or target_k <= 0:
        raise ValueError("target_k must be a positive integer")
    if type(strict_budget) is not int or strict_budget <= 0:
        raise ValueError("strict_budget must be a positive integer")
    if (isinstance(wall_clock_budget_seconds, bool)
            or not isinstance(wall_clock_budget_seconds, (int, float))
            or wall_clock_budget_seconds <= 0):
        raise ValueError("wall_clock_budget_seconds must be positive")
    if (isinstance(initial_active_seconds, bool)
            or not isinstance(initial_active_seconds, (int, float))
            or initial_active_seconds < 0):
        raise ValueError("initial_active_seconds must be non-negative")
    if not isinstance(profile, TaskProfile):
        raise ValueError("profile must be a TaskProfile")
    ids = [item.topology_id for item in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Candidate batch must be deduplicated by topology_id")
    if any(item.seed < 0 for item in candidates):
        raise ValueError("Candidate seeds must be non-negative")

    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    signature_payload = {
        "condition": condition.to_payload(), "task_profile": profile.to_payload(),
        "candidate_ids": ids, "target_k": target_k,
        "schema": "budgeted-strict-library-1.0.0",
    }
    signature = _sha256(json.dumps(signature_payload, sort_keys=True,
                                  separators=(",", ":")).encode("utf-8"))
    rows: list[dict[str, object]] = []
    cursor = 0
    active_elapsed = float(initial_active_seconds)
    first_qualified: float | None = None
    if checkpoint is not None and resume and checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        state_digest = state.pop("state_sha256", None)
        expected_digest = _sha256(json.dumps(
            state, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8"))
        if state_digest != expected_digest:
            raise ValueError("Checkpoint integrity hash does not match its contents")
        if state.get("signature_sha256") != signature:
            raise ValueError("Checkpoint does not match condition, candidates, or task target")
        rows = list(state["strict_rows"])
        cursor = int(state["next_candidate_index"])
        active_elapsed = float(state["active_seconds"]) + float(initial_active_seconds)
        first_qualified = state.get("first_qualified_active_seconds")
        if (strict_budget < len(rows) or cursor != len(rows)
                or cursor > min(strict_budget, len(candidates))):
            raise ValueError("Checkpoint cursor and strict rows disagree")
        if any(row.get("topology_id") != ids[index] or row.get("strictly_verified") is not True
               for index, row in enumerate(rows)):
            raise ValueError("Checkpoint strict rows do not match the bound candidate sequence")

    call_started = perf_counter()
    qualified = sum(bool(row["task_qualified"]) for row in rows)
    local_deadline = float(wall_clock_budget_seconds)
    stop_reason = "candidate_batch_exhausted"
    while cursor < len(candidates):
        local_elapsed = perf_counter() - call_started
        if active_elapsed + local_elapsed >= local_deadline:
            stop_reason = "wall_clock_budget_reached_between_strict_calls"
            break
        if len(rows) >= strict_budget:
            stop_reason = "strict_evaluation_budget_reached"
            break
        if qualified >= target_k:
            stop_reason = "target_k_reached"
            break
        row = _strict_row(condition, candidates[cursor], profile)
        rows.append(row)
        cursor += 1
        if bool(row["task_qualified"]):
            qualified += 1
            if first_qualified is None:
                first_qualified = active_elapsed + (perf_counter() - call_started)
        current_elapsed = active_elapsed + (perf_counter() - call_started)
        if checkpoint is not None:
            _atomic_json(checkpoint, {
                "schema": "budgeted-strict-library-checkpoint-1.0.0",
                "signature_sha256": signature,
                "condition": condition.to_payload(),
                "task_profile": profile.to_payload(),
                "candidate_ids": ids,
                "target_k": target_k,
                "strict_budget": strict_budget,
                "wall_clock_budget_seconds": float(wall_clock_budget_seconds),
                "next_candidate_index": cursor,
                "active_seconds": current_elapsed,
                "first_qualified_active_seconds": first_qualified,
                "strict_rows": rows,
            })
    active_elapsed += perf_counter() - call_started
    qualified = sum(bool(row["task_qualified"]) for row in rows)
    if qualified >= target_k:
        status = "target_k_reached"
    elif len(rows) >= strict_budget:
        status = "strict_evaluation_budget_reached"
    elif stop_reason == "wall_clock_budget_reached_between_strict_calls":
        status = stop_reason
    else:
        status = "candidate_batch_exhausted"
    if checkpoint is not None:
        _atomic_json(checkpoint, {
            "schema": "budgeted-strict-library-checkpoint-1.0.0",
            "signature_sha256": signature, "condition": condition.to_payload(),
            "task_profile": profile.to_payload(), "candidate_ids": ids,
            "target_k": target_k, "strict_budget": strict_budget,
            "wall_clock_budget_seconds": float(wall_clock_budget_seconds),
            "next_candidate_index": cursor, "active_seconds": active_elapsed,
            "first_qualified_active_seconds": first_qualified, "strict_rows": rows,
        })
    return BudgetedLibraryResult(
        status=status, target_k=target_k, qualified_count=qualified,
        strict_evaluations=len(rows), unique_candidate_count=len(candidates),
        first_qualified_active_seconds=first_qualified, active_seconds=active_elapsed,
        strict_rows=tuple(rows), checkpoint_path=str(checkpoint) if checkpoint else None,
    )


def generate_and_evaluate_library(
    condition: GenerationCondition,
    profile: TaskProfile,
    *,
    route: Literal["component_assembly", "four_block_assembly", "mixed_pair_assembly", "mixed_block_assembly", "diverse_mixed_assembly", "adaptive_certified_assembly", "simple_balanced_cycle", "root_broadcast_random", "legal_random", "existing_task_route", "hybrid_portfolio"],
    candidate_budget: int,
    target_k: int,
    strict_budget: int,
    wall_clock_budget_seconds: float,
    seed: int,
    components: Sequence[object] = (),
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
) -> EndToEndLibraryResult:
    """Generate a target-free pool, then apply one common end-to-end budget.

    The wall-clock limit includes candidate generation and strict evaluation.
    It is soft during one in-flight strict call. Candidate pools are generated
    deterministically from condition, route, and seed; checkpoint identity
    verifies that exact sequence before continuing.
    """
    if type(candidate_budget) is not int or not 1 <= candidate_budget <= 256:
        raise ValueError("candidate_budget must be an integer in [1, 256]")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if route not in {"component_assembly", "four_block_assembly", "mixed_pair_assembly", "mixed_block_assembly", "diverse_mixed_assembly", "adaptive_certified_assembly", "simple_balanced_cycle", "root_broadcast_random", "legal_random", "existing_task_route", "hybrid_portfolio"}:
        raise ValueError("Unsupported generation route")
    generation_started = perf_counter()
    if route in {"mixed_pair_assembly", "mixed_block_assembly", "diverse_mixed_assembly", "adaptive_certified_assembly"}:
        from ooda_topology.cross_scale.four_role_block import FourRoleBlock
        from ooda_topology.cross_scale.mixed_role_blocks import (
            assemble_four_plus_small,
            assemble_mixed_blocks,
        )
        from ooda_topology.cross_scale.role_component_bank import RoleComponent

        four = [item for item in components if isinstance(item, FourRoleBlock)]
        small = [item for item in components if isinstance(item, RoleComponent)]
        if len(four) + len(small) != len(components):
            raise ValueError("Mixed routes require verified FourRoleBlock/RoleComponent objects")
        if route == "mixed_pair_assembly":
            batch = assemble_four_plus_small(condition, four, small,
                                             count=candidate_budget, seed=seed,
                                             task_profile=profile)
            attempted = batch.examined_pairs
        elif route == "mixed_block_assembly":
            batch = assemble_mixed_blocks(condition, four, small,
                                          count=candidate_budget, seed=seed,
                                          task_profile=profile)
            attempted = batch.visited_search_nodes
        elif route == "diverse_mixed_assembly":
            from ooda_topology.cross_scale.diverse_mixed_portfolio import build_diverse_mixed_portfolio

            batch = build_diverse_mixed_portfolio(
                condition, profile, four, small, count=candidate_budget, seed=seed,
            )
            attempted = batch.examined_search_nodes
        else:
            from ooda_topology.cross_scale.adaptive_certified_portfolio import build_adaptive_certified_portfolio

            batch = build_adaptive_certified_portfolio(
                condition, profile, four, small, count=candidate_budget,
                target_k=target_k, seed=seed,
            )
            attempted = batch.attempted_proposals
        candidates = batch.candidates
    elif route == "four_block_assembly":
        from ooda_topology.cross_scale.four_role_block import assemble_one_four_block

        batch = assemble_one_four_block(condition, components, count=candidate_budget,
                                        seed=seed, task_profile=profile)
        candidates = batch.candidates
        attempted = batch.compatible_block_count
    elif route == "hybrid_portfolio":
        from ooda_topology.cross_scale.hybrid_portfolio import build_hybrid_portfolio

        batch = build_hybrid_portfolio(condition, profile, components,
                                       count=candidate_budget, seed=seed)
        candidates = batch.candidates
        attempted = batch.attempted_proposals
    elif route == "component_assembly":
        from ooda_topology.cross_scale.role_component_bank import assemble_role_components

        batch = assemble_role_components(condition, components, count=candidate_budget,
                                         seed=seed, task_profile=profile,
                                         composition_limit=max(2048, candidate_budget))
        candidates = batch.candidates
        attempted = batch.explored_compositions
    elif route == "simple_balanced_cycle":
        from ooda_topology.cross_scale.simple_constructive import build_simple_pool

        batch = build_simple_pool(condition, method="balanced_cycle_first",
                                  count=candidate_budget, seed=seed)
        candidates = batch.candidates
        attempted = batch.attempted_proposals or len(candidates)
    elif route == "root_broadcast_random":
        from ooda_topology.cross_scale.root_broadcast_random import build_root_broadcast_random_pool

        batch = build_root_broadcast_random_pool(condition, count=candidate_budget, seed=seed)
        candidates = batch.candidates
        attempted = batch.attempted_proposals
    elif route == "legal_random":
        from ooda_topology.cross_scale.baselines import generate_candidate_batch

        batch = generate_candidate_batch(condition, route="legal_random",
                                         count=candidate_budget, seed=seed)
        candidates = batch.candidates
        attempted = batch.attempted_count
    else:
        from ooda_topology.cross_scale.task_redundancy import build_task_pool

        batch = build_task_pool(condition, task_profile=profile, count=candidate_budget,
                                seed=seed, protected_prefix=1)
        candidates = batch.candidates
        attempted = batch.attempted_proposals
    generation_seconds = perf_counter() - generation_started
    evaluation = run_strict_library(
        condition, candidates, profile, target_k=target_k,
        strict_budget=strict_budget,
        wall_clock_budget_seconds=wall_clock_budget_seconds,
        checkpoint_path=checkpoint_path, resume=resume,
        initial_active_seconds=generation_seconds,
    )
    return EndToEndLibraryResult(
        route=route, generation_seconds=generation_seconds,
        generation_attempted_count=attempted, candidate_count=len(candidates),
        total_active_seconds=evaluation.active_seconds, evaluation=evaluation,
    )


__all__ = ["BudgetedLibraryResult", "EndToEndLibraryResult", "run_strict_library",
           "generate_and_evaluate_library"]
