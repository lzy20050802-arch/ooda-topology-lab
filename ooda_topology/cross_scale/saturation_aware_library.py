"""End-to-end orchestration for a certified simple route with safe fallback."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from ooda_topology.cross_scale.baselines import GeneratedStructure
from ooda_topology.cross_scale.budgeted_library import (
    BudgetedLibraryResult,
    run_strict_library,
)
from ooda_topology.cross_scale.protocol import GenerationCondition, TaskProfile
from ooda_topology.cross_scale.saturation_aware_dispatch import (
    RootStarSaturationCertificate,
    select_saturated_fast_path,
)
from ooda_topology.cross_scale.simple_constructive import build_simple_pool


@dataclass(frozen=True, slots=True)
class SaturationAwareLibraryRun:
    """One route decision plus strictly evaluated library output."""

    route: str
    candidates: tuple[GeneratedStructure, ...]
    certificates: tuple[RootStarSaturationCertificate, ...]
    evaluation: BudgetedLibraryResult
    simple_generation_seconds: float
    advanced_generation_seconds: float
    fallback_reason: str | None


def _checkpoint_variant(path: str | Path | None, label: str) -> str | Path | None:
    if path is None:
        return None
    target = Path(path)
    return target.with_name(f"{target.stem}.{label}{target.suffix}")


def generate_saturation_aware_library(
    condition: GenerationCondition,
    profile: TaskProfile,
    *,
    candidate_budget: int,
    target_k: int,
    strict_budget: int,
    wall_clock_budget_seconds: float,
    seed: int,
    advanced_generator: Callable[[], Sequence[GeneratedStructure]] | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
) -> SaturationAwareLibraryRun:
    """Generate/evaluate a K-library, using a proof fast-path when available.

    The simple pool is always generated first. If K candidates carry exact
    root-star certificates for all objectives and satisfy the task, only those
    candidates are evaluated. Otherwise the advanced generator is attempted.
    If it fails before producing candidates or strict evaluations, the simple
    pool is evaluated as a recovery route. Every emitted topology still passes
    through the common strict-library evaluator.
    """
    if type(target_k) is not int or target_k < 1:
        raise ValueError("target_k must be a positive integer")
    if type(candidate_budget) is not int or candidate_budget < target_k:
        raise ValueError("candidate_budget must be at least target_k")
    if type(strict_budget) is not int or strict_budget < target_k:
        raise ValueError("strict_budget must be at least target_k")
    if not isinstance(profile, TaskProfile):
        raise ValueError("profile must be a TaskProfile")
    started = perf_counter()
    simple_pool = build_simple_pool(
        condition, method="balanced_cycle_first", count=candidate_budget, seed=seed,
    )
    simple_seconds = perf_counter() - started
    decision = select_saturated_fast_path(
        condition, simple_pool.candidates, count=target_k, task_profile=profile,
    )
    if decision.route == "root_star_saturation_fast_path":
        candidates = decision.candidates
        evaluation = run_strict_library(
            condition, candidates, profile, target_k=target_k,
            strict_budget=strict_budget,
            wall_clock_budget_seconds=wall_clock_budget_seconds,
            checkpoint_path=_checkpoint_variant(checkpoint_path, "certified_simple"),
            resume=resume, initial_active_seconds=simple_seconds,
        )
        return SaturationAwareLibraryRun(
            route=decision.route, candidates=candidates,
            certificates=decision.certificates, evaluation=evaluation,
            simple_generation_seconds=simple_seconds, advanced_generation_seconds=0.0,
            fallback_reason=None,
        )

    advanced_started = perf_counter()
    advanced_error: str | None = None
    advanced: tuple[GeneratedStructure, ...] = ()
    if advanced_generator is not None:
        try:
            advanced = tuple(advanced_generator())
        except Exception as exc:  # preserve a generated simple recovery route
            advanced_error = f"{type(exc).__name__}: {exc}"
    advanced_seconds = perf_counter() - advanced_started
    if advanced:
        advanced_result = run_strict_library(
            condition, advanced, profile, target_k=target_k,
            strict_budget=strict_budget,
            wall_clock_budget_seconds=wall_clock_budget_seconds,
            checkpoint_path=_checkpoint_variant(checkpoint_path, "advanced"),
            resume=resume,
            initial_active_seconds=simple_seconds + advanced_seconds,
        )
        if (advanced_result.strict_evaluations > 0
                or advanced_result.status == "target_k_reached"):
            return SaturationAwareLibraryRun(
                route="advanced_fallback", candidates=advanced, certificates=(),
                evaluation=advanced_result, simple_generation_seconds=simple_seconds,
                advanced_generation_seconds=advanced_seconds,
                fallback_reason=decision.fallback_reason,
            )
    if simple_pool.candidates:
        rescue = tuple(simple_pool.candidates)
        rescue_result = run_strict_library(
            condition, rescue, profile, target_k=target_k,
            strict_budget=strict_budget,
            wall_clock_budget_seconds=wall_clock_budget_seconds,
            checkpoint_path=_checkpoint_variant(checkpoint_path, "simple_rescue"),
            resume=resume, initial_active_seconds=simple_seconds + advanced_seconds,
        )
        reason = advanced_error or decision.fallback_reason
        return SaturationAwareLibraryRun(
            route="simple_rescue_after_advanced_failure", candidates=rescue,
            certificates=(), evaluation=rescue_result,
            simple_generation_seconds=simple_seconds,
            advanced_generation_seconds=advanced_seconds,
            fallback_reason=reason,
        )
    return SaturationAwareLibraryRun(
        route="no_candidate_route", candidates=(), certificates=(),
        evaluation=run_strict_library(
            condition, (), profile, target_k=target_k, strict_budget=strict_budget,
            wall_clock_budget_seconds=wall_clock_budget_seconds,
            checkpoint_path=_checkpoint_variant(checkpoint_path, "empty"),
            resume=resume, initial_active_seconds=simple_seconds + advanced_seconds,
        ),
        simple_generation_seconds=simple_seconds,
        advanced_generation_seconds=advanced_seconds,
        fallback_reason=advanced_error or decision.fallback_reason,
    )


__all__ = ["SaturationAwareLibraryRun", "generate_saturation_aware_library"]
