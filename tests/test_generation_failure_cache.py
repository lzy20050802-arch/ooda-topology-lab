from __future__ import annotations

import pytest

from ooda_topology.cross_scale.generation_failure_cache import (
    GenerationFailureCache,
    GenerationFailureKey,
)


def _key(**changes: object) -> GenerationFailureKey:
    values: dict[str, object] = {
        "node_count": 21,
        "ooda_configuration": (6, 5, 5, 5),
        "edge_budget": 50,
        "source_id": "archive",
        "generator_fingerprint": "generator-sha",
        "component_fingerprint": "components-sha",
        "candidate_budget": 24,
        "composition_limit": 10000,
        "timeout_milliseconds": 15000,
        "task_profile_fingerprint": "task-sha",
        "model_fingerprint": "model-sha",
        "environment_fingerprint": "environment-sha",
    }
    values.update(changes)
    return GenerationFailureKey(**values)  # type: ignore[arg-type]


def test_only_empty_recognized_timeout_is_cached() -> None:
    cache = GenerationFailureCache()
    key = _key()
    assert cache.lookup(key) is None
    assert cache.record_timeout(
        key, candidates=(), status="generation_wall_clock_budget_reached", elapsed_seconds=15.0,
    )
    result = cache.lookup(key)
    assert result is not None
    assert result.original_elapsed_seconds == 15.0
    assert result.original_candidate_count == 0
    assert cache.stats() == {"entries": 1, "lookups": 2, "hits": 1, "rejected_records": 0}


@pytest.mark.parametrize(
    ("candidates", "status", "elapsed"),
    [
        (("partial",), "generation_wall_clock_budget_reached", 15.0),
        ((), "complete", 1.0),
        ((), "worker_exception", 15.0),
        ((), "generation_wall_clock_budget_reached", 0.0),
    ],
)
def test_partial_success_unknown_status_and_zero_time_are_not_cached(
    candidates: tuple[str, ...], status: str, elapsed: float,
) -> None:
    cache = GenerationFailureCache()
    key = _key()
    assert not cache.record_timeout(
        key, candidates=candidates, status=status, elapsed_seconds=elapsed,
    )
    assert cache.lookup(key) is None
    assert cache.stats()["entries"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"edge_budget": 49},
        {"source_id": "data_free"},
        {"generator_fingerprint": "other-generator"},
        {"component_fingerprint": "other-components"},
        {"candidate_budget": 23},
        {"composition_limit": 9999},
        {"timeout_milliseconds": 14999},
        {"task_profile_fingerprint": "other-task"},
        {"model_fingerprint": "other-model"},
        {"environment_fingerprint": "other-environment"},
    ],
)
def test_each_frozen_dependency_is_part_of_exact_cache_key(change: dict[str, object]) -> None:
    cache = GenerationFailureCache()
    original = _key()
    assert cache.record_timeout(
        original, candidates=(), status="generation_wall_clock_budget_reached", elapsed_seconds=15.0,
    )
    assert cache.lookup(_key(**change)) is None


def test_cache_rejects_seed_sensitive_keys() -> None:
    with pytest.raises(ValueError, match="seed-invariant"):
        _key(seed_invariant_before_ranking=False)


def test_cache_is_in_memory_and_new_instance_starts_empty() -> None:
    first = GenerationFailureCache()
    key = _key()
    assert first.record_timeout(
        key, candidates=(), status="generation_wall_clock_budget_reached", elapsed_seconds=15.0,
    )
    assert GenerationFailureCache().lookup(key) is None
