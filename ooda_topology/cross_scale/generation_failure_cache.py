"""Process-local cache for narrowly defined deterministic generator timeouts.

The cache never persists across runs. A timeout is reusable only when the
caller supplies a complete execution fingerprint and the prior attempt
produced no candidates under the recognized wall-clock timeout status.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class GenerationFailureKey:
    node_count: int
    ooda_configuration: tuple[int, int, int, int]
    edge_budget: int
    source_id: str
    generator_fingerprint: str
    component_fingerprint: str
    candidate_budget: int
    composition_limit: int
    timeout_milliseconds: int
    task_profile_fingerprint: str
    model_fingerprint: str
    environment_fingerprint: str
    seed_invariant_before_ranking: bool = True

    def __post_init__(self) -> None:
        if self.node_count < 2 or len(self.ooda_configuration) != 4:
            raise ValueError("Invalid generation condition in failure-cache key")
        if sum(self.ooda_configuration) != self.node_count:
            raise ValueError("OODA configuration does not sum to node_count")
        if self.edge_budget < self.node_count - 1:
            raise ValueError("Edge budget cannot support a rooted topology")
        if not self.source_id or not self.generator_fingerprint:
            raise ValueError("Generation source and fingerprint are required")
        if not self.seed_invariant_before_ranking:
            raise ValueError("This cache only supports pre-ranking seed-invariant failures")
        for value in (
            self.component_fingerprint,
            self.task_profile_fingerprint,
            self.model_fingerprint,
            self.environment_fingerprint,
        ):
            if not value:
                raise ValueError("All data, task, model, and environment fingerprints are required")
        if min(self.candidate_budget, self.composition_limit, self.timeout_milliseconds) <= 0:
            raise ValueError("Generation budgets must be positive")

    @property
    def digest(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CachedTimeout:
    key_sha256: str
    original_status: str
    original_elapsed_seconds: float
    original_candidate_count: int


class GenerationFailureCache:
    """In-memory exact-key cache; only empty deterministic timeouts are stored."""

    ELIGIBLE_STATUS = "generation_wall_clock_budget_reached"

    def __init__(self) -> None:
        self._entries: dict[str, CachedTimeout] = {}
        self.lookups = 0
        self.hits = 0
        self.rejected_records = 0

    def lookup(self, key: GenerationFailureKey) -> CachedTimeout | None:
        self.lookups += 1
        value = self._entries.get(key.digest)
        if value is not None:
            self.hits += 1
        return value

    def record_timeout(
        self,
        key: GenerationFailureKey,
        *,
        candidates: Sequence[Any],
        status: str,
        elapsed_seconds: float,
    ) -> bool:
        if status != self.ELIGIBLE_STATUS or candidates or elapsed_seconds <= 0:
            self.rejected_records += 1
            return False
        self._entries[key.digest] = CachedTimeout(
            key_sha256=key.digest,
            original_status=status,
            original_elapsed_seconds=float(elapsed_seconds),
            original_candidate_count=0,
        )
        return True

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._entries),
            "lookups": self.lookups,
            "hits": self.hits,
            "rejected_records": self.rejected_records,
        }
