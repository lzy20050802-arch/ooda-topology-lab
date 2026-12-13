"""Leakage-safe protocol for 4--6 discovery and seven-node holdout evaluation."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Final, Iterable


PROPERTY_DISCOVERY_PROTOCOL_VERSION: Final[str] = "property-discovery-protocol-1.0.0"
DISCOVERY_NODE_COUNTS: Final[tuple[int, ...]] = (4, 5, 6)
HOLDOUT_NODE_COUNTS: Final[tuple[int, ...]] = (7,)

TARGET_AND_LABEL_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "single_edge_survive_count",
        "single_edge_survival_total",
        "single_edge_survival_rate",
        "effective_single_edge_survive_count",
        "effective_single_edge_survival_total",
        "effective_single_edge_survival_rate",
        "settling_time_math_eps_0_01",
        "settling_time_math_eps_0_02",
        "settling_time_math_eps_0_05",
        "settling_time_basis_eps_0_02",
        "worst_case_error_energy",
        "is_config_pareto",
        "is_node_size_global_pareto",
        "is_configuration_fastest",
        "is_node_size_main",
    }
)


class PropertyDiscoveryPhase(str, Enum):
    """Permitted execution phases for cross-scale property discovery."""

    DISCOVERY = "discovery"
    HOLDOUT_EVALUATION = "holdout_evaluation"


@dataclass(frozen=True, slots=True)
class PropertyDiscoveryProtocol:
    """Frozen split and leakage rules for the 4--7-node study."""

    protocol_version: str = PROPERTY_DISCOVERY_PROTOCOL_VERSION
    discovery_node_counts: tuple[int, ...] = DISCOVERY_NODE_COUNTS
    holdout_node_counts: tuple[int, ...] = HOLDOUT_NODE_COUNTS
    holdout_labels_locked_during_discovery: bool = True
    holdout_requires_frozen_rule_manifest: bool = True
    formal_libraries_read_only: bool = True

    def __post_init__(self) -> None:
        discovery = tuple(int(value) for value in self.discovery_node_counts)
        holdout = tuple(int(value) for value in self.holdout_node_counts)

        if not discovery or not holdout:
            raise ValueError("Discovery and holdout node sets must both be non-empty.")
        if set(discovery).intersection(holdout):
            raise ValueError("Discovery and holdout node sets must be disjoint.")
        if discovery != tuple(sorted(set(discovery))):
            raise ValueError("Discovery node counts must be unique and sorted.")
        if holdout != tuple(sorted(set(holdout))):
            raise ValueError("Holdout node counts must be unique and sorted.")

    def assert_access(
        self,
        *,
        node_count: int,
        phase: PropertyDiscoveryPhase | str,
        columns: Iterable[str] = (),
        rules_frozen: bool = False,
    ) -> None:
        """Reject any access pattern that would leak seven-node holdout evidence."""

        resolved_phase = PropertyDiscoveryPhase(phase)
        requested_columns = frozenset(str(column) for column in columns)

        if resolved_phase is PropertyDiscoveryPhase.DISCOVERY:
            if node_count not in self.discovery_node_counts:
                raise PermissionError(
                    "The discovery phase may access only the frozen 4--6-node discovery set."
                )
            return

        if node_count not in self.holdout_node_counts:
            raise PermissionError(
                "The holdout-evaluation phase may access only the frozen holdout node set."
            )
        if self.holdout_requires_frozen_rule_manifest and not rules_frozen:
            raise PermissionError(
                "Seven-node holdout access requires a frozen rule manifest first."
            )
        if requested_columns.intersection(TARGET_AND_LABEL_COLUMNS) and not rules_frozen:
            raise PermissionError("Holdout target labels are locked until rules are frozen.")

    def to_payload(self) -> dict[str, object]:
        """Return a stable JSON-compatible protocol payload."""

        payload = asdict(self)
        payload["discovery_node_counts"] = list(self.discovery_node_counts)
        payload["holdout_node_counts"] = list(self.holdout_node_counts)
        payload["target_and_label_columns"] = sorted(TARGET_AND_LABEL_COLUMNS)
        payload["research_design"] = (
            "Discover and tune properties on nodes 4--6 only; freeze the rule manifest; "
            "then evaluate once against the sealed seven-node global truth."
        )
        return payload


def _atomic_write_text(text: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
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


def write_property_discovery_protocol(
    destination: str | Path,
    protocol: PropertyDiscoveryProtocol | None = None,
) -> Path:
    """Write the frozen discovery/holdout protocol without touching formal libraries."""

    resolved = protocol or PropertyDiscoveryProtocol()
    text = json.dumps(
        resolved.to_payload(),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    return _atomic_write_text(text, Path(destination))


__all__ = [
    "DISCOVERY_NODE_COUNTS",
    "HOLDOUT_NODE_COUNTS",
    "PROPERTY_DISCOVERY_PROTOCOL_VERSION",
    "TARGET_AND_LABEL_COLUMNS",
    "PropertyDiscoveryPhase",
    "PropertyDiscoveryProtocol",
    "write_property_discovery_protocol",
]
