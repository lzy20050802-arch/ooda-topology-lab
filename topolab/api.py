"""Small JSON interface shared by the CLI and the optional localhost workbench."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from .common import case_from_dict, check_int


def _fields(obj, required=(), optional=()):
    if (
        not isinstance(obj, dict)
        or not set(required) <= set(obj)
        or set(obj) - set(required) - set(optional)
    ):
        raise ValueError(
            f"Expected {', '.join(required)}, optional {', '.join(optional)}"
        )


def graph_input(value, index=0):
    """Accept a raw graph or a strict generation output with a selected zero-based row."""
    if not isinstance(value, dict):
        raise ValueError("Expected a graph object")
    if "strict_rows" in value and "roles" in value:
        rows = value["strict_rows"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("Generation returned no graphs")
        check_int(index, 0, len(rows) - 1, "index")
        if not isinstance(rows[index], dict) or "edges" not in rows[index]:
            raise ValueError("Missing edge list")
        return value["roles"], rows[index]["edges"]
    _fields(value, ("roles", "edges"))
    if index != 0:
        raise ValueError("Only generated sets accept a nonzero index")
    return value["roles"], value["edges"]


@lru_cache(maxsize=1)
def known_cases():
    from .recovery import scenarios

    return scenarios()


def dispatch(operation: str, payload: dict):
    if operation == "capacity":
        from .capacity import capacity

        _fields(payload, ("roles",), ("target", "task"))
        return capacity(**payload)
    if operation == "families":
        from .families import families

        _fields(payload, ("roles", "edges"), ("target", "task", "seed"))
        return families(**payload)
    if operation == "generate":
        from .generation import generate

        _fields(
            payload, ("roles", "edges"), ("target", "cap", "strict", "task", "seed")
        )
        return generate(**payload)
    if operation == "analyze":
        from .outages import analyze

        _fields(payload, ("graph",), ("index", "examples"))
        roles, edges = graph_input(payload["graph"], payload.get("index", 0))
        if not isinstance(edges, list):
            raise ValueError("Expected an edge array")
        return analyze(roles, edges, examples=payload.get("examples", 4))
    if operation in ("recover", "tradeoff", "harden"):
        from .recovery import recover
        from .retention import tradeoff
        from .hardening import harden

        handler, params = {
            "recover": (recover, ("budget", "method", "seed")),
            "tradeoff": (tradeoff, ("max_cost",)),
            "harden": (harden, ("budget", "method", "max_cost")),
        }[operation]
        _fields(payload, ("scenario",), params)
        fields = payload.copy()
        case = fields.pop("scenario")
        if isinstance(case, str):
            if case not in known_cases():
                raise ValueError("Unknown case. Run python -m topolab scenarios")
            scenario = known_cases()[case]
        else:
            scenario = case_from_dict(case)
        return handler(scenario, **fields)
    if operation == "scenarios":
        return [
            dict(
                scenario_id=k,
                roles=list(s.original_configuration.configuration_tuple),
                kind=s.failure_kind.value,
                roots=list(s.viable_root_candidates),
            )
            for k, s in known_cases().items()
        ]
    raise ValueError("Unknown operation")


def read_json(path: Path):
    if str(path) == "-":
        import sys

        return json.load(sys.stdin)
    return json.loads(path.read_text(encoding="utf-8-sig"))
