"""Exploratory live strict generation for the acceptance-report visual demo.

This worker never writes to a sealed result directory. Its results are not part
of a preregistered method comparison.
"""

from __future__ import annotations

import json
from time import perf_counter

from ooda_topology.core import OODAConfiguration
from ooda_topology.cross_scale.capability_atlas import task_profile
from ooda_topology.cross_scale.exhaustive_role_component_catalog import (
    build_exhaustive_role_component_catalog,
)
from ooda_topology.cross_scale.protocol import GenerationCondition
from ooda_topology.cross_scale.saturation_aware_library import (
    generate_saturation_aware_library,
)
from multiprocessing import get_context
from pathlib import Path
from ooda_topology.cross_scale.role_component_bank import (
    assemble_role_components,
    component_from_payload,
)
from ooda_topology.cross_scale.adaptive_component_mix import (
    adaptive_archive_fraction,
    mix_component_candidates,
)

DATA = Path(__file__).resolve().parent / "data"
ARCHIVE_TIMEOUT = 15.0


def _assemble_worker(
    configuration: tuple[int, int, int, int],
    edge_budget: int,
    seed: int,
    components: tuple,
    task_payload: dict,
    connection,
) -> None:
    """Build one component pool in an externally time-bounded child process."""
    try:
        condition = GenerationCondition(
            21, OODAConfiguration(*configuration), edge_budget
        )
        profile = task_profile(task_payload)
        result = assemble_role_components(
            condition,
            components,
            count=24,
            seed=seed,
            task_profile=profile,
            composition_limit=10000,
        )
        connection.send(("ok", result.candidates, result.status))
    except BaseException as exc:  # communicate worker faults to the parent
        connection.send(("error", type(exc).__name__, str(exc)))
    finally:
        connection.close()


def _bounded_assemble(
    condition,
    seed: int,
    components: tuple,
    task_payload: dict,
    timeout_seconds: float,
    *,
    prior_deterministic_timeout: bool = False,
):
    if timeout_seconds <= 0:
        return (), "generation_budget_exhausted_before_start", 0.0
    if prior_deterministic_timeout:
        # Seed affects only the final tie-break after composition enumeration;
        # a timeout before ranking is therefore reproducible for this condition/source.
        return (), "cached_deterministic_generation_timeout", timeout_seconds
    context = get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_assemble_worker,
        args=(
            condition.configuration.configuration_tuple,
            condition.edge_budget,
            seed,
            components,
            task_payload,
            child,
        ),
    )
    started = perf_counter()
    process.start()
    child.close()
    # Drain the pipe before join: a large batch can fill the OS pipe.
    try:
        if not parent.poll(timeout_seconds):
            return (), "generation_wall_clock_budget_reached", perf_counter() - started
        message = parent.recv()
        elapsed = perf_counter() - started
    except EOFError as exc:
        raise RuntimeError("Component worker exited without a result") from exc
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
        process.join(10)
    if message[0] == "error":
        raise RuntimeError(f"Component worker failed: {message[1]}: {message[2]}")
    return tuple(message[1]), str(message[2]), elapsed


def _advanced_pool(condition, item, seed, profile, archive_bank, data_free_bank):
    budget = item["candidate_budget"]
    if condition.node_count == 10:
        started = perf_counter()
        batch = assemble_role_components(
            condition,
            data_free_bank,
            count=budget,
            seed=seed,
            task_profile=profile,
            composition_limit=max(2048, budget),
        )
        elapsed = perf_counter() - started
        return tuple(batch.candidates), {
            "route": "exhaustive_data_free_components",
            "status": batch.status,
            "candidate_count": len(batch.candidates),
            "generation_seconds": elapsed,
        }

    task_payload = {
        "task": "fast_low_error",
        "thresholds": json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))[
            "fast_low_error"
        ],
    }
    archive, archive_status, archive_seconds = _bounded_assemble(
        condition,
        seed,
        tuple(archive_bank),
        task_payload,
        ARCHIVE_TIMEOUT,
    )
    data_free, data_free_status, data_free_seconds = _bounded_assemble(
        condition,
        seed,
        tuple(data_free_bank),
        task_payload,
        ARCHIVE_TIMEOUT,
    )
    fraction = adaptive_archive_fraction(condition.node_count, condition.edge_budget)
    mixed = mix_component_candidates(
        archive,
        data_free,
        count=budget,
        archive_fraction=fraction,
    )
    metadata = {
        "route": "adaptive_archive_data_free_mix",
        "archive_status": archive_status,
        "data_free_status": data_free_status,
        "archive_candidate_count": len(archive),
        "data_free_candidate_count": len(data_free),
        "adaptive_archive_fraction": fraction,
        "archive_generation_seconds": archive_seconds,
        "data_free_generation_seconds": data_free_seconds,
        "generation_seconds": archive_seconds + data_free_seconds,
    }
    return tuple(mixed.candidates), metadata


SUPPORTED = {
    10: {
        "configuration": (3, 3, 2, 2),
        "edge_budgets": (13, 15, 17),
        "tasks": ("fast_low_error", "balanced", "robust"),
        "candidate_budget": 8,
        "target_k": 4,
        "strict_budget": 4,
    },
    21: {
        "configuration": (6, 5, 5, 5),
        "edge_budgets": (25, 35, 50),
        "tasks": ("fast_low_error",),
        "candidate_budget": 24,
        "target_k": 6,
        "strict_budget": 6,
    },
}


def validate_request(request: object) -> tuple[dict, dict]:
    if not isinstance(request, dict) or set(request) != {
        "node_count",
        "edge_budget",
        "task",
        "seed",
    }:
        raise ValueError("请求必须且只能包含节点数、边预算、任务和种子")
    n = request["node_count"]
    if type(n) is not int or n not in SUPPORTED:
        raise ValueError("当前路由现场展示仅支持10或21节点")
    contract = SUPPORTED[n]
    if (
        type(request["edge_budget"]) is not int
        or request["edge_budget"] not in contract["edge_budgets"]
    ):
        raise ValueError("该规模的边预算不在演示范围")
    if request["task"] not in contract["tasks"]:
        raise ValueError("21节点仅支持已有快协调任务；10节点支持三类任务的探索性运行")
    if type(request["seed"]) is not int or not 0 <= request["seed"] <= 2**31 - 1:
        raise ValueError("种子必须是0至2147483647的整数")
    return request, contract


def generate(request: dict) -> dict:
    request, contract = validate_request(request)
    condition = GenerationCondition(
        request["node_count"],
        OODAConfiguration(*contract["configuration"]),
        request["edge_budget"],
    )
    tasks = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
    profile = task_profile(
        {"task": request["task"], "thresholds": tasks[request["task"]]}
    )
    data_free_bank = build_exhaustive_role_component_catalog()
    archive_bank = ()
    if request["node_count"] == 21:
        archive_bank = [
            component_from_payload(row)
            for row in json.loads((DATA / "components.json").read_text(encoding="utf8"))
        ]
    item = {"candidate_budget": contract["candidate_budget"]}

    def advanced():
        candidates, _metadata = _advanced_pool(
            condition,
            item,
            request["seed"],
            profile,
            archive_bank,
            data_free_bank,
        )
        return candidates

    started = perf_counter()
    result = generate_saturation_aware_library(
        condition,
        profile,
        candidate_budget=contract["candidate_budget"],
        target_k=contract["target_k"],
        strict_budget=contract["strict_budget"],
        wall_clock_budget_seconds=120.0,
        seed=request["seed"],
        advanced_generator=advanced,
        checkpoint_path=None,
        resume=False,
    )
    elapsed = perf_counter() - started
    rows = list(result.evaluation.strict_rows)
    if any(row.get("strictly_verified") is not True for row in rows):
        raise RuntimeError("现场输出包含未严格评价拓扑")
    return {
        "mode": "live_exploratory_not_formal_replication",
        "request": request,
        "configuration": list(contract["configuration"]),
        "candidate_budget": contract["candidate_budget"],
        "target_k": contract["target_k"],
        "strict_budget": contract["strict_budget"],
        "route": result.route,
        "status": result.evaluation.status,
        "candidate_count": len(result.candidates),
        "strict_evaluations": result.evaluation.strict_evaluations,
        "qualified_count": result.evaluation.qualified_count,
        "active_seconds": result.evaluation.active_seconds,
        "worker_wall_seconds": elapsed,
        "strict_rows": rows,
        "scope": "新输入的现场探索性严格评价；未预注册，不能加入M109.5g正式比较或推断总体成功率",
    }
