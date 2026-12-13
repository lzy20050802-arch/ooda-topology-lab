"""Four reproducible, synthetic fault cases under fixed roles."""

import argparse
import json
from ooda_topology.core import OODAConfiguration
from ooda_topology.reconfiguration.protocol import FaultScenario
from ooda_topology.reconfiguration.step88_simple_repair import (
    build_transparent_repair_pool,
    evaluate_repair_certified,
)


def repair(case, method="simple_star_repair"):
    config = OODAConfiguration(3, 2, 2, 1 if case == "extinction" else 2)
    original = tuple(("OBS1", x) for x in config.canonical_nodes if x != "OBS1")
    failed = {
        "edge": dict(failed_edges=(("OBS1", "ACT1"),)),
        "root": dict(failed_nodes=("OBS1",)),
        "follower": dict(failed_nodes=("ACT1",)),
        "extinction": dict(failed_nodes=("ACT1",)),
    }[case]
    scenario = FaultScenario("example_" + case, config, original, **failed)
    result = dict(
        case=case,
        method=method,
        status=scenario.status.value,
        **failed,
        surviving_edges=scenario.working_edges,
        rows=[],
    )
    if not scenario.is_reconfiguration_feasible:
        return result
    for item in build_transparent_repair_pool(
        scenario, method=method, seed=2, candidate_cap=4
    ):
        value, backend = evaluate_repair_certified(item)
        old, new = set(scenario.working_edges), set(item.reconstructed_edges)
        result["rows"].append(
            dict(
                root=item.root_node,
                add=sorted(new - old),
                remove=sorted(old - new),
                cost=item.reconstruction_cost,
                R1=value.retention,
                T=value.settling_time,
                J=value.energy,
                backend=backend,
            )
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=["root", "edge", "follower", "extinction"])
    cli.add_argument(
        "--method",
        choices=["simple_star_repair", "degree_first_repair"],
        default="simple_star_repair",
    )
    a = cli.parse_args()
    print(json.dumps(repair(a.case, a.method), indent=2, allow_nan=False))
