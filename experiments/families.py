"""Generate one strictly evaluated representative per structural family."""

from __future__ import annotations

import argparse
from pathlib import Path

from topolab.families import families
from .shared import BASE, PLAN, environment, source_hashes, write


def compute():
    plan = PLAN["generation"]
    runs = []
    for c in plan["conditions"]:
        for m in c["edges"]:
            for seed in plan["seeds"]:
                result = families(
                    c["roles"], m, target=c["target"], seed=seed, task=plan["task"]
                )
                rows = result.pop("strict_rows")
                runs.append(dict(result, rows=rows, m=m, method="families"))
    return dict(
        runs=runs,
        plan=plan,
        environment=environment(),
        sources=source_hashes(
            [
                "topolab/families.py",
                "experiments/families.py",
                "topolab/balanced.py",
                "topolab/common.py",
                "topolab/generation.py",
                "data/tasks.json",
                "ooda_topology/**/*.py",
            ]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "outputs" / "bench")
    folder = parser.parse_args().out
    sample = compute()
    write(folder / "families.json", sample)
    print("Family batches:", len(sample["runs"]))
