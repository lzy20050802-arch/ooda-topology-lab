"""Cross-check compressed capacity calculations against the full three-index DP."""

from collections import Counter
from itertools import product

from topolab.capacity import capacity
from topolab.common import TASKS, qualifies
from topolab.families import counts
from math import log


def audit_capacity():
    task_stats = {task: Counter() for task in TASKS}
    expected = {}
    for roles in product(range(1, 7), *[range(1, 6)] * 3):
        sizes = tuple(sorted((roles[0] - 1, *roles[1:])))
        q = sum(sizes)
        for task, stats in task_stats.items():
            key = (sizes, task)
            result = capacity(roles, target=4, task=task)
            if key not in expected:
                # Retain the minimal-pair-cut dimension until after testing each
                # stratum. This is a different convolution from the calculator.
                series = [[0, 0] for _ in range(1 + sum(x * (x - 1) for x in sizes))]
                for (k, c, h), (classes, labels) in counts(sizes).items():
                    if qualifies(k + c, q + k, log(50), 0.5, task):
                        series[k][0] += classes
                        series[k][1] += labels
                expected[key] = series
            actual = [[r["families"], r["labels"]] for r in result["budgets"]]
            if actual != expected[key]:
                raise ValueError(f"Capacity mismatch for {roles}, {task}")
            good = result["feasible"]
            stats.update(
                configurations=1,
                budgets=len(actual),
                feasible_budgets=len(good),
                feasible_configurations=int(bool(good)),
                non_contiguous=int(
                    bool(good) and max(good) - min(good) + 1 > len(good)
                ),
            )
    return dict(
        target=4, by_task={name: dict(values) for name, values in task_stats.items()}
    )
