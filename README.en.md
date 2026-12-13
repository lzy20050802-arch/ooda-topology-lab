# Topology Lab

**Generate a set of directed graphs under a fixed edge budget, inspect one- and two-edge failures, and certify the minimum edits needed to restore reachability.**

[中文首页](README.md) · [Workbench](Workbench.html) · [Numerical results](benchmarks/summary.json) · [Historical snapshot](ResearchSnapshot.md)

![Interactive directed graph](docs/workbench.png)

After downloading the repository, open **Workbench.html** in a browser. The Chinese interface contains the measured runs and implements interactive edge deletion and structural repair locally. The optional Python service evaluates new inputs.

## Run from the repository root with Python 3.13

```bash
python -m pip install -r requirements.txt
python -m topolab studio --open
```

```bash
python -m topolab generate --roles 3 3 2 2 --edges 17 --target 4 --seed 121300 -o outputs/set.json
python -m topolab analyze outputs/set.json --index 3
python -m topolab capacity --roles 3 3 2 2 --target 8
python -m topolab families --roles 3 3 2 2 --edges 15 --target 8
python -m topolab recover --scenario S88_N14_C185_root
python -m topolab harden --scenario S88_N14_C185_root --max-cost 16 --budget 8
python -m experiments.audit
python -m pytest -q
```

## What the measurements show

| Problem | Method | Result and denominator |
| --- | --- | --- |
| Fixed-budget generation | Count and decode labelled balanced extensions. Break coverage ties by the number of minimal two-edge cuts. | All 36 runs filled their target, with 130 distinct labelled graphs across 180 qualified outputs. The previous router returned 114 distinct graphs. |
| Structural resilience | Propagate independent deletion scenarios in integer bitsets. | Agreed with independent BFS on 196 archived graphs covering 102,605 unordered edge pairs. |
| Recovery | Pack cuts, lift one entering arc per cut, solve a separate task-constrained integer program. | The sum of minimum reachability edits was 12 across 15 scenarios, versus 78 for degree-first. All 26 root-specific optima matched minimum spanning arborescences. |

**Does a relabelled graph count as a new structure?** The optional [role-preserving isomorphism mode](docs/Families.md) treats permutations within a role as equivalent while fixing the root. At the same strict evaluation limit, the previous router supplied K structurally distinct qualified graphs in 16 of 36 batches. The new mode did so in 36 of 36, with 79 distinct structures across batches versus 54. It returned 162 outputs at all three theoretical bounds, compared with 174 in quality-first mode. The exact family index supports at most five followers per role.

**Can fewer edges help?** For roles (3, 3, 2, 2) and the fast task, the balanced broadcast class admits seven different structures with 17 edges and eight with 15. The offline calculator and [capacity command](topolab/capacity.py) list all feasible budgets across 750 supported role configurations.

**How many edits actually suffice?** In one 14-node root-loss case, three edits restore reachability. With a budget of seven edits, the best possible single-deletion retention across all roots is 18/23, below the required 80%. Eight edits yield 20/24, settling time 4.6416 and worst-case energy 0.7828. The witness meets all three thresholds and proves the minimum is eight. The [targeted search](docs/Hardening.md) found qualifying graphs for 15 historical and 30 synthetic cases, closing the optimality gap for six and twelve cases respectively.

For the 21-node, 50-edge case, all three generation methods filled the requested set. The median of six timed calls was 62.62 ms for the new index, 76.26 ms for the cycle baseline and 39.61 s for the previous router, which waited for two expensive fallback branches. The large gap reflects this implementation detail. Experiments use known inputs and single-thread BLAS. The [full tables](docs/Benchmarks.md) include shortfalls.

## Model and guarantees

Edges go from sender to receiver. The root must reach every follower. Four fixed roles permit same-layer and forward edges. New generation and recovery forbid incoming root edges. Outputs are checked with the original unit-weight worst-case dynamics solver. R1 and R2 describe structural reachability after uniform edge deletions. They do not measure wireless delivery.

The exact index is restricted to balanced root-broadcast graphs with at most seven followers per role. A constructive path covers larger layers. The general recovery solver certifies reachability costs and ranks strictly evaluated alternatives. The targeted search additionally certifies task optimality when the witness meets a necessary lower bound. No open-source license is included.

See [generation](topolab/generation.py), [outages](topolab/outages.py), [repair](topolab/cuts.py), [paired experiments](experiments), [stored evidence](benchmarks) and [CLI input examples](examples).
