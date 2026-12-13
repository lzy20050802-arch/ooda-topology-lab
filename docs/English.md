# Historical research snapshot

[New release and benchmarks](../README.en.md)

[Quick start](../README.md) · [Model and proof](Model.md) · [Data provenance](../data/provenance.json)

How many task-qualified directed graphs can a search method return under fixed role counts, edge count and strict evaluation budget? The project combines graph enumeration, worst-case consensus dynamics, multi-objective selection and fault recovery. The roles are Observe, Orient, Decide and Act. The root must reach every follower.

Use Python 3.13 in a virtual environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python lab.py route --nodes 10 --edges 15
python lab.py generate --roles 2 2 2 2 --edges 10
python lab.py query7 --edges 6
python repair.py root
python verify.py
python -m pytest -q
```

Open Explorer.html locally to inspect all 36 paired runs. The adaptive router filled all requested slots in 36/36 runs, compared with 24/36 for the simple cycle baseline. The six conditions were known, with six new seeds per condition. All gains over the simple baseline came from two 10-node conditions. At 21 nodes and 50 edges, the router spent time on unsuccessful assembly before falling back to simple construction.

The scores describe single-edge reachability retention, worst-case settling time and integrated squared tracking error under unit weights. They do not establish radio reliability, flight time or battery use. The eight-node front is limited to 2,100 frozen candidates. The snapshot supports example generation and independent checks of archived comparisons. It excludes the full historical training and simulation environment.
