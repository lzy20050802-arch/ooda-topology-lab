"""Write complete trials atomically. Resume only within the same experiment."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
PLAN = json.loads((BASE / "experiments/plan.json").read_text(encoding="utf-8"))


def digest(x):
    return sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as f:
        json.dump(
            obj,
            f,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        f.write("\n")
    os.replace(f.name, path)


def environment():
    from importlib.metadata import version

    return dict(
        python=sys.version.split()[0],
        system=platform.system(),
        arch=platform.machine(),
        packages={
            k: version(k) for k in ("numpy", "scipy", "pandas", "networkx", "pyarrow")
        },
        threads={
            k: os.environ.get(k)
            for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        },
    )


def trial(directory, label, run, *, fields, sources):
    file = directory / (label + ".json")
    signature = digest([fields, PLAN, sources])
    if file.exists():
        item = json.loads(file.read_text(encoding="utf-8"))
        if (
            item.get("signature") != signature
            or digest(item["payload"]) != item["sha256"]
        ):
            raise ValueError(
                f"Stale or damaged trial in {file}. Use another output directory."
            )
        return item["payload"]
    payload = run()
    write(file, dict(payload=payload, signature=signature, sha256=digest(payload)))
    return payload


def source_hashes(patterns):
    return {
        p.relative_to(BASE).as_posix(): sha256(p.read_bytes()).hexdigest()
        for pattern in patterns
        for p in sorted(BASE.glob(pattern))
        if p.is_file()
    }
