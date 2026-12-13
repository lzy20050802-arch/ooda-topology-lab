"""Build a portable, no-CDN workbench from the checked benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "studio"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot():
    base = ROOT / "benchmarks"
    from topolab.families import family_key
    from topolab.capacity import factor

    gen = read(base / "generation.json")
    rows = [r for r in gen["runs"] if r["method"] == "indexed"]
    families = read(base / "families.json")["runs"]
    if [(r["m"], r["seed"]) for r in rows] != [(r["m"], r["seed"]) for r in families]:
        raise ValueError("Paired run order changed")
    for batch in rows:
        for row in batch["rows"]:
            row["family_id"] = family_key(batch["roles"], row["edges"])
    cases = [
        r for r in read(base / "recovery.json")["runs"] if r["method"] == "cut_repair"
    ]
    cases.extend(read(HERE / "extra_cases.json"))
    sweep = [
        [
            r["roles"],
            r["m"],
            r["task"],
            r["without_sinks"]["qualified"],
            r["qualified"],
            r["status"],
        ]
        for r in read(base / "sweep.json")["runs"]
    ]
    study = read(base / "hardening.json")
    hardening = {
        r["scenario_id"]: dict(r, curve=study["curves"][r["scenario_id"]])
        for r in study["runs"]
        if r["method"] == "exchange" and r["scenario_id"].startswith("S88")
    }
    return dict(
        hardening=hardening,
        generation=rows,
        families=families,
        factors=[factor(i) for i in range(6)],
        recovery=cases,
        summary=read(base / "summary.json"),
        sweep=sweep,
        seeds=gen["plan"]["seeds"],
        tasks=read(ROOT / "data" / "tasks.json"),
    )


def render():
    payload = json.dumps(
        snapshot(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    js = "\n".join(
        (HERE / name).read_text(encoding="utf-8")
        for name in (
            "graph.js",
            "views.js",
            "results.js",
            "repair.js",
            "budget.js",
            "capacity.js",
            "app.js",
        )
    )
    css = (HERE / "style.css").read_text(encoding="utf-8")
    return (
        (HERE / "template.html")
        .read_text(encoding="utf-8")
        .replace("/* CSS_BUNDLE */", css)
        .replace("DATA_BUNDLE", payload)
        .replace("/* JS_BUNDLE */", js)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-cases", action="store_true")
    if parser.parse_args().refresh_cases:
        from topolab.api import dispatch

        cases = [
            dispatch(
                "recover", dict(scenario=read(ROOT / "examples" / (name + ".json")))
            )
            for name in ("nested", "extinction")
        ]
        (HERE / "extra_cases.json").write_text(
            json.dumps(cases, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    (ROOT / "Workbench.html").write_text(render(), encoding="utf-8", newline="\n")
