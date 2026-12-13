"""Build a GitHub figure and a self-contained browser for the archived runs."""

import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = root / "data"
methods = ["simple_balanced_cycle", "advanced_fallback", "saturation_aware_router"]
colors = ["#657e9d", "#d18332", "#007e72"]
labels = ["Simple cycle", "Advanced", "Adaptive router"]
records = json.loads((data / "replication.json").read_text())["records"]
with (data / "routes.csv").open(encoding="utf-8-sig") as f:
    rows = {(int(r["condition_index"]), r["method"]): r for r in csv.DictReader(f)}


def figure():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="406" viewBox="0 0 960 406"><rect width="960" height="406" rx="16" fill="#f4f7fa"/><g font-family="Arial,sans-serif" fill="#172b41">'
    ]

    def label(x, y, s, size=15, weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    label(34, 42, "How often did each method fill all K slots?", 26, 700)
    label(
        34,
        70,
        "Six seeds per condition   /   Fast coordination   /   K = 4 at n = 10 and K = 6 at n = 21",
        16,
    )
    label(34, 115, "Nodes · Edges", 15, 700)
    for j, name in enumerate(labels):
        x = 215 + 245 * j
        label(x, 115, name, 17, 700)
        for i in range(6):
            row = rows[i, methods[j]]
            y = 137 + 36 * i
            if j == 0:
                label(
                    34, y + 14, row["node_count"] + "   ·   " + row["edge_budget"], 16
                )
            v = int(row["K_attained_runs"])
            for a in range(6):
                color = colors[j] if a < v else "#dce4ed"
                parts.append(
                    f'<rect x="{x + 26 * a}" y="{y}" width="22" height="17" rx="3" fill="{color}"/>'
                )
            label(x + 164, y + 14, str(v) + "/6", 15, 700)
    label(
        34,
        378,
        "M109.5g     Each filled segment represents one complete run. These six conditions were previously studied.",
        15,
    )
    (root / "docs/routes.svg").write_text(
        "".join(parts) + "</g></svg>", encoding="utf8"
    )


def page():
    payload = []
    for r in records:
        c = r["condition"]
        payload.append(
            dict(
                n=c["node_count"],
                m=c["edge_budget"],
                seed=r["seed"],
                i=r["condition_index"],
                methods=[
                    dict(
                        count=r["methods"][k]["qualified_count"],
                        seconds=r["methods"][k]["active_seconds"],
                        status=r["methods"][k]["status"],
                        rows=r["methods"][k]["strict_rows"],
                    )
                    for k in methods
                ],
            )
        )
    content = (root / "docs/viewer.template").read_text(encoding="utf8")
    (root / "Explorer.html").write_text(
        content.replace(
            "__RUNS__",
            json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c"),
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    figure()
    page()
