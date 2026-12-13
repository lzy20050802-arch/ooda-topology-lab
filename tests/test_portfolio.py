"""Public user journeys and the independent numerical and structural gates."""

from __future__ import annotations

import json
from http.client import HTTPConnection
from contextlib import closing
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from studio.build import render
from topolab.__main__ import main
from topolab.api import dispatch
from topolab.common import ROOT
from topolab.numerics import enclose
from topolab.server import Handler


def test_cli_generation_to_inspection(tmp_path, capsys):
    file = tmp_path / "custom" / "run.json"
    job = ["generate", "--roles", "3", "3", "2", "2", "--edges", "17", "-o", str(file)]
    main(job)
    data = json.loads(file.read_text(encoding="utf-8"))
    assert data["qualified_count"] == 4
    before = file.read_bytes()
    with pytest.raises(SystemExit):
        main(job)
    assert file.read_bytes() == before
    capsys.readouterr()
    main(["analyze", str(file), "--index", "3"])
    actual = json.loads(capsys.readouterr().out)
    assert actual["R2"] == data["strict_rows"][3]["certificate"]["R2"]
    assert actual["edges"] == data["strict_rows"][3]["edges"]


def test_cli_custom_repair(tmp_path, capsys):
    main(
        ["recover", "--input", str(ROOT / "examples" / "nested.json"), "--budget", "1"]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["minimum_cost"] == 3
    assert len(result["proofs"][0]["cuts"]) == 2
    main(["scenarios"])
    assert len(json.loads(capsys.readouterr().out)) == 15


def test_reject_unknown_fields_and_invalid_graph():
    with pytest.raises(ValueError):
        dispatch("generate", {"roles": [2, 3, 4, 5], "edges": 21, "checkpoint": "bad"})
    with pytest.raises(ValueError):
        dispatch("analyze", dict(graph={"roles": [2] * 4, "strict_rows": []}))
    with pytest.raises(ValueError):
        dispatch("recover", dict(scenario="not-a-case"))


def test_offline_workbench_tracks_benchmarks():
    generated = render()
    assert generated == (ROOT / "Workbench.html").read_text(encoding="utf-8")
    assert "DATA_BUNDLE" not in generated and 'src="https://' not in generated


def test_independent_bracket_on_slow_non_normal_example():
    snapshots = json.loads(
        (ROOT / "benchmarks" / "recovery.json").read_text(encoding="utf-8")
    )
    run = next(
        r
        for r in snapshots["runs"]
        if r["scenario_id"] == "S88_N14_C185_root"
        and r["method"] == "degree_first_repair"
    )
    row = run["rows"][0]
    args = (run["surviving_nodes"], row["edges"], row["root"])
    result = enclose(*args, row["T"], row["J"])
    assert result.upper - result.lower < 3.1e-7
    assert result.upper < row["T"] and result.tail == "semigroup"
    with pytest.raises(ValueError):
        enclose(*args, 1.0, row["J"])
    with pytest.raises(ValueError):
        enclose(*args, row["T"], row["J"] + 1.0)


def test_local_workbench_api():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(method, path, payload=None, origin=None):
            with closing(
                HTTPConnection("127.0.0.1", server.server_port, timeout=20)
            ) as connection:
                headers = {"Content-Type": "application/json"}
                if origin:
                    headers["Origin"] = origin
                connection.request(
                    method,
                    path,
                    body=json.dumps(payload) if payload else None,
                    headers=headers,
                )
                r = connection.getresponse()
                body = r.read()
                return r.status, json.loads(
                    body
                ) if r.headers.get_content_type() == "application/json" else body

        try:
            assert request("GET", "/api/info")[1]["mode"] == "local"
            assert request("GET", "/")[1] == (ROOT / "Workbench.html").read_bytes()
            assert request("GET", "/README.md")[0] == 404
            assert (
                request(
                    "POST",
                    "/api/generate",
                    {"roles": [2] * 4, "edges": 10},
                    origin="https://example.invalid",
                )[0]
                == 403
            )
            assert (
                request("POST", "/api/generate", {"roles": [9] * 4, "edges": 60})[0]
                == 400
            )
            status, result = request(
                "POST", "/api/generate", {"roles": [2] * 4, "edges": 10, "target": 2}
            )
            assert status == 200 and result["qualified_count"] == 2
            status, a = request("POST", "/api/analyze", dict(graph=result))
            assert status == 200 and a["R1"] == 0.6
            status, b = request(
                "POST",
                "/api/recover",
                dict(
                    scenario=dict(
                        roles=[2] * 4, edges=a["edges"], failed_edges=[a["edges"][-1]]
                    ),
                    budget=1,
                ),
            )
            assert status == 200 and b["minimum_cost"] == 0
        finally:
            server.shutdown()
            thread.join()
