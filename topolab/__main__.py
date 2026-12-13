"""CLI for generating, inspecting and repairing fixed-role communication graphs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import dispatch, read_json
from .common import TASKS


def parser():
    root = argparse.ArgumentParser(prog="python -m topolab", description=__doc__)
    subs = root.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        p = subs.add_parser(name, help=help_text)
        p.add_argument("-o", "--output", type=Path, help="write JSON to a new file")
        return p

    g = command("generate", "generate labelled graphs and verify every output")
    g.add_argument(
        "--roles",
        nargs=4,
        type=int,
        metavar=("OBS", "ORI", "DEC", "ACT"),
        required=True,
    )
    g.add_argument("--edges", required=True, type=int)
    g.add_argument("--target", default=4, type=int)
    g.add_argument("--strict", type=int)
    g.add_argument("--cap", type=int)
    g.add_argument("--task", choices=tuple(TASKS), default="fast_low_error")
    g.add_argument("--seed", type=int, default=110100)
    g.add_argument(
        "--checkpoint", type=Path, help="resume from a compatible checkpoint"
    )

    f = command("families", "one representative per role-preserving isomorphism class")
    f.add_argument(
        "--roles",
        nargs=4,
        type=int,
        metavar=("OBS", "ORI", "DEC", "ACT"),
        required=True,
    )
    f.add_argument("--edges", required=True, type=int)
    f.add_argument("--target", default=4, type=int)
    f.add_argument("--task", choices=tuple(TASKS), default="fast_low_error")
    f.add_argument("--seed", type=int, default=110100)

    inv = command(
        "capacity", "find all edge budgets supporting K distinct structural families"
    )
    inv.add_argument(
        "--roles",
        nargs=4,
        type=int,
        metavar=("OBS", "ORI", "DEC", "ACT"),
        required=True,
    )
    inv.add_argument("--target", default=4, type=int)
    inv.add_argument("--task", choices=tuple(TASKS), default="fast_low_error")

    a = command("analyze", "single and double failures, strict T and J")
    a.add_argument(
        "input", type=Path, help="graph JSON, generation output or - for stdin"
    )
    a.add_argument(
        "--index", type=int, default=0, help="zero-based row of a generation output"
    )
    a.add_argument("--examples", type=int, default=4)

    command("scenarios", "list available historical scenario inputs")
    r = command("recover", "recover a predefined or custom failure scenario")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--scenario", help="scenario ID from the scenarios command")
    src.add_argument(
        "--input", type=Path, help="custom scenario JSON file or - for stdin"
    )
    r.add_argument("--budget", type=int)
    r.add_argument(
        "--method",
        choices=("cut_repair", "simple_star_repair", "degree_first_repair"),
        default="cut_repair",
    )
    r.add_argument("--seed", type=int, default=8801)
    for name, desc in (
        ("tradeoff", "maximum R1 at each edit budget, up to 32 survivors"),
        ("harden", "minimize the observed cost of a strictly robust repair"),
    ):
        h = command(name, desc)
        scenario = h.add_mutually_exclusive_group(required=True)
        scenario.add_argument("--scenario", help="registered failure ID")
        scenario.add_argument("--input", type=Path, help="custom failure JSON or -")
        h.add_argument(
            "--max-cost", type=int, default=16, help="upper limit on edge edits"
        )
        if name == "harden":
            h.add_argument("--budget", type=int, default=8, help="maximum strict calls")
            h.add_argument(
                "--method",
                choices=("structure", "greedy", "exchange"),
                default="exchange",
            )
    web = subs.add_parser(
        "studio", help="serve the local workbench and enable custom requests"
    )
    web.add_argument("--port", type=int, default=8765)
    web.add_argument(
        "--open",
        action="store_true",
        help="open the localhost URL in the default browser",
    )
    return root


def main(argv=None):
    cli = parser()
    fields = vars(cli.parse_args(argv))
    name = fields.pop("command")
    try:
        if name == "studio":
            from .server import serve

            serve(fields["port"], open_browser=fields["open"])
            return
        output = fields.pop("output")
        if output and output.exists():
            raise ValueError("Output exists. Choose a new filename.")
        if name == "generate":
            from .generation import generate

            if (
                output
                and fields["checkpoint"]
                and fields["checkpoint"].resolve() == output.resolve()
            ):
                raise ValueError("Checkpoint path and output path must differ")
            result = generate(**fields)
        else:
            if name == "analyze":
                fields["graph"] = read_json(fields.pop("input"))
            elif name in ("recover", "tradeoff", "harden"):
                path = fields.pop("input")
                if path:
                    fields["scenario"] = read_json(path)
            result = dispatch(name, fields)
        encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(encoded + "\n")
            print(output)
        else:
            print(encoded)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
