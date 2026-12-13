"""Start an ephemeral localhost server, drive Edge/Chromium, then stop it."""

from __future__ import annotations
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import subprocess
import sys

from topolab.server import Handler


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/browser")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as service:
        worker = Thread(target=service.serve_forever, daemon=True)
        worker.start()
        try:
            subprocess.run(
                [
                    "node",
                    str(Path(__file__).with_name("check.cjs")),
                    str(output),
                    f"http://127.0.0.1:{service.server_port}/",
                ],
                check=True,
                timeout=150,
            )
        finally:
            service.shutdown()
            worker.join()
