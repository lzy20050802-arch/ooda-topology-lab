"""Opt-in localhost workbench. Only bounded JSON operations, no file API."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import BoundedSemaphore

from .api import dispatch, graph_input
from .common import ROOT, check_int


class Handler(BaseHTTPRequestHandler):
    server_version = "TopologyLab/2"
    slots = BoundedSemaphore(2)

    def _send(self, status, payload, mime="application/json"):
        if mime == "application/json":
            payload = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode(
                "utf-8"
            )
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def _same_origin(self):
        allowed = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get("Host") == allowed
            and self.headers.get("Origin", f"http://{allowed}") == f"http://{allowed}"
        )

    def do_GET(self):
        if not self._same_origin():
            return self._send(403, dict(error="Use the printed loopback URL"))
        if self.path in ("/", "/Workbench.html"):
            return self._send(200, (ROOT / "Workbench.html").read_bytes(), "text/html")
        if self.path == "/api/info":
            return self._send(200, dict(version=2, mode="local", max_nodes=32))
        return self._send(404, dict(error="Unknown endpoint"))

    def do_POST(self):
        if not self._same_origin():
            return self._send(
                403, dict(error="A local same-origin request is required")
            )
        if self.path not in (
            "/api/generate",
            "/api/families",
            "/api/analyze",
            "/api/recover",
            "/api/harden",
            "/api/tradeoff",
        ):
            return self._send(404, dict(error="Unknown endpoint"))
        if self.headers.get_content_type() != "application/json":
            return self._send(415, dict(error="Use application/json"))
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 < length <= 131072:
                return self._send(413, dict(error="Send at most 128 KiB"))
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            operation = self.path.split("/")[-1]
            data = (
                payload
                if operation in ("generate", "families")
                else payload.get("graph" if operation == "analyze" else "scenario")
            )
            if isinstance(data, dict):
                from .common import configuration

                config = configuration(data.get("roles"))
                check_int(config.node_count, 4, 32, "browser nodes")
                edges = (
                    graph_input(data, payload.get("index", 0))[1]
                    if operation == "analyze"
                    else data.get("edges")
                )
                check_int(
                    len(edges) if isinstance(edges, list) else edges,
                    1,
                    256,
                    "browser edges",
                )
            if operation in ("harden", "tradeoff"):
                check_int(payload.get("max_cost", 16), 0, 16, "browser max_cost")
                if operation == "harden":
                    check_int(payload.get("budget", 8), 1, 8, "browser strict calls")
            if operation == "recover" and payload.get("budget") is not None:
                check_int(payload["budget"], 1, 24, "browser budget")
            if operation in ("generate", "families"):
                for field in ("target", "cap", "strict"):
                    if field in payload:
                        check_int(
                            payload[field], 1, 12 if field == "target" else 24, field
                        )
        except (TypeError, ValueError, KeyError) as exc:
            return self._send(400, dict(error=str(exc)))
        if not self.slots.acquire(blocking=False):
            return self._send(429, dict(error="Two jobs are running. Retry shortly."))
        try:
            result = dispatch(operation, payload)
        except (TypeError, ValueError, KeyError) as exc:
            return self._send(400, dict(error=str(exc)))
        except Exception as exc:
            self.log_error("Computation failed: %r", exc)
            return self._send(
                500, dict(error="Computation failed; see the local terminal.")
            )
        finally:
            self.slots.release()
        return self._send(200, result)


def serve(port=8765, *, open_browser=False):
    check_int(port, 0, 65535, "port")
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(
            f"Open http://127.0.0.1:{server.server_port}/   Ctrl+C to stop.", flush=True
        )
        if open_browser:
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
