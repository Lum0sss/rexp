"""Minimal HTTP API for the platform server (stdlib-only, no new dependencies).

This is the transport layer a future client/server deployment reuses. The JSON
contracts mirror the CLI/application-service layer (rexp.server.services).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.scheduler import Scheduler
from rexp.server.services import get_run, list_runs, platform_facts, submit_run


class PlatformApiServer:
    """Owns the scheduler and an HTTP server exposing a JSON API."""

    def __init__(self, paths: Paths, store: StateStore, scheduler: Scheduler | None = None):
        self.paths = paths
        self.store = store
        self.scheduler = scheduler
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, host: str = "127.0.0.1", port: int = 8765) -> "PlatformApiServer":
        if self.scheduler is not None:
            self.scheduler.start()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, obj, code: int = 200) -> None:
                data = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _error(self, msg: str, code: int) -> None:
                self._send({"error": msg}, code)

            def do_GET(self) -> None:
                parts = urlparse(self.path)
                try:
                    if parts.path == "/api/v1/health":
                        state = server.store.get_platform_status() or {}
                        return self._send({"ok": True, "status": state.get("status")})
                    if parts.path == "/api/v1/platform/info":
                        return self._send(platform_facts(server.paths))
                    if parts.path == "/api/v1/runs":
                        query = parse_qs(parts.query)
                        runs = list_runs(
                            server.paths,
                            project=(query.get("project") or [None])[0],
                            status=(query.get("status") or [None])[0],
                        )
                        return self._send({"runs": runs})
                    if parts.path.startswith("/api/v1/runs/"):
                        run_id = parts.path.rsplit("/", 1)[-1]
                        run = get_run(server.paths, run_id)
                        if run is None:
                            return self._error("run not found", 404)
                        return self._send(run)
                    return self._error("not found", 404)
                except Exception as exc:  # noqa: BLE001
                    return self._error(f"{type(exc).__name__}: {exc}", 500)

            def do_POST(self) -> None:
                parts = urlparse(self.path)
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    body = (
                        json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                        if length
                        else {}
                    )
                    if parts.path == "/api/v1/runs":
                        rec = submit_run(
                            server.paths,
                            body["project"],
                            body["version"],
                            body["config_path"],
                        )
                        return self._send(rec, 201)
                    if parts.path == "/api/v1/control/stop":
                        threading.Thread(target=server.stop, daemon=True).start()
                        return self._send({"ok": True})
                    return self._error("not found", 404)
                except KeyError as exc:
                    return self._error(f"missing field {exc}", 400)
                except (FileNotFoundError, ValueError) as exc:
                    return self._error(f"{type(exc).__name__}: {exc}", 400)
                except Exception as exc:  # noqa: BLE001
                    return self._error(f"{type(exc).__name__}: {exc}", 500)

            def log_message(self, *args) -> None:
                pass

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self.scheduler is not None:
            self.scheduler.stop(timeout=60)

