"""Minimal HTTP API for the platform server (stdlib-only, no new dependencies).

This is the transport layer a future client/server deployment reuses. The JSON
contracts mirror the CLI/application-service layer (rexp.server.services).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.scheduler import Scheduler
from rexp.server import assets
from rexp.server.services import (
    add_dataset,
    add_model,
    analyze_run,
    cancel_run,
    create_project,
    doctor_info,
    env_list,
    eval_run,
    get_dataset,
    get_model,
    get_run,
    list_datasets,
    list_models,
    list_projects,
    list_runs,
    list_skills,
    node_info,
    platform_config,
    platform_facts,
    queue_runs,
    remove_dataset,
    remove_model,
    resume_run,
    retry_run,
    run_analysis_result,
    run_metrics,
    submit_run,
    update_dataset,
    update_model,
    upload_project_files,
)


class PlatformApiServer:
    """Owns the scheduler and an HTTP server exposing a JSON API."""

    def __init__(self, paths: Paths, store: StateStore, scheduler: Scheduler | None = None):
        self.paths = paths
        self.store = store
        self.scheduler = scheduler
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, host: str = "127.0.0.1", port: int = 8765) -> "PlatformApiServer":
        # Warm up heavy detection on the main thread BEFORE serving: the first
        # platform_facts call probes conda environments (a subprocess can
        # subprocess may take up to 180s). Running that inside a request thread
        # blocks the request, and while torch initializes it holds the GIL, so
        # remote clients see RemoteDisconnected / hanging ping. Warming up here
        # keeps every request fast, same as `lab mcp` does.
        platform_facts(self.paths)
        doctor_info(self.paths)
        assets.mark_stale_downloads(self.paths)
        if self.scheduler is not None:
            self.scheduler.start()
        server = self

        class Handler(BaseHTTPRequestHandler):
            # HTTP/1.1 keep-alive lets remote clients (MCP over UU relays) reuse
            # one TCP connection instead of churning a new one per request.
            protocol_version = "HTTP/1.1"
            # Bound every request socket so a stuck peer (relay drops, client
            # vanishes) cannot leak handler threads forever; 600s covers large
            # project uploads while still erroring out dead connections.
            timeout = 600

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
                self._t0 = time.perf_counter()
                parts = urlparse(self.path)
                try:
                    if parts.path == "/api/v1/health":
                        state = server.store.get_platform_status() or {}
                        return self._send({"ok": True, "status": state.get("status")})
                    if parts.path == "/api/v1/platform/info":
                        return self._send(platform_facts(server.paths))
                    if parts.path == "/api/v1/platform/config":
                        return self._send(platform_config(server.paths))
                    if parts.path == "/api/v1/skills":
                        return self._send(list_skills(server.paths))
                    if parts.path == "/api/v1/queue":
                        return self._send({"runs": queue_runs(server.paths)})
                    if parts.path == "/api/v1/projects":
                        return self._send({"projects": list_projects(server.paths)})
                    if parts.path == "/api/v1/node":
                        return self._send(node_info(server.paths))
                    if parts.path == "/api/v1/envs":
                        return self._send({"environments": env_list(server.paths)})
                    if parts.path == "/api/v1/models":
                        return self._send({"models": list_models(server.paths)})
                    if parts.path == "/api/v1/datasets":
                        return self._send({"datasets": list_datasets(server.paths)})
                    if parts.path.startswith("/api/v1/models/"):
                        segments = parts.path.strip("/").split("/")
                        if len(segments) == 4:
                            return self._send(get_model(server.paths, segments[3]))
                    if parts.path.startswith("/api/v1/datasets/"):
                        segments = parts.path.strip("/").split("/")
                        if len(segments) == 4:
                            return self._send(get_dataset(server.paths, segments[3]))
                    if parts.path == "/api/v1/doctor":
                        return self._send(doctor_info(server.paths))
                    if parts.path == "/api/v1/runs":
                        query = parse_qs(parts.query)
                        runs = list_runs(
                            server.paths,
                            project=(query.get("project") or [None])[0],
                            status=(query.get("status") or [None])[0],
                        )
                        return self._send({"runs": runs})
                    if parts.path.startswith("/api/v1/runs/"):
                        segments = parts.path.strip("/").split("/")
                        run_id = segments[3]
                        if len(segments) == 4:
                            run = get_run(server.paths, run_id)
                            if run is None:
                                return self._error("run not found", 404)
                            return self._send(run)
                        if len(segments) == 5 and segments[4] == "metrics":
                            return self._send(run_metrics(server.paths, run_id))
                        if len(segments) == 5 and segments[4] == "analysis":
                            return self._send(run_analysis_result(server.paths, run_id))
                    return self._error("not found", 404)
                except FileNotFoundError as exc:
                    return self._error(str(exc), 404)
                except Exception as exc:  # noqa: BLE001
                    return self._error(f"{type(exc).__name__}: {exc}", 500)

            def do_POST(self) -> None:
                self._t0 = time.perf_counter()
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
                    if parts.path == "/api/v1/projects":
                        rec = create_project(
                            server.paths,
                            body["project"],
                            body.get("version", "v1"),
                            body.get("template", "default"),
                        )
                        return self._send(rec, 201)
                    if parts.path == "/api/v1/models":
                        rec = add_model(
                            server.paths,
                            body["name"],
                            body.get("source"),
                            body.get("repo_id"),
                            body.get("path"),
                            body.get("description"),
                        )
                        return self._send(rec, 201)
                    if parts.path == "/api/v1/datasets":
                        rec = add_dataset(
                            server.paths,
                            body["name"],
                            body.get("source"),
                            body.get("repo_id"),
                            body.get("path"),
                            body.get("description"),
                        )
                        return self._send(rec, 201)
                    if parts.path.startswith("/api/v1/models/"):
                        segments = parts.path.strip("/").split("/")
                        name, action = segments[3], (segments[4] if len(segments) > 4 else None)
                        if action == "update":
                            return self._send(update_model(server.paths, name, body.get("description"), body.get("source"), body.get("repo_id")))
                        if action == "remove":
                            return self._send(remove_model(server.paths, name))
                    if parts.path.startswith("/api/v1/datasets/"):
                        segments = parts.path.strip("/").split("/")
                        name, action = segments[3], (segments[4] if len(segments) > 4 else None)
                        if action == "update":
                            return self._send(update_dataset(server.paths, name, body.get("description"), body.get("source"), body.get("repo_id")))
                        if action == "remove":
                            return self._send(remove_dataset(server.paths, name))
                    if parts.path.startswith("/api/v1/projects/") and parts.path.endswith("/upload"):
                        segments = parts.path.strip("/").split("/")
                        project, version = segments[3], segments[4]
                        result = upload_project_files(server.paths, project, version, body.get("files", {}))
                        return self._send(result, 201)
                    if parts.path.startswith("/api/v1/runs/"):
                        segments = parts.path.strip("/").split("/")
                        run_id = segments[3]
                        action = segments[4] if len(segments) > 4 else None
                        if action == "resume":
                            return self._send(resume_run(server.paths, run_id))
                        if action == "cancel":
                            return self._send(cancel_run(server.paths, run_id))
                        if action == "retry":
                            return self._send(retry_run(server.paths, run_id, body.get("config_path")))
                        if action == "eval":
                            return self._send(eval_run(server.paths, run_id, body.get("evaluator")))
                        if action == "analyze":
                            return self._send(analyze_run(server.paths, run_id, body.get("script")))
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

            def log_message(self, fmt: str, *args) -> None:
                # One line per request to stderr (visible in `lab server` output
                # or its redirected log), with duration so slow requests are easy
                # to spot.
                elapsed = ""
                t0 = getattr(self, "_t0", None)
                if t0 is not None:
                    elapsed = " [%dms]" % int((time.perf_counter() - t0) * 1000)
                sys.stderr.write(
                    "%s - - [%s] %s%s\n"
                    % (self.client_address[0], self.log_date_time_string(), fmt % args, elapsed)
                )

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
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
