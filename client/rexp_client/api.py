"""Keep-alive HTTP client for the REXP platform server.

Reuses one TCP connection per PlatformClient instance so remote sessions
(UU relays etc.) do not churn a new connection per request; transient
errors reconnect and retry once.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.parse

_TRANSIENT_ERRORS = (
    ConnectionResetError,
    ConnectionAbortedError,
    BrokenPipeError,
    TimeoutError,
    socket.timeout,
    http.client.BadStatusLine,
    http.client.IncompleteRead,
)


class PlatformClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        parts = urllib.parse.urlsplit(self.base_url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self._tls = parts.scheme == "https"
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.RLock()

    def _new_conn(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self._tls else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=120)

    def _close_conn(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        last_exc: Exception | None = None
        for attempt in (1, 2):
            try:
                with self._lock:
                    if self._conn is None:
                        self._conn = self._new_conn()
                    headers = {"Content-Type": "application/json"} if body else {}
                    self._conn.request(method, path, body=body, headers=headers)
                    resp = self._conn.getresponse()
                    data = resp.read()
                    if resp.status >= 400:
                        detail = data.decode("utf-8", "replace")
                        raise RuntimeError(f"HTTP {resp.status}: {detail}")
                    return json.loads(data.decode("utf-8"))
            except _TRANSIENT_ERRORS as exc:
                last_exc = exc
                self._close_conn()
                if attempt == 1:
                    time.sleep(0.5)
                    continue
                raise
            except (OSError, http.client.HTTPException) as exc:
                self._close_conn()
                raise
        raise last_exc  # pragma: no cover

    def _get(self, path: str) -> dict:
        return self._request("GET", path)

    def _post(self, path: str, payload: dict) -> dict:
        return self._request("POST", path, payload)

    def health(self) -> dict:
        return self._get("/api/v1/health")

    def platform_info(self) -> dict:
        return self._get("/api/v1/platform/info")

    def platform_config(self) -> dict:
        return self._get("/api/v1/platform/config")

    def skills(self) -> dict:
        return self._get("/api/v1/skills")

    def list_runs(self, project=None, status=None) -> dict:
        params = []
        if project:
            params.append(f"project={project}")
        if status:
            params.append(f"status={status}")
        suffix = ("?" + "&".join(params)) if params else ""
        return self._get("/api/v1/runs" + suffix)

    def get_run(self, run_id: str) -> dict:
        return self._get(f"/api/v1/runs/{run_id}")

    def queue(self) -> dict:
        return self._get("/api/v1/queue")

    def projects(self) -> dict:
        return self._get("/api/v1/projects")

    def create_project(self, project: str, version: str = "v1", template: str = "default") -> dict:
        return self._post("/api/v1/projects", {"project": project, "version": version, "template": template})

    def upload(self, project: str, version: str, files: dict) -> dict:
        return self._post(f"/api/v1/projects/{project}/{version}/upload", {"files": files})

    def node_info(self) -> dict:
        return self._get("/api/v1/node")

    def envs(self) -> dict:
        return self._get("/api/v1/envs")

    def doctor(self) -> dict:
        return self._get("/api/v1/doctor")

    def run_metrics(self, run_id: str) -> dict:
        return self._get(f"/api/v1/runs/{run_id}/metrics")

    def run_analysis(self, run_id: str) -> dict:
        return self._get(f"/api/v1/runs/{run_id}/analysis")

    def submit(self, project: str, version: str, config_path: str) -> dict:
        return self._post("/api/v1/runs", {"project": project, "version": version, "config_path": config_path})

    def resume(self, run_id: str) -> dict:
        return self._post(f"/api/v1/runs/{run_id}/resume", {})

    def cancel(self, run_id: str) -> dict:
        return self._post(f"/api/v1/runs/{run_id}/cancel", {})

    def retry(self, run_id: str, config_path=None) -> dict:
        return self._post(f"/api/v1/runs/{run_id}/retry", {"config_path": config_path})

    def eval(self, run_id: str, evaluator=None) -> dict:
        return self._post(f"/api/v1/runs/{run_id}/eval", {"evaluator": evaluator})

    def analyze(self, run_id: str, script=None) -> dict:
        return self._post(f"/api/v1/runs/{run_id}/analyze", {"script": script})

    # ---- model assets ----
    def models(self) -> dict:
        return self._get("/api/v1/models")

    def model(self, name: str) -> dict:
        return self._get(f"/api/v1/models/{name}")

    def add_model(self, name: str, source=None, repo_id=None, path=None, description=None) -> dict:
        return self._post("/api/v1/models", {
            "name": name, "source": source, "repo_id": repo_id,
            "path": path, "description": description,
        })

    def update_model(self, name: str, description=None, source=None, repo_id=None) -> dict:
        return self._post(f"/api/v1/models/{name}/update", {
            "description": description, "source": source, "repo_id": repo_id,
        })

    def remove_model(self, name: str) -> dict:
        return self._post(f"/api/v1/models/{name}/remove", {})

    # ---- dataset assets ----
    def datasets(self) -> dict:
        return self._get("/api/v1/datasets")

    def dataset(self, name: str) -> dict:
        return self._get(f"/api/v1/datasets/{name}")

    def add_dataset(self, name: str, source=None, repo_id=None, path=None, description=None) -> dict:
        return self._post("/api/v1/datasets", {
            "name": name, "source": source, "repo_id": repo_id,
            "path": path, "description": description,
        })

    def update_dataset(self, name: str, description=None, source=None, repo_id=None) -> dict:
        return self._post(f"/api/v1/datasets/{name}/update", {
            "description": description, "source": source, "repo_id": repo_id,
        })

    def remove_dataset(self, name: str) -> dict:
        return self._post(f"/api/v1/datasets/{name}/remove", {})
