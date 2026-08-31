"""Thin HTTP client for the REXP platform server."""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request

# Transient transport errors: relays (UU etc.) may reset the first connection
# after an idle/closed session; retrying once usually succeeds.
# urllib.error.RemoteDisconnected (when present) subclasses ConnectionResetError,
# so catching ConnectionResetError covers it portably.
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

    def _open(self, url_or_req, timeout: float):
        try:
            return urllib.request.urlopen(url_or_req, timeout=timeout)
        except _TRANSIENT_ERRORS:
            time.sleep(0.5)
            return urllib.request.urlopen(url_or_req, timeout=timeout)

    def _get(self, path: str) -> dict:
        # Scalar timeout covers connect + read (60s); urllib on current Pythons
        # does not accept a (connect, read) tuple here.
        with self._open(self.base_url + path, 60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._open(req, 120) as resp:
            return json.loads(resp.read().decode("utf-8"))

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
