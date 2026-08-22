"""Thin HTTP client for the platform server (for future client/remote use)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request


class PlatformClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.base_url + path, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict:
        return self._get("/api/v1/health")

    def platform_info(self) -> dict:
        return self._get("/api/v1/platform/info")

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

    def submit(self, project: str, version: str, config_path: str) -> dict:
        return self._post(
            "/api/v1/runs",
            {"project": project, "version": version, "config_path": config_path},
        )

    def stop(self) -> dict:
        return self._post("/api/v1/control/stop", {})

