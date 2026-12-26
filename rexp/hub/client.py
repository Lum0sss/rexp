"""Remote HTTP client and local session config for talking to a Central Hub."""
from __future__ import annotations

import json
import os
from pathlib import Path
import ssl
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from rexp.core.machine import machine_dir


def hub_client_config_path() -> Path:
    override = os.environ.get("REXP_HUB_CLIENT_CONFIG")
    if override:
        return Path(override).expanduser()
    return machine_dir() / "hub-client.json"


def load_hub_client_config() -> dict:
    path = hub_client_config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_hub_client_config(data: dict) -> Path:
    path = hub_client_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    tmp.replace(path)
    return path


class HubClientError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status
        self.message = message


class HubClient:
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        verify_tls: bool | None = None,
        timeout: float = 20.0,
    ):
        cfg = load_hub_client_config()
        resolved_url = base_url or os.environ.get("REXP_HUB_URL") or cfg.get("url")
        if not resolved_url:
            raise ValueError("Hub URL is not configured. Run `rexp hub login --url http://<hub>:8800 ...` first.")
        self.base_url = str(resolved_url).rstrip("/")
        self.token = token if token is not None else (os.environ.get("REXP_HUB_TOKEN") or cfg.get("token") or "")
        self.verify_tls = cfg.get("verify_tls", True) if verify_tls is None else verify_tls
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        *,
        query: dict | None = None,
        body: dict | None = None,
        auth: bool = True,
    ) -> dict:
        url = f"{self.base_url}{path}"
        if query:
            filtered = {k: str(v) for k, v in query.items() if v is not None}
            if filtered:
                url = f"{url}?{urlencode(filtered)}"
        headers = {}
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None
        if method.upper() == "POST":
            headers["Content-Type"] = "application/json; charset=utf-8"
            data = json.dumps(body or {}, ensure_ascii=False).encode("utf-8")
        req = Request(url, data=data, headers=headers, method=method.upper())
        ctx = ssl._create_unverified_context() if (url.startswith("https://") and not self.verify_tls) else None
        try:
            with urlopen(req, timeout=self.timeout, context=ctx) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            message = f"Hub returned HTTP {exc.code}"
            try:
                err = json.loads(exc.read().decode("utf-8"))
                if isinstance(err, dict) and err.get("error"):
                    message = str(err["error"])
            except Exception:
                pass
            raise HubClientError(exc.code, message) from exc
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            raise HubClientError(0, f"Hub unreachable: {exc}") from exc

    def health(self) -> dict:
        return self.request("GET", "/api/v1/hub/health", auth=False)

    def login(self, username: str, password: str) -> dict:
        result = self.request(
            "POST",
            "/api/v1/hub/auth/login",
            body={"username": username, "password": password},
            auth=False,
        )
        self.token = result["token"]
        return result

    def logout(self) -> dict:
        return self.request("POST", "/api/v1/hub/auth/logout", body={})

    def me(self) -> dict:
        return self.request("GET", "/api/v1/hub/auth/me")

    def overview(self, *, include_resources: bool = True) -> dict:
        return self.request("GET", "/api/v1/hub/overview", query={"resources": "1" if include_resources else "0"})

    def cluster_runs(self, *, status: str = "all", search: str = "", limit_per_node: int = 20, mine: bool = False) -> dict:
        query: dict = {"status": status, "search": search, "limit_per_node": limit_per_node}
        if mine:
            query["mine"] = "1"
        return self.request("GET", "/api/v1/hub/runs", query=query)

    def create_user(
        self,
        username: str,
        password: str,
        *,
        role: str = "member",
        server_username: str | None = None,
    ) -> dict:
        body: dict = {"username": username, "password": password, "role": role}
        if server_username:
            body["server_username"] = server_username
        return self.request("POST", "/api/v1/hub/users", body=body)

    def list_users(self) -> dict:
        return self.request("GET", "/api/v1/hub/users")

    def register_node(self, api_url: str, token: str, *, node_id: str | None = None, description: str = "") -> dict:
        body = {"api_url": api_url, "token": token, "description": description}
        if node_id:
            body["node_id"] = node_id
        return self.request("POST", "/api/v1/hub/nodes", body=body)

    def create_join_token(
        self,
        *,
        node_id: str | None = None,
        description: str = "",
        ttl_seconds: float = 900.0,
    ) -> dict:
        body: dict = {"hub_url": self.base_url, "description": description, "ttl_seconds": ttl_seconds}
        if node_id:
            body["node_id"] = node_id
        return self.request("POST", "/api/v1/hub/join-tokens", body=body)

    def node_runs(self, node_id: str, *, page: int = 1, page_size: int = 30, status: str = "all", search: str = "", mine: bool = False) -> dict:
        query: dict = {"page": page, "page_size": page_size, "status": status, "search": search}
        if mine:
            query["mine"] = "1"
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/runs", query=query)

    def node_queue(self, node_id: str, *, page: int = 1, page_size: int = 30, mine: bool = False) -> dict:
        query: dict = {"page": page, "page_size": page_size}
        if mine:
            query["mine"] = "1"
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/queue", query=query)

    def node_resources(self, node_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/resources")

    def node_assets(self, node_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/assets")

    def node_run(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/runs/{run_id}")

    def node_logs(self, node_id: str, run_id: str, *, lines: int = 100) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/logs", query={"lines": lines})

    def node_run_results(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/results")

    def node_read_file(self, node_id: str, run_id: str, rel_path: str, *, max_bytes: int = 262144) -> dict:
        return self.request(
            "GET",
            f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/file",
            query={"path": rel_path, "max_bytes": max_bytes},
        )

    def node_evaluate(self, node_id: str, run_id: str, *, script: str | None = None) -> dict:
        body = {"script": script} if script else {}
        return self.request("POST", f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/actions/evaluate", body=body)

    def node_analyze(self, node_id: str, run_id: str, *, script: str | None = None) -> dict:
        body = {"script": script} if script else {}
        return self.request("POST", f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/actions/analyze", body=body)

    def cluster_tune(self, *, owner: str = "", mine: bool = False) -> dict:
        query: dict = {}
        if owner:
            query["owner"] = owner
        if mine:
            query["mine"] = "1"
        return self.request("GET", "/api/v1/hub/tune", query=query)

    def node_tune_list(self, node_id: str, *, mine: bool = False) -> dict:
        query = {"mine": "1"} if mine else {}
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/tune", query=query)

    def node_tune_summary(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/tune/{run_id}")

    def node_tune_trials(
        self,
        node_id: str,
        run_id: str,
        *,
        page: int = 1,
        page_size: int = 30,
        sort: str = "default",
        status: str = "all",
        query: str = "",
        active: bool = False,
    ) -> dict:
        return self.request(
            "GET",
            f"/api/v1/hub/nodes/{node_id}/tune/{run_id}/trials",
            query={
                "page": page,
                "page_size": page_size,
                "sort": sort,
                "status": status,
                "query": query,
                "active": "1" if active else "0",
            },
        )

    def node_tune_charts(self, node_id: str, run_id: str, metric: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/tune/{run_id}/charts", query={"metric": metric})

    def node_tune_trial(self, node_id: str, run_id: str, trial_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/tune/{run_id}/trial/{trial_id}")

    def node_tune_policy(self, node_id: str, run_id: str, yield_to_normal: bool) -> dict:
        return self.request(
            "POST",
            f"/api/v1/hub/nodes/{node_id}/tune/{run_id}/policy",
            body={"yield_to_normal": bool(yield_to_normal)},
        )

    def node_run_action(self, node_id: str, run_id: str, action: str, *, confirm: bool = False) -> dict:
        body = {"confirmRunId": run_id} if (action in ("cancel", "clean") and confirm) else {}
        return self.request("POST", f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/actions/{action}", body=body)

    def preview_placement(
        self,
        *,
        config_file: str | None = None,
        gpu_count: int | None = None,
        gpu_model: str | None = None,
        min_vram_gb: float = 0.0,
        accelerator_backend: str = "auto",
        environment: str | None = None,
        target_node: str | None = None,
    ) -> dict:
        body: dict = {
            "min_vram_gb": min_vram_gb,
            "accelerator_backend": accelerator_backend,
        }
        if config_file:
            body["config"] = Path(config_file).expanduser().read_text(encoding="utf-8")
        if gpu_count is not None:
            body["gpu_count"] = gpu_count
        if gpu_model:
            body["gpu_model"] = gpu_model
        if environment:
            body["environment"] = environment
        if target_node:
            body["target_node"] = target_node
        return self.request("POST", "/api/v1/hub/placement/preview", body=body)

    def submit(self, node_id: str, project_dir: str, config_file: str, *, version: str = "v1") -> dict:
        from rexp.server.lab_client import pack_project_sources

        payload = pack_project_sources(project_dir, config_file, version=version)
        if not node_id or node_id == "auto":
            return self.request("POST", "/api/v1/hub/submit", body=payload)
        return self.request("POST", f"/api/v1/hub/nodes/{node_id}/submit", body=payload)

    def set_priority(self, node_id: str, run_id: str, priority: int) -> dict:
        return self.request(
            "POST",
            f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/actions/priority",
            body={"priority": priority},
        )

    def priority_plan(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/priority-plan")

    def expedite(self, node_id: str, run_id: str, confirmation: dict) -> dict:
        return self.request(
            "POST",
            f"/api/v1/hub/nodes/{node_id}/runs/{run_id}/actions/expedite",
            body={"confirmation": confirmation},
        )

    def scheduler(self, node_id: str, action: str | None = None, *, confirm_node_id: str | None = None) -> dict:
        if not action:
            return self.request("GET", f"/api/v1/hub/nodes/{node_id}/scheduler")
        body: dict = {"action": action}
        if confirm_node_id:
            body["confirmNodeId"] = confirm_node_id
        return self.request("POST", f"/api/v1/hub/nodes/{node_id}/scheduler", body=body)

    # ---------------- Unified Open Micro-Kernel API helpers ----------------
    def monitor_snapshot(self) -> dict:
        return self.request("GET", "/api/plugins/monitor/snapshot")

    def monitor_status(self) -> dict:
        return self.request("GET", "/api/plugins/monitor/status")

    def node_health_report(self, node_id: str) -> dict:
        return self.request("GET", f"/api/plugins/health/report/{node_id}")

    def node_health_check(self, node_id: str) -> dict:
        return self.request("POST", f"/api/plugins/health/check/{node_id}", body={})

    def slurm_status(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/status")

    def slurm_nodes(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/nodes")

    def slurm_capabilities(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/capabilities")

    def slurm_jobs(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/list")

    def slurm_history(self, *, limit: int = 50) -> dict:
        return self.request("GET", "/api/plugins/jobs/history", query={"limit": limit})

    def slurm_submit(self, spec: dict) -> dict:
        return self.request("POST", "/api/plugins/jobs/submit", body=spec)

    def slurm_interactive(self, spec: dict) -> dict:
        return self.request("POST", "/api/plugins/jobs/interactive", body=spec)

    def slurm_cancel(self, job_id: str) -> dict:
        return self.request("POST", f"/api/plugins/jobs/{job_id}/cancel", body={})

    def slurm_drain_gpu(self, node: str, gpu_index: int, reason: str, *, kind: str = "manual") -> dict:
        return self.request(
            "POST",
            f"/api/plugins/jobs/nodes/{node}/gpus/{gpu_index}/drain",
            body={"reason": reason, "kind": kind},
        )

    def slurm_resume_gpu(self, node: str, gpu_index: int, *, force: bool = False) -> dict:
        return self.request(
            "POST",
            f"/api/plugins/jobs/nodes/{node}/gpus/{gpu_index}/resume",
            body={"force": bool(force)},
        )

    def slurm_report_job(
        self,
        job_id: str,
        *,
        progress: float | None = None,
        stage: str | None = None,
        message: str | None = None,
        metrics: dict | None = None,
    ) -> dict:
        body: dict = {}
        if progress is not None:
            body["progress"] = progress
        if stage is not None:
            body["stage"] = stage
        if message is not None:
            body["message"] = message
        if metrics is not None:
            body["metrics"] = metrics
        return self.request("POST", f"/api/plugins/jobs/{job_id}/report", body=body)

    def cloud_providers(self) -> dict:
        return self.request("GET", "/api/plugins/cloud/providers")

    def cloud_instances(self) -> dict:
        return self.request("GET", "/api/plugins/cloud/instances")

    def cloud_wallet(self, provider: str) -> dict:
        return self.request("GET", f"/api/plugins/cloud/{provider}/wallet")

    def cloud_ssh(self, provider: str, instance_id: str, *, cluster_id: str | None = None) -> dict:
        query = {"clusterId": cluster_id} if cluster_id else None
        return self.request("GET", f"/api/plugins/cloud/{provider}/instances/{instance_id}/ssh", query=query)
