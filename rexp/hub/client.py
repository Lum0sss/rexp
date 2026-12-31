"""Remote HTTP client and local session config for talking to a Central Hub."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import ssl
import tempfile
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener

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
    serialized = json.dumps(data, ensure_ascii=False, indent=2)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            tf.write(serialized)
            tf.flush()
            try:
                os.fsync(tf.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
        tmp_path = None
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return path


def _should_bypass_proxy(url: str) -> bool:
    try:
        host = (urlsplit(url).hostname or "").strip().lower()
    except ValueError:
        return False
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)
    except ValueError:
        return False


def _seg(value: object) -> str:
    return quote(str(value), safe="")


class HubClientError(RuntimeError):
    def __init__(self, status: int, message: str, *, code: str | None = None):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status
        self.message = message
        self.code = code


class HubClient:
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        verify_tls: bool | None = None,
        ca_cert: str | None = None,
        timeout: float = 20.0,
        extra_headers: dict[str, str] | None = None,
    ):
        cfg = load_hub_client_config()
        cfg_url = str(cfg.get("url") or "").rstrip("/")
        resolved_url = base_url or os.environ.get("REXP_HUB_URL") or cfg_url
        if not resolved_url:
            raise ValueError("Hub URL is not configured. Run `rexp hub login --url http://<hub>:8800 ...` first.")
        self.base_url = str(resolved_url).rstrip("/")
        same_as_saved = bool(cfg_url) and (self.base_url == cfg_url)

        if token is not None:
            self.token = token
        elif os.environ.get("REXP_HUB_TOKEN"):
            self.token = os.environ.get("REXP_HUB_TOKEN", "")
        elif os.environ.get("REXP_API_KEY"):
            self.token = os.environ.get("REXP_API_KEY", "")
        elif same_as_saved:
            self.token = str(cfg.get("token") or "")
        else:
            # Never leak saved token to an explicitly different Hub URL
            self.token = ""

        if verify_tls is not None:
            self.verify_tls = bool(verify_tls)
        elif same_as_saved:
            self.verify_tls = bool(cfg.get("verify_tls", True))
        else:
            # Never leak verify_tls=False across different Hub URLs
            self.verify_tls = True

        self.ca_cert = str(Path(str(ca_cert).strip()).expanduser()) if ca_cert and str(ca_cert).strip() else None
        self.timeout = float(timeout)
        self.extra_headers = {str(k): str(v) for k, v in (extra_headers or {}).items()}

    def _build_opener(self, url: str):
        handlers: list[object] = []
        if _should_bypass_proxy(url):
            handlers.append(ProxyHandler({}))
        if url.lower().startswith("https://"):
            if not self.verify_tls:
                ctx = ssl._create_unverified_context()
                handlers.append(HTTPSHandler(context=ctx))
            elif self.ca_cert:
                ctx = ssl.create_default_context(cafile=str(Path(self.ca_cert).expanduser()))
                handlers.append(HTTPSHandler(context=ctx))
        return build_opener(*handlers)

    def request(
        self,
        method: str,
        path: str,
        *,
        query: dict | None = None,
        body: dict | None = None,
        auth: bool = True,
        timeout: float | None = None,
    ) -> dict:
        url = f"{self.base_url}{path}"
        if query:
            filtered = {k: str(v) for k, v in query.items() if v is not None}
            if filtered:
                url = f"{url}?{urlencode(filtered)}"
        headers = dict(self.extra_headers)
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        m_upper = method.upper()
        data = None
        if m_upper == "POST" or (m_upper in ("PUT", "PATCH", "DELETE") and body is not None):
            headers["Content-Type"] = "application/json; charset=utf-8"
            data = json.dumps(
                body if body is not None else {},
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        req = Request(url, data=data, headers=headers, method=m_upper)
        eff_timeout = self.timeout if timeout is None else float(timeout)
        try:
            opener = self._build_opener(url)
            with opener.open(req, timeout=eff_timeout) as resp:
                raw = resp.read()
                if resp.status in (202, 204) and not raw.strip():
                    return {"ok": True, "status": resp.status}
                if not raw.strip():
                    return {"ok": True, "status": resp.status}
                return json.loads(raw.decode("utf-8"))
        except HTTPError as exc:
            message = f"Hub returned HTTP {exc.code}"
            err_code: str | None = None
            try:
                err = json.loads(exc.read().decode("utf-8"))
                if isinstance(err, dict):
                    if err.get("error"):
                        message = str(err["error"])
                    err_detail = err.get("errorDetail")
                    raw_code = (
                        err_detail.get("code")
                        if isinstance(err_detail, dict) and err_detail.get("code")
                        else err.get("code")
                    )
                    if raw_code:
                        err_code = str(raw_code)
            except Exception:
                pass
            raise HubClientError(exc.code, message, code=err_code) from exc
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

    def _prefer_unified_api(self) -> bool:
        if self.token.startswith("rexp_"):
            return True
        for key in self.extra_headers:
            low = key.strip().lower()
            if low.startswith("x-forwarded-") or low.startswith("x-auth-request-") or low == "remote-user":
                return True
        return False

    def me(self) -> dict:
        if self._prefer_unified_api():
            try:
                res = self.request("GET", "/api/me")
                if isinstance(res, dict) and res.get("user") is None and self.token:
                    raise HubClientError(401, "Invalid or expired API key", code="UNAUTHORIZED")
                return res
            except HubClientError as exc:
                if exc.status != 404:
                    raise
                return self.request("GET", "/api/v1/hub/auth/me")
        try:
            return self.request("GET", "/api/v1/hub/auth/me")
        except HubClientError as orig_exc:
            # Never swallow a 401 for a presented legacy session/MCP token into `/api/me`
            # (which returns 200 on a `no-auth` Hub). Only fall back to `/api/me` when the
            # legacy endpoint is unmounted (404), or when completely unauthenticated (`not self.token`).
            if orig_exc.status == 404 or (orig_exc.status == 401 and not self.token):
                try:
                    res = self.request("GET", "/api/me")
                except HubClientError:
                    raise orig_exc
                if isinstance(res, dict) and res.get("user") is not None:
                    return res
            raise orig_exc

    def overview(self, *, include_resources: bool = True) -> dict:
        if self._prefer_unified_api():
            try:
                return self.request("GET", "/api/plugins/monitor/snapshot")
            except HubClientError as exc:
                if exc.status != 404:
                    raise
                return self.request("GET", "/api/v1/hub/overview", query={"resources": "1" if include_resources else "0"})
        try:
            return self.request("GET", "/api/v1/hub/overview", query={"resources": "1" if include_resources else "0"})
        except HubClientError as orig_exc:
            if orig_exc.status == 404 or (orig_exc.status == 401 and not self.token):
                try:
                    return self.request("GET", "/api/plugins/monitor/snapshot")
                except HubClientError:
                    raise orig_exc
            raise orig_exc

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
        server_uid: int | None = None,
    ) -> dict:
        body: dict = {"username": username, "password": password, "role": role}
        if server_username:
            body["server_username"] = server_username
        if server_uid is not None:
            body["server_uid"] = int(server_uid)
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
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/runs", query=query)

    def node_queue(self, node_id: str, *, page: int = 1, page_size: int = 30, mine: bool = False) -> dict:
        query: dict = {"page": page, "page_size": page_size}
        if mine:
            query["mine"] = "1"
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/queue", query=query)

    def node_resources(self, node_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/resources")

    def node_assets(self, node_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/assets")

    def node_run(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}")

    def node_logs(self, node_id: str, run_id: str, *, lines: int = 100) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/logs", query={"lines": lines})

    def node_run_results(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/results")

    def node_read_file(self, node_id: str, run_id: str, rel_path: str, *, max_bytes: int = 262144) -> dict:
        return self.request(
            "GET",
            f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/file",
            query={"path": rel_path, "max_bytes": max_bytes},
        )

    def node_evaluate(self, node_id: str, run_id: str, *, script: str | None = None) -> dict:
        body = {"script": script} if script else {}
        return self.request("POST", f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/actions/evaluate", body=body)

    def node_analyze(self, node_id: str, run_id: str, *, script: str | None = None) -> dict:
        body = {"script": script} if script else {}
        return self.request("POST", f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/actions/analyze", body=body)

    def cluster_tune(self, *, owner: str = "", mine: bool = False) -> dict:
        query: dict = {}
        if owner:
            query["owner"] = owner
        if mine:
            query["mine"] = "1"
        return self.request("GET", "/api/v1/hub/tune", query=query)

    def node_tune_list(self, node_id: str, *, mine: bool = False) -> dict:
        query = {"mine": "1"} if mine else {}
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/tune", query=query)

    def node_tune_summary(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/tune/{_seg(run_id)}")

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
            f"/api/v1/hub/nodes/{_seg(node_id)}/tune/{_seg(run_id)}/trials",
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
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/tune/{_seg(run_id)}/charts", query={"metric": metric})

    def node_tune_trial(self, node_id: str, run_id: str, trial_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/tune/{_seg(run_id)}/trial/{_seg(trial_id)}")

    def node_tune_policy(self, node_id: str, run_id: str, yield_to_normal: bool) -> dict:
        return self.request(
            "POST",
            f"/api/v1/hub/nodes/{_seg(node_id)}/tune/{_seg(run_id)}/policy",
            body={"yield_to_normal": bool(yield_to_normal)},
        )

    def node_run_action(self, node_id: str, run_id: str, action: str, *, confirm: bool = False) -> dict:
        body = {"confirmRunId": run_id} if (action in ("cancel", "clean") and confirm) else {}
        return self.request(
            "POST",
            f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/actions/{_seg(action)}",
            body=body,
        )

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
        submit_timeout = max(self.timeout, 120.0)
        if not node_id or node_id == "auto":
            return self.request("POST", "/api/v1/hub/submit", body=payload, timeout=submit_timeout)
        return self.request("POST", f"/api/v1/hub/nodes/{_seg(node_id)}/submit", body=payload, timeout=submit_timeout)

    def set_priority(self, node_id: str, run_id: str, priority: int) -> dict:
        return self.request(
            "POST",
            f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/actions/priority",
            body={"priority": priority},
        )

    def priority_plan(self, node_id: str, run_id: str) -> dict:
        return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/priority-plan")

    def expedite(self, node_id: str, run_id: str, confirmation: dict) -> dict:
        return self.request(
            "POST",
            f"/api/v1/hub/nodes/{_seg(node_id)}/runs/{_seg(run_id)}/actions/expedite",
            body={"confirmation": confirmation},
        )

    def scheduler(self, node_id: str, action: str | None = None, *, confirm_node_id: str | None = None) -> dict:
        if not action:
            return self.request("GET", f"/api/v1/hub/nodes/{_seg(node_id)}/scheduler")
        body: dict = {"action": action}
        if confirm_node_id:
            body["confirmNodeId"] = confirm_node_id
        return self.request("POST", f"/api/v1/hub/nodes/{_seg(node_id)}/scheduler", body=body)

    # ---------------- Unified Open Micro-Kernel API helpers ----------------
    def monitor_snapshot(self, *, min_free_vram_gb: float | None = None) -> dict:
        query = {"min_free_vram_gb": min_free_vram_gb} if min_free_vram_gb is not None else None
        return self.request("GET", "/api/plugins/monitor/snapshot", query=query)

    def monitor_status(self) -> dict:
        return self.request("GET", "/api/plugins/monitor/status")

    def node_health_report(self, node_id: str) -> dict:
        return self.request("GET", f"/api/plugins/health/report/{_seg(node_id)}")

    def node_health_check(self, node_id: str) -> dict:
        return self.request(
            "POST",
            f"/api/plugins/health/check/{_seg(node_id)}",
            body={},
            timeout=max(self.timeout, 60.0),
        )

    def slurm_status(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/status")

    def slurm_nodes(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/nodes")

    def slurm_capabilities(
        self,
        *,
        min_free_vram_gb: float | None = None,
        include_env: bool = False,
    ) -> dict:
        query: dict[str, object] = {}
        if min_free_vram_gb is not None:
            query["min_free_vram_gb"] = min_free_vram_gb
        if include_env:
            query["includeEnv"] = "1"
        return self.request("GET", "/api/plugins/jobs/capabilities", query=query or None)

    def slurm_jobs(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/list")

    def slurm_history(self, *, limit: int = 50) -> dict:
        return self.request("GET", "/api/plugins/jobs/history", query={"limit": limit})

    def slurm_job_logs(self, job_id: str, *, lines: int = 200, stream: str = "stdout") -> dict:
        return self.request(
            "GET",
            f"/api/plugins/jobs/{_seg(job_id)}/logs",
            query={"lines": lines, "stream": stream},
        )

    def slurm_submit(
        self,
        spec: dict,
        *,
        stage_id: str | None = None,
        stage_target_dir: str | None = None,
        inline_files: list[dict] | None = None,
        candidate_nodes: list[str] | None = None,
        project: str | None = None,
        container_image: str | None = None,
        container_mounts: list[str] | None = None,
        container_workdir: str | None = None,
        container_writable: bool | None = None,
        container_remap_root: bool | None = None,
        container_name: str | None = None,
        container_save: str | None = None,
        container_mount_home: bool | None = None,
    ) -> dict:
        body = dict(spec)
        if stage_id is not None:
            body["stageId"] = stage_id
        if stage_target_dir is not None:
            body["stageTargetDir"] = stage_target_dir
        if inline_files is not None:
            body["inlineFiles"] = list(inline_files)
        if candidate_nodes is not None:
            body["candidateNodes"] = list(candidate_nodes)
        if project is not None:
            body["project"] = project
        if container_image is not None:
            body["containerImage"] = container_image
        if container_mounts is not None:
            body["containerMounts"] = list(container_mounts)
        if container_workdir is not None:
            body["containerWorkdir"] = container_workdir
        if container_writable is not None:
            body["containerWritable"] = bool(container_writable)
        if container_remap_root is not None:
            body["containerRemapRoot"] = bool(container_remap_root)
        if container_name is not None:
            body["containerName"] = container_name
        if container_save is not None:
            body["containerSave"] = container_save
        if container_mount_home is not None:
            body["containerMountHome"] = bool(container_mount_home)
        return self.request("POST", "/api/plugins/jobs/submit", body=body)

    def slurm_submit_job(
        self,
        name: str,
        command: str | None = None,
        *,
        job_kind: str = "command",
        partition: str | None = None,
        nodelist: list[str] | None = None,
        candidate_nodes: list[str] | None = None,
        exclude_nodes: list[str] | None = None,
        gpu_type: str | None = None,
        gpu_count: int = 0,
        features: list[str] | None = None,
        exclude_features: list[str] | None = None,
        cpus: int = 2,
        mem_mb: int = 4096,
        time_limit: str | None = None,
        enforce_nvlink: bool = False,
        workdir: str | None = None,
        signal_before_end: str | None = None,
        extra_env: dict[str, str] | None = None,
        stage_id: str | None = None,
        stage_target_dir: str | None = None,
        inline_files: list[dict] | None = None,
        project: str | None = None,
        container_image: str | None = None,
        container_mounts: list[str] | None = None,
        container_workdir: str | None = None,
        container_writable: bool | None = None,
        container_remap_root: bool | None = None,
        container_name: str | None = None,
        container_save: str | None = None,
        container_mount_home: bool | None = None,
    ) -> dict:
        spec: dict = {
            "job_kind": job_kind,
            "name": name,
            "partition": partition,
            "nodelist": list(nodelist or []),
            "exclude_nodes": list(exclude_nodes or []),
            "gpu_type": gpu_type,
            "gpu_count": int(gpu_count),
            "features": list(features or []),
            "exclude_features": list(exclude_features or []),
            "cpus": int(cpus),
            "mem_mb": int(mem_mb),
            "time_limit": time_limit,
            "enforce_nvlink": bool(enforce_nvlink),
            "workdir": workdir,
            "signal_before_end": signal_before_end,
            "extra_env": dict(extra_env or {}),
        }
        if command is not None:
            spec["command"] = command
        if candidate_nodes is not None:
            spec["candidateNodes"] = list(candidate_nodes)
        if project is not None:
            spec["project"] = project
        if stage_id is not None:
            spec["stageId"] = stage_id
        if stage_target_dir is not None:
            spec["stageTargetDir"] = stage_target_dir
        if inline_files is not None:
            spec["inlineFiles"] = list(inline_files)
        if container_image is not None:
            spec["containerImage"] = container_image
        if container_mounts is not None:
            spec["containerMounts"] = list(container_mounts)
        if container_workdir is not None:
            spec["containerWorkdir"] = container_workdir
        if container_writable is not None:
            spec["containerWritable"] = bool(container_writable)
        if container_remap_root is not None:
            spec["containerRemapRoot"] = bool(container_remap_root)
        if container_name is not None:
            spec["containerName"] = container_name
        if container_save is not None:
            spec["containerSave"] = container_save
        if container_mount_home is not None:
            spec["containerMountHome"] = bool(container_mount_home)
        if job_kind == "interactive":
            return self.slurm_interactive(spec)
        return self.slurm_submit(spec)

    submit_slurm_job = slurm_submit_job

    def slurm_containers(self, *, refresh: bool = False) -> dict:
        query = {"refresh": "1"} if refresh else None
        return self.request("GET", "/api/plugins/jobs/containers", query=query)

    list_slurm_containers = slurm_containers

    def slurm_import_container_image(
        self,
        image: str,
        *,
        name: str | None = None,
        target_dir: str | None = None,
        node: str | None = None,
        partition: str | None = None,
    ) -> dict:
        body: dict[str, object] = {"image": image}
        if name is not None:
            body["name"] = name
        if target_dir is not None:
            body["targetDir"] = target_dir
        if node is not None:
            body["node"] = node
        if partition is not None:
            body["partition"] = partition
        return self.request("POST", "/api/plugins/jobs/containers/import", body=body)

    import_slurm_container_image = slurm_import_container_image

    def slurm_delete_container_image(self, path: str) -> dict:
        return self.request("DELETE", "/api/plugins/jobs/containers/images", query={"path": path})

    def slurm_stage_exists(self, stage_id: str) -> bool:
        """Issue `HEAD /api/plugins/jobs/stages/<stage_id>` returning True (200) or False (404)."""
        url = f"{self.base_url}/api/plugins/jobs/stages/{_seg(stage_id)}"
        headers = dict(self.extra_headers)
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = Request(url, headers=headers, method="HEAD")
        try:
            opener = self._build_opener(url)
            with opener.open(req, timeout=self.timeout) as resp:
                return 200 <= int(resp.status) < 300
        except HTTPError as exc:
            if exc.code == 404:
                return False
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

    def slurm_get_stage(self, stage_id: str) -> dict | None:
        """Fetch stage metadata via `GET /api/plugins/jobs/stages/<stage_id>`, returning None on 404."""
        try:
            return self.request("GET", f"/api/plugins/jobs/stages/{_seg(stage_id)}")
        except HubClientError as exc:
            if exc.status == 404:
                return None
            raise

    def slurm_stage_files(
        self,
        files: list[dict],
        *,
        label: str | None = None,
        ttl_seconds: int | None = None,
    ) -> dict:
        body: dict = {"files": list(files)}
        if label is not None:
            body["label"] = str(label)
        if ttl_seconds is not None:
            body["ttlSeconds"] = int(ttl_seconds)
        return self.request(
            "POST",
            "/api/plugins/jobs/stage",
            body=body,
            timeout=max(self.timeout, 120.0),
        )

    def slurm_stage_archive(
        self,
        archive_bytes_or_path: bytes | Path | str,
        *,
        label: str | None = None,
        sha256: str | None = None,
        ttl_seconds: int | None = None,
        check_exists_first: bool = True,
    ) -> dict:
        """Upload a `.tar.gz` archive to Hub with optional zero-byte SHA-256 pre-check deduplication."""
        raw_bytes: bytes | None = None
        archive_path: Path | None = None
        if isinstance(archive_bytes_or_path, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(archive_bytes_or_path)
            content_length = len(raw_bytes)
            computed_sha = sha256.strip().lower() if sha256 else hashlib.sha256(raw_bytes).hexdigest()
        else:
            archive_path = Path(archive_bytes_or_path).expanduser()
            content_length = int(archive_path.stat().st_size)
            if sha256:
                computed_sha = sha256.strip().lower()
            else:
                hasher = hashlib.sha256()
                with open(archive_path, "rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        hasher.update(chunk)
                computed_sha = hasher.hexdigest()

        if check_exists_first:
            existing = self.slurm_get_stage(computed_sha)
            if isinstance(existing, dict) and existing.get("exists", True):
                stage_obj = existing.get("stage") if isinstance(existing.get("stage"), dict) else existing
                return {"ok": True, **stage_obj, "deduplicated": True}

        url = f"{self.base_url}/api/plugins/jobs/stage"
        headers = dict(self.extra_headers)
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        headers["Content-Type"] = "application/gzip"
        headers["Content-Length"] = str(content_length)
        headers["X-REXP-Stage-Sha256"] = computed_sha
        if label is not None and str(label).strip():
            clean_lbl = str(label).replace("\r", "").replace("\n", "").strip()
            if clean_lbl:
                headers["X-REXP-Stage-Label"] = clean_lbl if clean_lbl.isascii() else quote(clean_lbl, safe=" -_.~")
        if ttl_seconds is not None:
            headers["X-REXP-Stage-TTL"] = str(int(ttl_seconds))

        eff_timeout = max(self.timeout, 300.0)
        try:
            opener = self._build_opener(url)
            if raw_bytes is not None:
                req = Request(url, data=raw_bytes, headers=headers, method="POST")
                with opener.open(req, timeout=eff_timeout) as resp:
                    resp_raw = resp.read()
                    return json.loads(resp_raw.decode("utf-8")) if resp_raw.strip() else {"ok": True, "status": resp.status}
            assert archive_path is not None
            with open(archive_path, "rb") as fh:
                req = Request(url, data=fh, headers=headers, method="POST")
                with opener.open(req, timeout=eff_timeout) as resp:
                    resp_raw = resp.read()
                    return json.loads(resp_raw.decode("utf-8")) if resp_raw.strip() else {"ok": True, "status": resp.status}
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

    def slurm_stage_path(
        self,
        local_path: str | Path,
        *,
        label: str | None = None,
        excludes: Sequence[str] | None = None,
        respect_gitignore: bool = True,
        ttl_seconds: int | None = None,
    ) -> dict:
        """Deterministically pack a local file or directory and stage it on Central Hub (0-byte skip on dedup)."""
        from rexp.hub.job_staging import DEFAULT_STAGE_EXCLUDES, pack_local_path_to_tar_gz

        eff_excludes = tuple(excludes) if excludes is not None else DEFAULT_STAGE_EXCLUDES
        archive_bytes, _manifest = pack_local_path_to_tar_gz(
            Path(local_path).expanduser(),
            excludes=eff_excludes,
            respect_gitignore=respect_gitignore,
        )
        sha = hashlib.sha256(archive_bytes).hexdigest()
        return self.slurm_stage_archive(
            archive_bytes,
            label=label,
            sha256=sha,
            ttl_seconds=ttl_seconds,
            check_exists_first=True,
        )

    def slurm_list_stages(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/stages")

    def slurm_delete_stage(self, stage_id: str) -> dict:
        return self.request("DELETE", f"/api/plugins/jobs/stages/{_seg(stage_id)}")

    def slurm_interactive(self, spec: dict) -> dict:
        return self.request("POST", "/api/plugins/jobs/interactive", body=spec)

    def slurm_cancel(self, job_id: str, *, only_if_own_pending: bool = False) -> dict:
        if not isinstance(only_if_own_pending, bool):
            raise ValueError("only_if_own_pending must be a boolean")
        body: dict = {"onlyIfOwnPending": True} if only_if_own_pending else {}
        return self.request("POST", f"/api/plugins/jobs/{_seg(job_id)}/cancel", body=body)

    def slurm_update_job(
        self,
        job_id: str,
        *,
        nodelist: list[str] | None = None,
        candidate_nodes: list[str] | None = None,
        exclude_nodes: list[str] | None = None,
        partition: str | None = None,
        time_limit: str | None = None,
        comment: str | None = None,
    ) -> dict:
        body: dict = {}
        if nodelist is not None:
            body["nodelist"] = list(nodelist)
        if candidate_nodes is not None:
            body["candidateNodes"] = list(candidate_nodes)
        if exclude_nodes is not None:
            body["excludeNodes"] = list(exclude_nodes)
        if partition is not None:
            body["partition"] = partition
        if time_limit is not None:
            body["timeLimit"] = time_limit
        if comment is not None:
            body["comment"] = str(comment)
        return self.request("PATCH", f"/api/plugins/jobs/{_seg(job_id)}", body=body)

    def slurm_wait_jobs(
        self,
        job_ids: list[str],
        *,
        timeout_seconds: float = 60.0,
        poll_interval_seconds: float = 2.0,
        mode: str = "any",
    ) -> dict:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or not (1.0 <= float(timeout_seconds) <= 300.0)
        ):
            raise ValueError("timeout_seconds must be a finite number between 1 and 300")
        if (
            isinstance(poll_interval_seconds, bool)
            or not isinstance(poll_interval_seconds, (int, float))
            or not math.isfinite(float(poll_interval_seconds))
            or not (0.5 <= float(poll_interval_seconds) <= 10.0)
        ):
            raise ValueError("poll_interval_seconds must be a finite number between 0.5 and 10")
        clean_mode = str(mode or "").strip().lower()
        if clean_mode not in ("any", "all"):
            raise ValueError("mode must be 'any' or 'all'")
        timeout_val = float(timeout_seconds)
        poll_val = float(poll_interval_seconds)
        eff_timeout = max(self.timeout, timeout_val + 15.0)
        return self.request(
            "POST",
            "/api/plugins/jobs/wait",
            body={
                "jobIds": [str(jid) for jid in job_ids],
                "timeoutSeconds": timeout_val,
                "pollIntervalSeconds": poll_val,
                "mode": clean_mode,
            },
            timeout=eff_timeout,
        )

    def slurm_list_reservations(self) -> dict:
        return self.request("GET", "/api/plugins/jobs/reservations")

    def slurm_reserve_node(self, node: str, project: str, *, note: str | None = None) -> dict:
        body: dict = {"project": project}
        if note is not None:
            body["note"] = note
        return self.request("PUT", f"/api/plugins/jobs/reservations/{_seg(node)}", body=body)

    def slurm_release_reservation(self, node: str) -> dict:
        return self.request("DELETE", f"/api/plugins/jobs/reservations/{_seg(node)}")

    def slurm_drain_gpu(
        self,
        node: str,
        gpu_index: int,
        reason: str,
        *,
        kind: str = "manual",
        index_space: str = "physical",
    ) -> dict:
        return self.request(
            "POST",
            f"/api/plugins/jobs/nodes/{_seg(node)}/gpus/{_seg(gpu_index)}/drain",
            body={"reason": reason, "kind": kind, "indexSpace": index_space},
        )

    def slurm_resume_gpu(
        self,
        node: str,
        gpu_index: int,
        *,
        force: bool = False,
        index_space: str = "physical",
    ) -> dict:
        return self.request(
            "POST",
            f"/api/plugins/jobs/nodes/{_seg(node)}/gpus/{_seg(gpu_index)}/resume",
            body={"force": bool(force), "indexSpace": index_space},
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
        return self.request("POST", f"/api/plugins/jobs/{_seg(job_id)}/report", body=body)

    def cloud_providers(self) -> dict:
        return self.request("GET", "/api/plugins/cloud/providers")

    def cloud_instances(self) -> dict:
        return self.request("GET", "/api/plugins/cloud/instances")

    def cloud_wallet(self, provider: str) -> dict:
        return self.request("GET", f"/api/plugins/cloud/{_seg(provider)}/wallet")

    def cloud_ssh(self, provider: str, instance_id: str, *, cluster_id: str | None = None) -> dict:
        query = {"clusterId": cluster_id} if cluster_id else None
        return self.request(
            "GET",
            f"/api/plugins/cloud/{_seg(provider)}/instances/{_seg(instance_id)}/ssh",
            query=query,
        )

    def zone_storage(
        self,
        *,
        zone: str | None = None,
        refresh: bool = False,
        subpath: str | None = None,
    ) -> dict:
        query: dict = {}
        if zone is not None and str(zone).strip() != "":
            query["zone"] = str(zone).strip()
        if refresh:
            query["refresh"] = "1"
        if subpath is not None and str(subpath) != "":
            query["subpath"] = str(subpath)
        return self.request("GET", "/api/plugins/zones/storage", query=query or None)

    def zone_storage_update(
        self,
        zone: str,
        mount_path: str,
        *,
        probe_node: str | None = None,
        note: str | None = None,
    ) -> dict:
        body: dict = {"mountPath": mount_path, "probeNode": probe_node, "note": note}
        return self.request("PUT", f"/api/plugins/zones/storage/{quote(zone, safe='')}", body=body)

    def zone_storage_reset(self, zone: str) -> dict:
        return self.request("DELETE", f"/api/plugins/zones/storage/{quote(zone, safe='')}")

    # ---------------- Event-Driven Preemption API helpers ----------------
    def preemption_status(self) -> dict:
        return self.request("GET", "/api/preemption/status")

    def preemption_submit_borrow(
        self,
        name: str,
        command: str,
        *,
        node: str | None = None,
        gpu_index: int | None = None,
        workdir: str | None = None,
        auto_requeue: bool = True,
        env: dict[str, str] | None = None,
    ) -> dict:
        body: dict = {
            "name": name,
            "command": command,
            "autoRequeue": bool(auto_requeue),
            "env": dict(env or {}),
        }
        if node is not None:
            body["node"] = node
        if gpu_index is not None:
            body["gpuIndex"] = int(gpu_index)
        if workdir is not None:
            body["workdir"] = workdir
        return self.request("POST", "/api/preemption/borrow", body=body)

    def preemption_cancel_borrow(self, borrow_id: str, *, node: str | None = None) -> dict:
        body = {"node": node} if node else {}
        return self.request("POST", f"/api/preemption/borrow/{_seg(borrow_id)}/cancel", body=body)

    # ---------------- SCNet HPC / efile API helpers ----------------
    def scnet_hpc_clusters(self, *, cluster_id: str | None = None) -> dict:
        query = {"clusterId": str(cluster_id).strip()} if cluster_id else None
        return self.request("GET", "/api/plugins/cloud/scnet/hpc/clusters", query=query)

    def scnet_hpc_queues(
        self,
        *,
        cluster_id: str | None = None,
        job_manager_id: str | None = None,
    ) -> dict:
        query: dict = {}
        if cluster_id:
            query["clusterId"] = str(cluster_id).strip()
        if job_manager_id:
            query["jobManagerId"] = str(job_manager_id).strip()
        return self.request("GET", "/api/plugins/cloud/scnet/hpc/queues", query=query or None)

    def scnet_hpc_jobs(
        self,
        *,
        cluster_id: str | None = None,
        job_manager_id: str | None = None,
        limit: int | None = 50,
        job_id: str | None = None,
        state: str | None = None,
    ) -> dict:
        query: dict = {}
        if cluster_id:
            query["clusterId"] = str(cluster_id).strip()
        if job_manager_id:
            query["jobManagerId"] = str(job_manager_id).strip()
        if limit is not None:
            query["limit"] = int(limit)
        if job_id:
            query["jobId"] = str(job_id).strip()
        if state:
            query["state"] = str(state).strip()
        return self.request("GET", "/api/plugins/cloud/scnet/hpc/jobs", query=query or None)

    def scnet_hpc_submit(
        self,
        cluster_id: str,
        queue: str,
        cmd: str,
        work_dir: str,
        *,
        job_name: str | None = None,
        job_manager_id: str | None = None,
        nnodes: int = 1,
        ppn: int | None = None,
        dcu: int = 1,
        wall_time: str | None = None,
        accelerator_type: str | None = None,
        allow_low_ppn: bool = False,
    ) -> dict:
        body: dict = {
            "clusterId": cluster_id,
            "queue": queue,
            "cmd": cmd,
            "workDir": work_dir,
            "nnodes": int(nnodes),
            "dcu": int(dcu),
            "allowLowPpn": bool(allow_low_ppn),
        }
        if job_name is not None:
            body["jobName"] = job_name
        if job_manager_id is not None:
            body["jobManagerId"] = job_manager_id
        if ppn is not None:
            body["ppn"] = int(ppn)
        if wall_time is not None:
            body["wallTime"] = wall_time
        if accelerator_type is not None:
            body["acceleratorType"] = accelerator_type
        return self.request("POST", "/api/plugins/cloud/scnet/hpc/jobs/submit", body=body)

    def scnet_hpc_cancel(
        self,
        cluster_id: str,
        job_id: str,
        *,
        confirm: bool = False,
        job_manager_id: str | None = None,
    ) -> dict:
        body: dict = {
            "clusterId": cluster_id,
            "confirm": confirm is True,
        }
        if job_manager_id is not None:
            body["jobManagerId"] = job_manager_id
        return self.request("POST", f"/api/plugins/cloud/scnet/hpc/jobs/{_seg(job_id)}/cancel", body=body)

    def scnet_efile_ls(
        self,
        cluster_id: str,
        *,
        path: str | None = None,
        start: int | None = None,
        limit: int | None = None,
    ) -> dict:
        query: dict = {"clusterId": str(cluster_id).strip()}
        if path:
            query["path"] = str(path).strip()
        if start is not None:
            query["start"] = int(start)
        if limit is not None:
            query["limit"] = int(limit)
        return self.request("GET", "/api/plugins/cloud/scnet/efile/ls", query=query)

    # ---------------- Cloud-to-Slurm API helpers ----------------
    def cloud_slurm_attachments(self, *, include_detached: bool = False) -> dict:
        query = {"includeDetached": "1"} if include_detached else None
        return self.request("GET", "/api/plugins/cloud/slurm-attachments", query=query)

    def cloud_slurm_attach(
        self,
        provider: str,
        instance_id: str,
        *,
        node_name: str | None = None,
        partition: str | None = None,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        jump_host: str | None = None,
        ssh_key: str | None = None,
        host: str | None = None,
        port: int | None = None,
        user: str | None = None,
    ) -> dict:
        body: dict = {}
        key_map = (
            ("nodeName", node_name),
            ("partition", partition),
            ("gpuType", gpu_type),
            ("gpuCount", gpu_count),
            ("jumpHost", jump_host),
            ("sshKey", ssh_key),
            ("host", host),
            ("port", port),
            ("user", user),
        )
        for dst_k, val in key_map:
            if val is not None:
                body[dst_k] = val
        return self.request(
            "POST",
            f"/api/plugins/cloud/{_seg(provider)}/instances/{_seg(instance_id)}/slurm-attach",
            body=body,
            timeout=max(self.timeout, 120.0),
        )

    def cloud_slurm_detach(
        self,
        provider: str,
        instance_id: str,
        *,
        confirm: bool = False,
        force: bool = False,
    ) -> dict:
        body: dict = {"confirm": confirm is True}
        if force:
            body["force"] = True
        return self.request(
            "POST",
            f"/api/plugins/cloud/{_seg(provider)}/instances/{_seg(instance_id)}/slurm-detach",
            body=body,
            timeout=max(self.timeout, 60.0),
        )
