"""Remote HTTP client and local session config for talking to a Central Hub."""
from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
import ssl
import tempfile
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
            data = json.dumps(body if body is not None else {}, ensure_ascii=False).encode("utf-8")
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

    def slurm_capabilities(self, *, min_free_vram_gb: float | None = None) -> dict:
        query = {"min_free_vram_gb": min_free_vram_gb} if min_free_vram_gb is not None else None
        return self.request("GET", "/api/plugins/jobs/capabilities", query=query)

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

    def slurm_submit(self, spec: dict) -> dict:
        return self.request("POST", "/api/plugins/jobs/submit", body=spec)

    def slurm_interactive(self, spec: dict) -> dict:
        return self.request("POST", "/api/plugins/jobs/interactive", body=spec)

    def slurm_cancel(self, job_id: str) -> dict:
        return self.request("POST", f"/api/plugins/jobs/{_seg(job_id)}/cancel", body={})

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
