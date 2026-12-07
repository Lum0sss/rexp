"""Business logic for the Central Hub (node onboarding, aggregation, auth, scoped routing)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re

from rexp.hub.node_client import NodeClientError, probe_node, request_node
from rexp.hub.store import HubStore, verify_password

ADMIN_SESSION_TTL_SECONDS = 1800.0   # 30 minutes; never auto-extended by polling
MEMBER_SESSION_TTL_SECONDS = 86400.0  # 24 hours

_MEMBER_ALLOWED_ACTIONS = {"pause", "resume", "cancel", "clean", "retry"}
_ADMIN_ONLY_ACTIONS = {"priority", "expedite"}


class HubError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class HubService:
    def __init__(
        self,
        store: HubStore,
        *,
        admin_ttl_seconds: float = ADMIN_SESSION_TTL_SECONDS,
        member_ttl_seconds: float = MEMBER_SESSION_TTL_SECONDS,
        verify_tls: bool = True,
    ):
        self.store = store
        self.admin_ttl_seconds = float(admin_ttl_seconds)
        self.member_ttl_seconds = float(member_ttl_seconds)
        self.verify_tls = verify_tls

    # ---------------- auth & sessions ----------------------------------
    def login(self, username: str, password: str) -> dict:
        user = self.store.get_user(username, include_hash=True)
        if not user or not user["enabled"] or not verify_password(password, user["password_hash"]):
            raise HubError(401, "Invalid username or password")
        ttl = self.admin_ttl_seconds if user["role"] == "admin" else self.member_ttl_seconds
        session = self.store.create_session(user["username"], user["role"], ttl)
        self.store.record_audit(actor=user["username"], role=user["role"], action="auth.login")
        return session

    def authenticate(self, token: str) -> dict:
        session = self.store.get_session(token)
        if not session:
            raise HubError(401, "Session expired or invalid")
        user = self.store.get_user(session["username"])
        if not user or not user["enabled"]:
            raise HubError(401, "User account is disabled")
        return {
            "username": session["username"],
            "role": session["role"],
            "expires_at": session["expires_at"],
        }

    def logout(self, token: str) -> dict:
        session = self.store.get_session(token)
        self.store.revoke_session(token)
        if session:
            self.store.record_audit(actor=session["username"], role=session["role"], action="auth.logout")
        return {"ok": True}

    @staticmethod
    def _require_admin(session: dict) -> None:
        if session.get("role") != "admin":
            raise HubError(403, "Administrator role is required for this operation")

    # ---------------- users --------------------------------------------
    def create_user(self, session: dict, username: str, password: str, role: str = "member") -> dict:
        self._require_admin(session)
        user = self.store.upsert_user(username, password, role=role)
        self.store.record_audit(
            actor=session["username"],
            role=session["role"],
            action="user.upsert",
            detail={"username": username, "role": role},
        )
        return user

    def list_users(self, session: dict) -> dict:
        self._require_admin(session)
        return {"users": self.store.list_users()}

    # ---------------- nodes & onboarding -------------------------------
    def register_node(
        self,
        session: dict | None,
        *,
        api_url: str,
        token: str,
        node_id: str | None = None,
        description: str = "",
    ) -> dict:
        if session is not None:
            self._require_admin(session)
        if not api_url or not token:
            raise HubError(400, "Both api_url and token are required")
        try:
            info = probe_node(api_url, token, verify_tls=self.verify_tls)
        except NodeClientError as exc:
            raise HubError(exc.status, exc.message) from exc
        resolved_id = node_id or info.get("node_id")
        if not resolved_id or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", resolved_id):
            raise HubError(400, "Invalid node_id")
        record = self.store.upsert_node(
            node_id=resolved_id,
            api_url=api_url,
            node_instance_id=info["node_instance_id"],
            token=token,
            description=description,
            info=info,
        )
        if session is not None:
            self.store.record_audit(
                actor=session["username"],
                role=session["role"],
                action="node.register",
                target_node=resolved_id,
                detail={"api_url": api_url, "node_instance_id": info["node_instance_id"]},
            )
        return record

    def set_node_status(self, session: dict | None, node_id: str, status: str) -> dict:
        if session is not None:
            self._require_admin(session)
        record = self.store.set_node_status(node_id, status)
        if session is not None:
            self.store.record_audit(
                actor=session["username"],
                role=session["role"],
                action="node.status",
                target_node=node_id,
                detail={"status": status},
            )
        return record

    def remove_node(self, session: dict | None, node_id: str) -> dict:
        if session is not None:
            self._require_admin(session)
        self.store.remove_node(node_id)
        if session is not None:
            self.store.record_audit(
                actor=session["username"],
                role=session["role"],
                action="node.remove",
                target_node=node_id,
            )
        return {"removed": node_id}

    def list_nodes(self) -> dict:
        return {"nodes": self.store.list_nodes(include_secret=False)}

    # ---------------- cluster overview ---------------------------------
    def _poll_one_node(self, node: dict, *, actor: str, include_resources: bool) -> dict:
        base = {
            "node_id": node["node_id"],
            "api_url": node["api_url"],
            "node_instance_id": node["node_instance_id"],
            "status": node["status"],
            "description": node["description"],
        }
        if node["status"] == "disabled":
            return {**base, "online": False, "error": "Node is disabled"}
        try:
            info, _ = request_node(
                api_url=node["api_url"],
                token=node["token"],
                method="GET",
                path="/api/v1/info",
                expected_instance_id=node["node_instance_id"],
                actor=actor,
                verify_tls=self.verify_tls,
            )
            status_data, _ = request_node(
                api_url=node["api_url"],
                token=node["token"],
                method="GET",
                path="/api/v1/status",
                expected_instance_id=node["node_instance_id"],
                actor=actor,
                verify_tls=self.verify_tls,
            )
            resources = None
            if include_resources:
                resources, _ = request_node(
                    api_url=node["api_url"],
                    token=node["token"],
                    method="GET",
                    path="/api/v1/resources",
                    expected_instance_id=node["node_instance_id"],
                    actor=actor,
                    verify_tls=self.verify_tls,
                )
            self.store.record_node_health(node["node_id"], info=info)
            return {
                **base,
                "online": True,
                "info": info,
                "scheduler": status_data.get("scheduler"),
                "runs_by_status": status_data.get("runs_by_status"),
                "storage": info.get("storage"),
                "resources": resources,
                "error": None,
            }
        except NodeClientError as exc:
            self.store.record_node_health(node["node_id"], error=exc.message)
            return {**base, "online": False, "error": exc.message}

    def cluster_overview(self, session: dict | None = None, *, include_resources: bool = True) -> dict:
        actor = f"{session['role']}:{session['username']}" if session else "central-hub"
        nodes = self.store.list_nodes(include_secret=True)
        if not nodes:
            return {
                "nodes": [],
                "totals": {"nodes": 0, "online_nodes": 0, "gpus": 0, "busy_gpus": 0, "by_gpu_model": {}},
            }
        with ThreadPoolExecutor(max_workers=min(8, len(nodes))) as pool:
            results = list(pool.map(lambda n: self._poll_one_node(n, actor=actor, include_resources=include_resources), nodes))

        online_count = 0
        total_gpus = 0
        busy_gpus = 0
        by_model: dict[str, dict[str, int]] = {}

        for item in results:
            if not item.get("online"):
                continue
            online_count += 1
            res = item.get("resources") or {}
            gpus = res.get("gpus") or []
            procs = res.get("processes") or []
            busy_indices = {p.get("gpuIndex") for p in procs if isinstance(p.get("gpuIndex"), int)}
            for gpu in gpus:
                total_gpus += 1
                used = gpu.get("usedMemory")
                is_busy = (gpu.get("index") in busy_indices) or (used is not None and used * 1024 >= 512.0)
                if is_busy:
                    busy_gpus += 1
                model_name = gpu.get("name") or "Unknown"
                entry = by_model.setdefault(model_name, {"total": 0, "busy": 0, "free": 0})
                entry["total"] += 1
                if is_busy:
                    entry["busy"] += 1
                else:
                    entry["free"] += 1

        return {
            "nodes": results,
            "totals": {
                "nodes": len(results),
                "online_nodes": online_count,
                "gpus": total_gpus,
                "busy_gpus": busy_gpus,
                "free_gpus": total_gpus - busy_gpus,
                "by_gpu_model": by_model,
            },
        }

    # ---------------- scoped node routing ------------------------------
    def _load_active_node(self, node_id: str, *, allow_maintenance: bool = True) -> dict:
        node = self.store.get_node(node_id, include_secret=True)
        if not node:
            raise HubError(404, f"Node {node_id!r} not found")
        if node["status"] == "disabled":
            raise HubError(503, f"Node {node_id!r} is disabled")
        if not allow_maintenance and node["status"] == "maintenance":
            raise HubError(503, f"Node {node_id!r} is in maintenance mode")
        return node

    def _resolve_member_scope(self, node: dict, username: str) -> dict:
        binding = self.store.get_binding(username, node["node_id"], node["node_instance_id"])
        if binding:
            return {"owner_uid": binding["uid"], "owner_name": username}
        try:
            resolved, _ = request_node(
                api_url=node["api_url"],
                token=node["token"],
                method="GET",
                path="/api/v1/accounts/resolve",
                expected_instance_id=node["node_instance_id"],
                query={"username": username},
                actor=f"hub:resolve:{username}",
                verify_tls=self.verify_tls,
            )
        except NodeClientError as exc:
            raise HubError(403, f"Account {username!r} is not available on node {node['node_id']}: {exc.message}") from exc
        if resolved.get("username") != username or not isinstance(resolved.get("uid"), int):
            raise HubError(403, f"Node {node['node_id']} returned an inconsistent identity for {username!r}")
        self.store.set_binding(username, node["node_id"], node["node_instance_id"], resolved["uid"])
        return {"owner_uid": resolved["uid"], "owner_name": username}

    def proxy_node_request(
        self,
        session: dict,
        node_id: str,
        method: str,
        subpath: str,
        query: dict,
        body: dict,
    ) -> dict:
        node = self._load_active_node(node_id, allow_maintenance=True)
        is_admin = session["role"] == "admin"
        actor = f"{session['role']}:{session['username']}"
        clean_sub = "/" + subpath.lstrip("/")
        node_path = f"/api/v1{clean_sub}"
        parts = [p for p in clean_sub.strip("/").split("/") if p]

        # Strip any client-supplied owner_uid / owner_name — Hub is the sole authority.
        forwarded_query = {k: v for k, v in (query or {}).items() if k not in ("owner_uid", "owner_name")}

        if method == "GET":
            if parts == ["accounts", "resolve"]:
                self._require_admin(session)
            if len(parts) == 3 and parts[0] == "runs" and parts[2] == "priority-plan":
                self._require_admin(session)
            if not is_admin and parts and parts[0] in ("runs", "queue", "tune", "status"):
                scope = self._resolve_member_scope(node, session["username"])
                forwarded_query.update(scope)
            try:
                data, _ = request_node(
                    api_url=node["api_url"],
                    token=node["token"],
                    method="GET",
                    path=node_path,
                    expected_instance_id=node["node_instance_id"],
                    query=forwarded_query,
                    actor=actor,
                    verify_tls=self.verify_tls,
                )
                return data
            except NodeClientError as exc:
                raise HubError(exc.status, exc.message) from exc

        if method == "POST":
            if parts == ["scheduler"]:
                self._require_admin(session)
            elif len(parts) == 3 and parts[0] == "tune" and parts[2] == "policy":
                self._require_admin(session)
            elif len(parts) == 4 and parts[0] == "runs" and parts[2] == "actions":
                run_id, action = parts[1], parts[3]
                if action in _ADMIN_ONLY_ACTIONS:
                    self._require_admin(session)
                elif action not in _MEMBER_ALLOWED_ACTIONS:
                    raise HubError(400, f"Unsupported run action: {action}")
                elif not is_admin:
                    # Verify ownership on the node before forwarding any mutating action.
                    scope = self._resolve_member_scope(node, session["username"])
                    try:
                        request_node(
                            api_url=node["api_url"],
                            token=node["token"],
                            method="GET",
                            path=f"/api/v1/runs/{run_id}",
                            expected_instance_id=node["node_instance_id"],
                            query=scope,
                            actor=actor,
                            verify_tls=self.verify_tls,
                        )
                    except NodeClientError as exc:
                        raise HubError(exc.status, exc.message) from exc
            else:
                raise HubError(404, "Endpoint not found")

            try:
                data, _ = request_node(
                    api_url=node["api_url"],
                    token=node["token"],
                    method="POST",
                    path=node_path,
                    expected_instance_id=node["node_instance_id"],
                    body=body,
                    actor=actor,
                    verify_tls=self.verify_tls,
                )
            except NodeClientError as exc:
                raise HubError(exc.status, exc.message) from exc

            target_run = parts[1] if len(parts) >= 2 and parts[0] in ("runs", "tune") else None
            self.store.record_audit(
                actor=session["username"],
                role=session["role"],
                action=f"node.post.{'.'.join(parts)}",
                target_node=node_id,
                target_run=target_run,
                detail={"body_keys": sorted((body or {}).keys())},
            )
            return data

        raise HubError(405, f"Method {method} not allowed")
