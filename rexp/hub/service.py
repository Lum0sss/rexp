"""Business logic for the Central Hub (node onboarding, aggregation, auth, scoped routing)."""
from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
import json
import logging
import re
import shlex
import threading
import time
from urllib.parse import urlsplit

from rexp.hub.kernel.contracts import parse_strict_bool, parse_strict_int
from rexp.hub.node_client import NodeClientError, probe_node, request_node
from rexp.hub.store import HubStore, verify_password
from rexp.server.resource_snapshot import vram_busy_threshold_mb

_LOG = logging.getLogger("rexp.hub.service")

ADMIN_SESSION_TTL_SECONDS = 1800.0   # 30 minutes; never auto-extended by polling
MEMBER_SESSION_TTL_SECONDS = 86400.0  # 24 hours
GPU_STALL_THRESHOLD_SECONDS = 1800.0  # 30 minutes of continuous 0% utilization while occupied
_MAX_TRACKED_RUN_STATES = 5000
_MAX_NOTIFIED_STALLS = 5000

_MEMBER_ALLOWED_ACTIONS = {"pause", "resume", "cancel", "clean", "retry", "evaluate", "analyze"}
_ADMIN_ONLY_ACTIONS = {"priority", "expedite"}


def _validate_http_url(url: str, label: str = "api_url") -> str:
    clean = str(url or "").strip()
    parsed = urlsplit(clean)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise HubError(400, f"Invalid {label}: must be an http:// or https:// URL")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in clean):
        raise HubError(400, f"Invalid {label}: control characters or whitespace not allowed")
    return clean.rstrip("/")


def _is_allowed_node_get_path(parts: list[str]) -> bool:
    if not parts:
        return False
    if len(parts) == 1 and parts[0] in ("info", "status", "resources", "assets", "scheduler", "runs", "queue", "tune"):
        return True
    if parts == ["accounts", "resolve"]:
        return True
    if parts[0] == "runs":
        if len(parts) == 2:
            return True
        if len(parts) == 3 and parts[2] in ("logs", "results", "file", "priority-plan"):
            return True
        return False
    if parts[0] == "tune":
        if len(parts) == 2:
            return True
        if len(parts) == 3 and parts[2] in ("trials", "charts"):
            return True
        if len(parts) == 4 and parts[2] == "trial":
            return True
        return False
    return False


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
        poll_interval_seconds: float = 5.0,
        stall_threshold_seconds: float = GPU_STALL_THRESHOLD_SECONDS,
    ):
        self.store = store
        self.admin_ttl_seconds = float(admin_ttl_seconds)
        self.member_ttl_seconds = float(member_ttl_seconds)
        self.verify_tls = verify_tls
        self.poll_interval_seconds = max(1.0, float(poll_interval_seconds))
        self.stall_threshold_seconds = max(0.01, float(stall_threshold_seconds))
        self._cache_lock = threading.Lock()
        self._overview_cond = threading.Condition(self._cache_lock)
        self._overview_refreshing = False
        self._cached_overview: dict | None = None
        self._cached_at: float = 0.0
        self._zero_util_since: dict[tuple[str, int], tuple[str, float]] = {}
        self._seen_run_status: dict[tuple[str, str], str] = {}
        self._initialized_nodes: set[str] = set()
        self._notified_stalls: dict[tuple[str, str, int], float] = {}
        self._notify_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rexp-hub-notify")
        self._node_pool_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="rexp-hub-node-rpc")
        self._notify_closed = False
        self._poller_stop = threading.Event()
        self._poller_thread: threading.Thread | None = None

    def _map_nodes(self, fn, nodes: list[dict]) -> list:
        if len(nodes) <= 1:
            return [fn(n) for n in nodes]
        with self._cache_lock:
            closed = self._notify_closed
        if closed:
            return [fn(n) for n in nodes]
        try:
            futs = [self._node_pool_executor.submit(fn, n) for n in nodes]
            return [f.result() for f in futs]
        except (RuntimeError, CancelledError):
            return [fn(n) for n in nodes]

    def close(self) -> None:
        self.stop_poller()

    def start_poller(self) -> None:
        if self._poller_thread and self._poller_thread.is_alive():
            return
        self._poller_stop.clear()

        def _run():
            while not self._poller_stop.is_set():
                try:
                    self.cluster_overview(force_refresh=True)
                except Exception as exc:
                    _LOG.warning("Hub overview poller tick failed: %s", exc)
                self._poller_stop.wait(self.poll_interval_seconds)

        self._poller_thread = threading.Thread(target=_run, name="rexp-hub-poller", daemon=True)
        self._poller_thread.start()

    def stop_poller(self) -> None:
        self._poller_stop.set()
        if self._poller_thread and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=3.0)
        with self._cache_lock:
            closed = self._notify_closed
            self._notify_closed = True
        if not closed:
            for ex in (self._notify_executor, self._node_pool_executor):
                try:
                    ex.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    ex.shutdown(wait=False)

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
            "server_username": user["server_username"],
            "server_uid": user.get("server_uid"),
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
    def create_user(
        self,
        session: dict,
        username: str,
        password: str,
        role: str = "member",
        server_username: str | None = None,
        server_uid: int | None = None,
    ) -> dict:
        self._require_admin(session)
        user = self.store.upsert_user(
            username, password, role=role, server_username=server_username, server_uid=server_uid
        )
        self.store.record_audit(
            actor=session["username"],
            role=session["role"],
            action="user.upsert",
            detail={"username": username, "role": role, "server_username": user["server_username"], "server_uid": user.get("server_uid")},
        )
        return user

    def update_user(
        self,
        session: dict,
        target_username: str,
        *,
        new_username: str | None = None,
        password: str | None = None,
        role: str | None = None,
        server_username: str | None = None,
        server_uid: int | None = None,
        clear_server_uid: bool = False,
        enabled: bool | None = None,
    ) -> dict:
        self._require_admin(session)
        user = self.store.update_user(
            target_username,
            new_username=new_username,
            password=password,
            role=role,
            server_username=server_username,
            server_uid=server_uid,
            clear_server_uid=clear_server_uid,
            enabled=enabled,
        )
        self.store.record_audit(
            actor=session["username"],
            role=session["role"],
            action="user.update",
            detail={"target": target_username, "username": user["username"], "role": user["role"], "server_uid": user.get("server_uid")},
        )
        return user

    def change_own_password(self, session: dict, old_password: str, new_password: str) -> dict:
        result = self.store.change_password(session["username"], old_password, new_password)
        self.store.record_audit(
            actor=session["username"],
            role=session["role"],
            action="auth.password_change",
        )
        return result

    def get_my_mcp_token(self, session: dict) -> dict:
        return {
            "username": session["username"],
            **self.store.get_mcp_token_meta(session["username"]),
        }

    def create_my_mcp_token(self, session: dict, *, ttl_days: float = 365.0) -> dict:
        ttl = max(1.0, min(3650.0, float(ttl_days))) * 86400.0
        issued = self.store.create_mcp_token(session["username"], ttl_seconds=ttl)
        self.store.record_audit(
            actor=session["username"],
            role=session["role"],
            action="auth.mcp_token.create",
            detail={"ttl_days": round(ttl / 86400.0, 1)},
        )
        return issued

    def revoke_my_mcp_token(self, session: dict) -> dict:
        result = self.store.revoke_mcp_tokens(session["username"])
        self.store.record_audit(
            actor=session["username"],
            role=session["role"],
            action="auth.mcp_token.revoke",
        )
        return result

    # ---------------- notifications & SMTP settings --------------------
    def get_my_notifications(self, session: dict) -> dict:
        cfg = self.store.get_user_notifications(session["username"])
        smtp = self.store.get_hub_setting("smtp") or {}
        return {
            "username": session["username"],
            "channels": cfg.get("channels") if isinstance(cfg.get("channels"), dict) else {},
            "events": cfg.get("events") if isinstance(cfg.get("events"), dict) else {
                "completed": True,
                "failed": True,
                "stalled": True,
            },
            "smtp_configured": bool(smtp.get("host") and smtp.get("username") and smtp.get("password")),
        }

    def update_my_notifications(self, session: dict, body: dict) -> dict:
        from rexp.hub.notifications import SUPPORTED_CHANNELS

        existing = self.store.get_user_notifications(session["username"])
        channels = dict(existing.get("channels") or {})
        incoming_channels = body.get("channels")
        if isinstance(incoming_channels, dict):
            for name, ch_cfg in incoming_channels.items():
                if name not in SUPPORTED_CHANNELS:
                    raise HubError(400, f"Unsupported channel: {name}")
                if not isinstance(ch_cfg, dict):
                    raise HubError(400, f"Invalid config for channel: {name}")
                channels[name] = ch_cfg
        events = dict(existing.get("events") or {"completed": True, "failed": True, "stalled": True})
        if isinstance(body.get("events"), dict):
            for key in ("completed", "failed", "stalled"):
                if key in body["events"]:
                    events[key] = bool(body["events"][key])
        self.store.set_user_notifications(session["username"], {"channels": channels, "events": events})
        return self.get_my_notifications(session)

    def test_my_notification(self, session: dict, channel: str, override_cfg: dict | None = None) -> dict:
        from rexp.hub.notifications import SUPPORTED_CHANNELS, send_channel

        if channel not in SUPPORTED_CHANNELS:
            raise HubError(400, f"Unsupported channel: {channel}")
        saved = self.store.get_user_notifications(session["username"]).get("channels", {}).get(channel, {})
        cfg = override_cfg if isinstance(override_cfg, dict) and override_cfg else saved
        smtp_cfg = self.store.get_hub_setting("smtp")
        title = "[REXP] 通知通道测试成功"
        body = (
            f"账号：{session['username']}\n"
            f"通道：{channel}\n"
            "说明：这是一条来自 REXP Lab Hub 的测试消息，说明您的个人通知通道已配置通畅。"
        )
        try:
            detail = send_channel(channel, cfg, title, body, smtp_cfg=smtp_cfg)
        except (ValueError, RuntimeError) as exc:
            raise HubError(400, str(exc)) from exc
        except Exception as exc:
            raise HubError(400, f"{type(exc).__name__}: {exc}") from exc
        return {"ok": True, "channel": channel, "detail": detail}

    def get_smtp_settings(self, session: dict) -> dict:
        self._require_admin(session)
        smtp = self.store.get_hub_setting("smtp") or {}
        return {
            "host": smtp.get("host", ""),
            "port": smtp.get("port", 465),
            "use_ssl": bool(smtp.get("use_ssl", True)),
            "username": smtp.get("username", ""),
            "from_email": smtp.get("from_email", ""),
            "has_password": bool(smtp.get("password")),
        }

    def update_smtp_settings(self, session: dict, body: dict) -> dict:
        self._require_admin(session)
        existing = self.store.get_hub_setting("smtp") or {}
        raw_port = body.get("port", existing.get("port", 465))
        try:
            port_val = parse_strict_int(raw_port if raw_port not in (None, "") else 465, "port")
        except ValueError as exc:
            raise HubError(400, str(exc)) from exc
        if not (1 <= port_val <= 65535):
            raise HubError(400, f"SMTP port out of range (1..65535): {port_val}")
        try:
            use_ssl = parse_strict_bool(body.get("use_ssl"), "use_ssl", default=bool(existing.get("use_ssl", True)))
        except ValueError as exc:
            raise HubError(400, str(exc)) from exc
        updated = {
            "host": str(body.get("host", existing.get("host", ""))).strip(),
            "port": port_val,
            "use_ssl": use_ssl,
            "username": str(body.get("username", existing.get("username", ""))).strip(),
            "from_email": str(body.get("from_email", existing.get("from_email", ""))).strip(),
            "password": str(body["password"]) if body.get("password") else existing.get("password", ""),
        }
        self.store.set_hub_setting("smtp", updated)
        self.store.record_audit(
            actor=session["username"],
            role=session["role"],
            action="settings.smtp.update",
            detail={"host": updated["host"], "port": updated["port"]},
        )
        return self.get_smtp_settings(session)

    def _find_owner_hub_users(self, owner_uid: int | None, owner_name: str | None) -> list[str]:
        matched: list[str] = []
        for user in self.store.list_users():
            if not user.get("enabled"):
                continue
            if user.get("server_uid") is not None and owner_uid is not None:
                if user["server_uid"] == owner_uid:
                    matched.append(user["username"])
            elif owner_name and user.get("server_username") == owner_name:
                matched.append(user["username"])
        return matched

    def _notify_owner_async(self, *, owner_uid: int | None, owner_name: str | None, event_key: str, title: str, body: str) -> None:
        from rexp.hub.notifications import dispatch_user_notification

        usernames = self._find_owner_hub_users(owner_uid, owner_name)
        for username in usernames:
            cfg = self.store.get_user_notifications(username)
            events = cfg.get("events") if isinstance(cfg.get("events"), dict) else {"completed": True, "failed": True, "stalled": True}
            if not events.get(event_key, True):
                continue
            with self._cache_lock:
                if self._notify_closed:
                    return
                try:
                    self._notify_executor.submit(dispatch_user_notification, self.store, username, title, body)
                except RuntimeError:
                    return

    def list_users(self, session: dict) -> dict:
        self._require_admin(session)
        return {"users": self.store.list_users()}

    # ---------------- nodes & onboarding -------------------------------
    @staticmethod
    def encode_node_connection_code(
        *,
        api_url: str,
        token: str,
        node_id: str = "",
        description: str = "",
    ) -> str:
        import base64

        raw = json.dumps(
            {
                "v": 1,
                "api_url": api_url.strip(),
                "token": token.strip(),
                "node_id": (node_id or "").strip(),
                "description": (description or "").strip(),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        return f"rexp-node://{encoded}"

    @staticmethod
    def decode_node_connection_code(code: str) -> dict:
        import base64

        text = (code or "").strip()
        if not text.startswith("rexp-node://"):
            raise HubError(400, "Connection code must start with rexp-node://")
        b64 = text[len("rexp-node://"):].strip()
        if not b64:
            raise HubError(400, "Empty connection code")
        padded = b64 + "=" * (-len(b64) % 4)
        try:
            payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        except Exception as exc:
            raise HubError(400, "Invalid connection code format") from exc
        if not isinstance(payload, dict) or not payload.get("api_url") or not payload.get("token"):
            raise HubError(400, "Connection code is missing api_url or token")
        return payload

    def register_node(
        self,
        session: dict | None,
        *,
        api_url: str = "",
        token: str = "",
        node_id: str | None = None,
        description: str = "",
        connection_code: str | None = None,
    ) -> dict:
        if session is not None:
            self._require_admin(session)
        if connection_code and str(connection_code).strip():
            decoded = self.decode_node_connection_code(str(connection_code))
            api_url = (api_url or "").strip() or str(decoded.get("api_url", "")).strip()
            token = (token or "").strip() or str(decoded.get("token", "")).strip()
            node_id = (node_id or "").strip() or (str(decoded.get("node_id", "")).strip() or None)
            description = (description or "").strip() or str(decoded.get("description", "")).strip()

        if not api_url or not token:
            raise HubError(400, "Both api_url and token are required")
        api_url = _validate_http_url(api_url, "api_url")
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
                detail={
                    "api_url": api_url,
                    "node_instance_id": info["node_instance_id"],
                },
            )
        return record

    def set_node_status(self, session: dict | None, node_id: str, status: str) -> dict:
        if session is not None:
            self._require_admin(session)
        record = self.store.set_node_status(node_id, status)
        with self._cache_lock:
            self._cached_overview = None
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
        with self._cache_lock:
            self._cached_overview = None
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

    def _node_deploy_spec(
        self,
        node_id: str,
        *,
        root_dir: str | None = None,
        cloud_container: bool | None = None,
        auto_start: bool | None = None,
    ) -> dict:
        from urllib.parse import urlsplit

        node = self.store.get_node(node_id, include_secret=False)
        if not node:
            raise HubError(404, f"Node {node_id!r} not found")
        info = node.get("last_info") if isinstance(node.get("last_info"), dict) else {}

        # Pull latest cached scheduler auto_start if available in overview cache.
        cached_auto = True
        with self._cache_lock:
            if self._cached_overview:
                ov_node = next((x for x in (self._cached_overview.get("nodes") or []) if x.get("node_id") == node_id), None)
                if ov_node and isinstance(ov_node.get("scheduler"), dict) and "auto_start" in ov_node["scheduler"]:
                    cached_auto = bool(ov_node["scheduler"]["auto_start"])

        parsed_url = urlsplit(node["api_url"])
        bind_host = parsed_url.hostname or "0.0.0.0"
        bind_port = int(parsed_url.port or (443 if parsed_url.scheme == "https" else 8787))

        current_root = str(info.get("platform_root") or "/srv/rexp-lab")
        current_cloud = bool(info.get("cloud_container"))
        eff_root = (root_dir or "").strip() or current_root
        if not re.fullmatch(r"/[A-Za-z0-9_./-]{1,160}", eff_root) or ".." in eff_root:
            raise HubError(400, "Invalid root_dir: must be a clean absolute POSIX path (e.g. /srv/rexp-lab or /workspace/rexp-lab)")
        eff_cloud = current_cloud if cloud_container is None else bool(cloud_container)
        eff_auto = cached_auto if auto_start is None else bool(auto_start)
        sudo_prefix = "" if eff_cloud else "sudo "

        cli_upgrade_parts = [f"{sudo_prefix}/opt/rexp-lab/runtime/bin/rexp api upgrade"]
        if eff_root != current_root:
            cli_upgrade_parts.append(f"--root {shlex.quote(eff_root)}")
        if eff_cloud != current_cloud:
            cli_upgrade_parts.append("--cloud-container" if eff_cloud else "--multi-user")
        if eff_auto != cached_auto:
            cli_upgrade_parts.append("--autostart" if eff_auto else "--no-autostart")
        upgrade_cmd = " ".join(cli_upgrade_parts)
        restart_cmd = f"{sudo_prefix}/opt/rexp-lab/runtime/bin/rexp api restart"

        install_flags = [
            f"--node-id {shlex.quote(node_id)}",
            f"--root {shlex.quote(eff_root)}",
            f"--host {shlex.quote(bind_host)}",
            f"--port {bind_port}",
            "--allow-http",
            "--emit-code",
        ]
        if eff_cloud:
            install_flags.append("--cloud-container")
        if eff_auto:
            install_flags.append("--start-scheduler --enable-boot")
        flag_str = " ".join(install_flags)

        git_sync = (
            "SRC_DIR=$([ -f /opt/rexp-lab/deploy.json ] && /opt/rexp-lab/runtime/bin/python -c "
            "'import json; print(json.load(open(\"/opt/rexp-lab/deploy.json\")).get(\"source_dir\",\"\"))' 2>/dev/null || true); "
            "[ -n \"$SRC_DIR\" ] && [ -d \"$SRC_DIR/.git\" ] || SRC_DIR=/tmp/rexp-lab; "
            "if [ -d \"$SRC_DIR/.git\" ]; then "
            "  ( [ -f /etc/network_turbo ] && source /etc/network_turbo; git -C \"$SRC_DIR\" -c http.version=HTTP/1.1 pull --ff-only ); "
            "else "
            "  rm -rf \"$SRC_DIR\" && ( [ -f /etc/network_turbo ] && source /etc/network_turbo; git -c http.version=HTTP/1.1 clone https://github.com/Lum0sss/rexp.git \"$SRC_DIR\" ); "
            "fi"
        )
        remote_upgrade_script = (
            f"if /opt/rexp-lab/runtime/bin/rexp api upgrade --help >/dev/null 2>&1; then\n"
            f"  {upgrade_cmd}\n"
            f"else\n"
            f"  {git_sync} && {sudo_prefix}bash \"$SRC_DIR/tools/lab-node/install-lab-node.sh\" {flag_str}\n"
            f"fi"
        )
        remote_restart_script = (
            f"if /opt/rexp-lab/runtime/bin/rexp api restart --help >/dev/null 2>&1; then\n"
            f"  {restart_cmd}\n"
            f"elif [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then\n"
            f"  {sudo_prefix}systemctl restart rexp-lab-node\n"
            f"elif [ -f {eff_root}/.platform/start-daemon.sh ]; then\n"
            f"  kill $(cat {eff_root}/.platform/node-daemon.pid 2>/dev/null) 2>/dev/null || true; sleep 1;\n"
            f"  nohup bash {eff_root}/.platform/start-daemon.sh >> {eff_root}/.platform/node-daemon.log 2>&1 < /dev/null & echo $! > {eff_root}/.platform/node-daemon.pid\n"
            f"fi"
        )
        return {
            "node_id": node_id,
            "description": node.get("description") or "",
            "root_dir": eff_root,
            "current_root_dir": current_root,
            "host": bind_host,
            "port": bind_port,
            "cloud_container": eff_cloud,
            "auto_start": eff_auto,
            "upgrade_command": upgrade_cmd,
            "restart_command": restart_cmd,
        }

    def get_node_deploy_info(self, session: dict, node_id: str, query: dict | None = None) -> dict:
        self._require_admin(session)
        q = query or {}
        cloud_arg = None if "cloud_container" not in q else (str(q["cloud_container"]).lower() in ("1", "true", "yes"))
        auto_arg = None if "auto_start" not in q else (str(q["auto_start"]).lower() in ("1", "true", "yes"))
        spec = self._node_deploy_spec(
            node_id,
            root_dir=q.get("root_dir"),
            cloud_container=cloud_arg,
            auto_start=auto_arg,
        )
        return {k: v for k, v in spec.items() if not k.startswith("_")}

    def manage_node_deploy(self, session: dict, node_id: str, body: dict) -> dict:
        self._require_admin(session)
        if "description" in body and body["description"] is not None:
            self.store.update_node_description(node_id, str(body["description"]))
            with self._cache_lock:
                self._cached_overview = None

        remote_action = body.get("remote_action")
        spec = self._node_deploy_spec(
            node_id,
            root_dir=body.get("root_dir"),
            cloud_container=body.get("cloud_container") if "cloud_container" in body else None,
            auto_start=body.get("auto_start") if "auto_start" in body else None,
        )
        public_spec = {k: v for k, v in spec.items() if not k.startswith("_")}
        if not remote_action:
            return {"ok": True, "spec": public_spec}
        raise HubError(
            400,
            "Managed SSH tunnels have been removed in the unified micro-kernel; use Slurm or direct SSH aliases.",
        )

    def create_join_token(
        self,
        session: dict | None,
        *,
        hub_url: str | None = None,
        ttl_seconds: float = 900.0,
        node_id_hint: str | None = None,
        node_host: str | None = None,
        node_port: int | None = None,
        auto_start: bool = False,
        description: str = "",
    ) -> dict:
        if session is not None:
            self._require_admin(session)
            actor = session["username"]
            role = session["role"]
        else:
            actor = "hub-cli"
            role = "admin"
        clean_host = (node_host or "").strip()
        if clean_host and any(ch in clean_host for ch in (" ", "\t", "\n", ";", "&", "|", "`", "$", "<", ">", '"', "'")):
            raise HubError(400, "Invalid node_host format")
        port_num = int(node_port) if node_port is not None else None
        if port_num is not None and not (1 <= port_num <= 65535):
            raise HubError(400, "node_port must be between 1 and 65535")
        record = self.store.create_join_token(
            created_by=actor,
            ttl_seconds=ttl_seconds,
            node_id_hint=node_id_hint,
            description=description,
        )
        if hub_url:
            resolved_hub = _validate_http_url(hub_url, "hub_url")
        else:
            resolved_hub = "http://<HUB_HOST>:8800"
        host_arg = clean_host or "<NODE_IP>"
        port_flag = f" --port {port_num}" if port_num is not None else ""
        cmd_parts = [
            "sudo bash tools/lab-node/install-lab-node.sh",
            f"--join {shlex.quote(resolved_hub)}",
            f"--join-token {shlex.quote(record['join_token'])}",
            f"--host {shlex.quote(host_arg)}{port_flag} --allow-http",
        ]
        if auto_start:
            cmd_parts.append("--start-scheduler --enable-boot")
        if node_id_hint:
            cmd_parts.append(f"--node-id {shlex.quote(str(node_id_hint))}")
        if description:
            cmd_parts.append(f"--description {shlex.quote(str(description))}")
        command = " ".join(cmd_parts)
        self.store.record_audit(
            actor=actor,
            role=role,
            action="node.join_token.create",
            target_node=node_id_hint,
            detail={"ttl_seconds": record["ttl_seconds"], "node_host": clean_host or None, "node_port": port_num},
        )
        step2 = (
            "2. 直接复制下方完整命令，在新服务器仓库根目录下执行（端口将自动分配并回报给 Hub，无需手动修改）。"
            if clean_host
            else "2. 将下方命令中的 <NODE_IP> 替换为该服务器的 EasyTier / 内网 IP 后，在仓库根目录下执行。"
        )
        return {
            **record,
            "hub_url": resolved_hub,
            "node_host": clean_host or None,
            "node_port": port_num,
            "command": command,
            "steps": [
                "1. 在新算力服务器上克隆或进入 REXP 仓库目录（确认硬件驱动就绪）。",
                step2,
                "3. 脚本会自动安装隔离运行环境、启动单守护进程并主动向 Hub 完成注册。",
                "4. 回到「算力总览」确认新节点在线后，按需点击开启该节点的调度器。",
            ],
        }

    def join_node(
        self,
        *,
        join_token: str,
        api_url: str,
        node_token: str,
        node_id: str | None = None,
        description: str = "",
    ) -> dict:
        pending = self.store.peek_join_token(join_token)
        if not pending:
            raise HubError(401, "Join token is invalid, expired, or already used")
        if not api_url or not node_token:
            raise HubError(400, "Both api_url and token are required")
        api_url = _validate_http_url(api_url, "api_url")
        try:
            info = probe_node(api_url, node_token, verify_tls=self.verify_tls)
        except NodeClientError as exc:
            raise HubError(exc.status, f"Hub could not verify new node at {api_url}: {exc.message}") from exc
        resolved_id = node_id or pending.get("node_id_hint") or info.get("node_id")
        if not resolved_id or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", resolved_id):
            raise HubError(400, "Invalid node_id")
        consumed = self.store.consume_join_token(join_token, resolved_id)
        if not consumed:
            raise HubError(401, "Join token was already used or expired")
        final_desc = description or consumed.get("description") or ""
        record = self.store.upsert_node(
            node_id=resolved_id,
            api_url=api_url,
            node_instance_id=info["node_instance_id"],
            token=node_token,
            description=final_desc,
            info=info,
        )
        self.store.record_audit(
            actor=consumed["created_by"],
            role="admin",
            action="node.join",
            target_node=resolved_id,
            detail={"api_url": api_url, "node_instance_id": info["node_instance_id"]},
        )
        return record

    # ---------------- cluster overview ---------------------------------
    def _poll_one_node(self, node: dict, *, actor: str, include_resources: bool) -> dict:
        api_url = node["api_url"]
        base = {
            "node_id": node["node_id"],
            "api_url": api_url,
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
            active_runs: list[dict] = []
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
                try:
                    run_page, _ = request_node(
                        api_url=node["api_url"],
                        token=node["token"],
                        method="GET",
                        path="/api/v1/runs",
                        expected_instance_id=node["node_instance_id"],
                        query={"page": 1, "page_size": 30},
                        actor=actor,
                        verify_tls=self.verify_tls,
                    )
                    recent_runs = run_page.get("runs") or []
                except NodeClientError:
                    recent_runs = []
                active_runs = [r for r in recent_runs if r.get("status") == "RUNNING"]
                # Detect run completion / failure transitions and notify only the run owner.
                with self._cache_lock:
                    initialized = node["node_id"] in self._initialized_nodes
                    transitions = []
                    for r in recent_runs:
                        r_key = (node["node_id"], r.get("run_id") or "")
                        new_st = r.get("status") or ""
                        old_st = self._seen_run_status.get(r_key)
                        self._seen_run_status[r_key] = new_st
                        if initialized and old_st in {"RUNNING", "PAUSING", "PENDING", "WAITING_FOR_RESOURCE", "WAITING_FOR_SCHEDULE"} and new_st in {"COMPLETED", "FAILED"}:
                            transitions.append((r, new_st))
                    if len(self._seen_run_status) > _MAX_TRACKED_RUN_STATES:
                        active_seen_keys = {(node["node_id"], r.get("run_id") or "") for r in recent_runs}
                        for old_k in list(self._seen_run_status.keys()):
                            if len(self._seen_run_status) <= _MAX_TRACKED_RUN_STATES // 2:
                                break
                            if old_k not in active_seen_keys:
                                self._seen_run_status.pop(old_k, None)
                    self._initialized_nodes.add(node["node_id"])
                for r, new_st in transitions:
                    ev = "completed" if new_st == "COMPLETED" else "failed"
                    title = f"[REXP] 实验{'完成' if new_st == 'COMPLETED' else '失败'} / {node['node_id']}/{r.get('run_id')}"
                    lines = [
                        f"项目：{r.get('project')} ({r.get('version') or 'v1'})",
                        f"说明：{r.get('description') or '无'}",
                        f"状态：{new_st}",
                    ]
                    if r.get("error_message"):
                        lines.append(f"错误：{str(r['error_message'])[:300]}")
                    self._notify_owner_async(
                        owner_uid=r.get("owner_uid"),
                        owner_name=r.get("owner_name"),
                        event_key=ev,
                        title=title,
                        body="\n".join(lines),
                    )
                # Attach active platform run owner/project/progress onto each allocated GPU card.
                gpu_runs: dict[int, dict] = {}
                for run in active_runs:
                    raw_ids = run.get("allocated_gpu_ids")
                    try:
                        ids = json.loads(raw_ids) if isinstance(raw_ids, str) else (raw_ids or [])
                    except ValueError:
                        ids = []
                    for idx in ids:
                        if isinstance(idx, int):
                            gpu_runs[idx] = {
                                "run_id": run.get("run_id"),
                                "project": run.get("project"),
                                "owner_uid": run.get("owner_uid"),
                                "owner_name": run.get("owner_name"),
                                "status": run.get("status"),
                                "progress": run.get("progress"),
                                "total_samples": run.get("total_samples"),
                                "description": run.get("description"),
                            }
                if isinstance(resources, dict) and isinstance(resources.get("gpus"), list):
                    procs = resources.get("processes") or []
                    procs_by_gpu: dict[int, list[dict]] = {}
                    for p in procs:
                        g_idx = p.get("gpuIndex")
                        if isinstance(g_idx, int):
                            procs_by_gpu.setdefault(g_idx, []).append(p)
                    now_mono = time.monotonic()
                    enriched_gpus = []
                    active_keys = set()
                    res_backend = resources.get("acceleratorBackend") or "cuda"
                    for g in resources["gpus"]:
                        idx = g.get("index")
                        active_run = gpu_runs.get(idx)
                        card_procs = procs_by_gpu.get(idx, [])
                        used_mem = g.get("usedMemory")
                        used_mem_float: float | None = None
                        if used_mem is not None and not isinstance(used_mem, bool):
                            try:
                                used_mem_float = float(used_mem)
                            except (TypeError, ValueError):
                                used_mem_float = None
                        thresh_mb = vram_busy_threshold_mb(res_backend, g.get("totalMemory"))
                        occupied = bool(active_run) or bool(card_procs) or (used_mem_float is not None and used_mem_float * 1024 >= thresh_mb)
                        util = g.get("utilization")
                        util_float: float | None = None
                        if util is not None and not isinstance(util, bool):
                            try:
                                util_float = float(util)
                            except (TypeError, ValueError):
                                util_float = None
                        holder_tag = (
                            f"run:{active_run['run_id']}"
                            if active_run
                            else (f"ext:{','.join(str(p.get('pid')) for p in card_procs)}" if card_procs else "vram")
                        )
                        key = (node["node_id"], idx)
                        idle_secs = 0.0
                        stalled = False
                        if isinstance(idx, int) and occupied and util_float is not None and util_float <= 0.0:
                            active_keys.add(key)
                            with self._cache_lock:
                                prev = self._zero_util_since.get(key)
                                if prev and prev[0] == holder_tag:
                                    since = prev[1]
                                else:
                                    since = now_mono
                                    self._zero_util_since[key] = (holder_tag, since)
                            idle_secs = max(0.0, now_mono - since)
                            stalled = idle_secs >= self.stall_threshold_seconds
                            if stalled and active_run:
                                stall_key = (node["node_id"], str(active_run["run_id"]), idx)
                                with self._cache_lock:
                                    should_alert = stall_key not in self._notified_stalls
                                    if should_alert:
                                        if len(self._notified_stalls) >= _MAX_NOTIFIED_STALLS:
                                            evict_n = len(self._notified_stalls) // 2
                                            for old_sk in list(self._notified_stalls.keys())[:evict_n]:
                                                self._notified_stalls.pop(old_sk, None)
                                        self._notified_stalls[stall_key] = now_mono
                                if should_alert:
                                    mins = max(1, int(idle_secs // 60))
                                    self._notify_owner_async(
                                        owner_uid=active_run.get("owner_uid"),
                                        owner_name=active_run.get("owner_name"),
                                        event_key="stalled",
                                        title=f"[REXP] 疑似卡死告警 / {node['node_id']}/{active_run['run_id']}",
                                        body=f"节点 {node['node_id']} 的 GPU #{idx} 已连续 {mins} 分钟算力为 0%，请检查实验 {active_run['run_id']} ({active_run.get('project')}) 是否死锁或卡住。",
                                    )
                        elif isinstance(idx, int):
                            with self._cache_lock:
                                self._zero_util_since.pop(key, None)
                                if active_run:
                                    self._notified_stalls.pop((node["node_id"], str(active_run["run_id"]), idx), None)
                        enriched_gpus.append({
                            **g,
                            "activeRun": active_run,
                            "zeroUtilSeconds": round(idle_secs, 1) if idle_secs > 0 else 0,
                            "stalled": stalled,
                        })
                    with self._cache_lock:
                        for k in [k for k in self._zero_util_since if k[0] == node["node_id"] and k not in active_keys]:
                            self._zero_util_since.pop(k, None)
                    resources = {**resources, "gpus": enriched_gpus}
            merged_storage = (resources.get("storage") if isinstance(resources, dict) else None) or info.get("storage")
            self.store.record_node_health(node["node_id"], info=info)
            return {
                **base,
                "online": True,
                "info": info,
                "scheduler": status_data.get("scheduler"),
                "runs_by_status": status_data.get("runs_by_status"),
                "storage": merged_storage,
                "resources": resources,
                "active_runs_count": len(active_runs),
                "error": None,
            }
        except NodeClientError as exc:
            self.store.record_node_health(node["node_id"], error=exc.message)
            return {**base, "online": False, "error": exc.message}

    def cluster_overview(
        self,
        session: dict | None = None,
        *,
        include_resources: bool = True,
        force_refresh: bool = False,
    ) -> dict:
        cache_ttl = max(3.0, self.poll_interval_seconds + 2.0)
        joined_inflight = False
        if include_resources:
            with self._overview_cond:
                if (
                    not force_refresh
                    and self._cached_overview is not None
                    and (time.monotonic() - self._cached_at) < cache_ttl
                ):
                    return self._cached_overview
                while self._overview_refreshing:
                    joined_inflight = True
                    self._overview_cond.wait(timeout=15.0)
                if (
                    joined_inflight
                    and not force_refresh
                    and self._cached_overview is not None
                    and (time.monotonic() - self._cached_at) < cache_ttl
                ):
                    return self._cached_overview
                self._overview_refreshing = True

        try:
            actor = f"{session['role']}:{session['username']}" if session else "central-hub"
            nodes = self.store.list_nodes(include_secret=True)
            active_node_ids = {str(n["node_id"]) for n in nodes if n.get("node_id")}
            with self._cache_lock:
                for stale_nid in [nid for nid in self._initialized_nodes if nid not in active_node_ids]:
                    self._initialized_nodes.discard(stale_nid)
                for stale_key in [k for k in self._zero_util_since if k[0] not in active_node_ids]:
                    self._zero_util_since.pop(stale_key, None)
            if not nodes:
                empty = {
                    "nodes": [],
                    "totals": {"nodes": 0, "online_nodes": 0, "gpus": 0, "busy_gpus": 0, "free_gpus": 0, "by_gpu_model": {}},
                    "polled_at": time.time(),
                }
                if include_resources:
                    with self._overview_cond:
                        self._cached_overview = empty
                        self._cached_at = time.monotonic()
                return empty
            results = self._map_nodes(
                lambda n: self._poll_one_node(n, actor=actor, include_resources=include_resources),
                nodes,
            )

            online_count = 0
            total_gpus = 0
            busy_gpus = 0
            by_model: dict[str, dict[str, int]] = {}

            for item in results:
                if not item.get("online"):
                    continue
                online_count += 1
                res = item.get("resources") or {}
                res_backend = res.get("acceleratorBackend") or "cuda"
                gpus = res.get("gpus") or []
                procs = res.get("processes") or []
                busy_indices = {p.get("gpuIndex") for p in procs if isinstance(p.get("gpuIndex"), int)}
                for gpu in gpus:
                    total_gpus += 1
                    used = gpu.get("usedMemory")
                    thresh_mb = vram_busy_threshold_mb(res_backend, gpu.get("totalMemory"))
                    is_busy = (
                        bool(gpu.get("activeRun"))
                        or (gpu.get("index") in busy_indices)
                        or (used is not None and used * 1024 >= thresh_mb)
                    )
                    if is_busy:
                        busy_gpus += 1
                    model_name = gpu.get("name") or "Unknown"
                    entry = by_model.setdefault(model_name, {"total": 0, "busy": 0, "free": 0})
                    entry["total"] += 1
                    if is_busy:
                        entry["busy"] += 1
                    else:
                        entry["free"] += 1

            snapshot = {
                "nodes": results,
                "totals": {
                    "nodes": len(results),
                    "online_nodes": online_count,
                    "gpus": total_gpus,
                    "busy_gpus": busy_gpus,
                    "free_gpus": total_gpus - busy_gpus,
                    "by_gpu_model": by_model,
                },
                "polled_at": time.time(),
            }
            if include_resources:
                with self._overview_cond:
                    self._cached_overview = snapshot
                    self._cached_at = time.monotonic()
            return snapshot
        finally:
            if include_resources:
                with self._overview_cond:
                    self._overview_refreshing = False
                    self._overview_cond.notify_all()

    @staticmethod
    def _annotate_run(run: dict, *, server_username: str, server_uid: int | None, is_admin: bool) -> dict:
        if not isinstance(run, dict):
            return run
        if server_uid is not None and run.get("owner_uid") is not None:
            is_owner = run.get("owner_uid") == server_uid
        else:
            is_owner = run.get("owner_name") == server_username
        return {**run, "is_owner": is_owner, "can_manage": bool(is_admin or is_owner)}

    def cluster_runs(
        self,
        session: dict,
        *,
        status: str = "all",
        search: str = "",
        owner: str = "",
        limit_per_node: int = 20,
        mine: bool = False,
    ) -> dict:
        limit_per_node = max(1, min(100, int(limit_per_node)))
        nodes = [n for n in self.store.list_nodes(include_secret=True) if n["status"] != "disabled"]
        if not nodes:
            return {"runs": [], "errors": {}, "total": 0}
        is_admin = session["role"] == "admin"
        server_username = session.get("server_username") or session["username"]
        server_uid = session.get("server_uid")
        actor = f"{session['role']}:{session['username']}"
        owner_filter = owner.strip().lower()

        def _fetch(node: dict):
            query: dict = {"page": 1, "page_size": limit_per_node, "status": status, "search": search}
            try:
                if mine:
                    query.update(self._resolve_member_scope(node, server_username, expected_uid=server_uid))
                data, _ = request_node(
                    api_url=node["api_url"],
                    token=node["token"],
                    method="GET",
                    path="/api/v1/runs",
                    expected_instance_id=node["node_instance_id"],
                    query=query,
                    actor=actor,
                    verify_tls=self.verify_tls,
                )
                rows = [
                    {**self._annotate_run(r, server_username=server_username, server_uid=server_uid, is_admin=is_admin), "node_id": node["node_id"]}
                    for r in data.get("runs", [])
                ]
                if owner_filter:
                    rows = [r for r in rows if owner_filter in str(r.get("owner_name") or "").lower()]
                return node["node_id"], rows, None
            except (HubError, NodeClientError) as exc:
                return node["node_id"], [], exc.message

        runs: list[dict] = []
        errors: dict[str, str] = {}
        for node_id, node_runs, err in self._map_nodes(_fetch, nodes):
            if err:
                errors[node_id] = err
            else:
                runs.extend(node_runs)
        runs.sort(key=lambda r: r.get("submitted_at") or "", reverse=True)
        return {"runs": runs, "errors": errors, "total": len(runs)}

    def cluster_queue(
        self,
        session: dict,
        *,
        search: str = "",
        owner: str = "",
        limit_per_node: int = 50,
        mine: bool = False,
    ) -> dict:
        limit_per_node = max(1, min(100, int(limit_per_node)))
        nodes = [n for n in self.store.list_nodes(include_secret=True) if n["status"] != "disabled"]
        if not nodes:
            return {"runs": [], "errors": {}, "total": 0}
        is_admin = session["role"] == "admin"
        server_username = session.get("server_username") or session["username"]
        server_uid = session.get("server_uid")
        actor = f"{session['role']}:{session['username']}"
        owner_filter = owner.strip().lower()
        search_terms = [t for t in search.strip().lower().split() if t]

        def _fetch(node: dict):
            query: dict = {"page": 1, "page_size": limit_per_node}
            try:
                if mine:
                    query.update(self._resolve_member_scope(node, server_username, expected_uid=server_uid))
                data, _ = request_node(
                    api_url=node["api_url"],
                    token=node["token"],
                    method="GET",
                    path="/api/v1/queue",
                    expected_instance_id=node["node_instance_id"],
                    query=query,
                    actor=actor,
                    verify_tls=self.verify_tls,
                )
                rows = [
                    {**self._annotate_run(r, server_username=server_username, server_uid=server_uid, is_admin=is_admin), "node_id": node["node_id"]}
                    for r in data.get("runs", [])
                ]
                if owner_filter:
                    rows = [r for r in rows if owner_filter in str(r.get("owner_name") or "").lower()]
                if search_terms:
                    def _match(row: dict) -> bool:
                        hay = f"{row.get('run_id', '')} {row.get('project', '')} {row.get('description', '')} {row.get('owner_name', '')}".lower()
                        return all(term in hay for term in search_terms)
                    rows = [r for r in rows if _match(r)]
                return node["node_id"], rows, None
            except (HubError, NodeClientError) as exc:
                return node["node_id"], [], exc.message

        runs: list[dict] = []
        errors: dict[str, str] = {}
        for node_id, node_runs, err in self._map_nodes(_fetch, nodes):
            if err:
                errors[node_id] = err
            else:
                runs.extend(node_runs)
        runs.sort(key=lambda r: (int(r.get("queue_position") or 0), str(r.get("node_id") or "")))
        return {"runs": runs, "errors": errors, "total": len(runs)}

    def cluster_tune_searches(
        self,
        session: dict,
        *,
        owner: str = "",
        mine: bool = False,
    ) -> dict:
        nodes = [n for n in self.store.list_nodes(include_secret=True) if n["status"] != "disabled"]
        if not nodes:
            return {"searches": [], "errors": {}, "total": 0}
        is_admin = session["role"] == "admin"
        server_username = session.get("server_username") or session["username"]
        server_uid = session.get("server_uid")
        actor = f"{session['role']}:{session['username']}"
        owner_filter = owner.strip().lower()

        def _fetch(node: dict):
            query: dict = {}
            try:
                if mine:
                    query.update(self._resolve_member_scope(node, server_username, expected_uid=server_uid))
                data, _ = request_node(
                    api_url=node["api_url"],
                    token=node["token"],
                    method="GET",
                    path="/api/v1/tune",
                    expected_instance_id=node["node_instance_id"],
                    query=query,
                    actor=actor,
                    verify_tls=self.verify_tls,
                )
                rows = [
                    {**self._annotate_run(s, server_username=server_username, server_uid=server_uid, is_admin=is_admin), "node_id": node["node_id"]}
                    for s in data.get("searches", [])
                ]
                if owner_filter:
                    rows = [r for r in rows if owner_filter in str(r.get("owner_name") or "").lower()]
                return node["node_id"], rows, None
            except (HubError, NodeClientError) as exc:
                return node["node_id"], [], exc.message

        searches: list[dict] = []
        errors: dict[str, str] = {}
        for node_id, node_rows, err in self._map_nodes(_fetch, nodes):
            if err:
                errors[node_id] = err
            else:
                searches.extend(node_rows)
        searches.sort(key=lambda r: r.get("submitted_at") or r.get("updated_at") or "", reverse=True)
        return {"searches": searches, "errors": errors, "total": len(searches)}

    def preview_placement(self, session: dict, body: dict) -> dict:
        from rexp.hub.placement import evaluate_placement

        overview = self.cluster_overview(session, include_resources=True, force_refresh=True)
        return evaluate_placement(
            overview,
            config_yaml=body.get("config"),
            gpu_count=body.get("gpu_count"),
            gpu_model=body.get("gpu_model"),
            min_vram_gb=body.get("min_vram_gb", 0.0),
            accelerator_backend=body.get("accelerator_backend", "auto"),
            environment=body.get("environment"),
            target_node=body.get("target_node"),
            requester_uid=session.get("server_uid"),
        )

    def submit_auto(self, session: dict, body: dict) -> dict:
        if not isinstance(body, dict) or not body.get("config"):
            raise HubError(400, "config YAML text is required for auto-placement submit")
        plan = self.preview_placement(session, {
            "config": body.get("config"),
            "target_node": body.get("target_node"),
        })
        chosen = plan.get("selected_node")
        if not chosen:
            reasons = "; ".join(f"{r['node_id']}: {r['reason']}" for r in plan.get("rejected", []))
            raise HubError(422, f"No eligible compute node found ({reasons or 'no online nodes'})")
        result = self.proxy_node_request(session, chosen, "POST", "/submit", {}, body)
        return {**result, "selected_node": chosen, "placement": plan}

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

    def _resolve_member_scope(self, node: dict, username: str, *, expected_uid: int | None = None) -> dict:
        last_info = node.get("last_info") if isinstance(node.get("last_info"), dict) else {}
        if last_info.get("cloud_container"):
            return {"owner_name": username}
        binding = self.store.get_binding(username, node["node_id"], node["node_instance_id"])
        if binding and (expected_uid is None or binding["uid"] == expected_uid):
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
        if resolved.get("cloud_container"):
            return {"owner_name": username}
        if resolved.get("username") != username or not isinstance(resolved.get("uid"), int):
            raise HubError(403, f"Node {node['node_id']} returned an inconsistent identity for {username!r}")
        if expected_uid is not None and resolved["uid"] != expected_uid:
            raise HubError(403, f"UID mismatch on node {node['node_id']}: expected UID {expected_uid}, node has {resolved['uid']}")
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
        server_username = session.get("server_username") or session["username"]
        server_uid = session.get("server_uid")
        actor = f"{session['role']}:{session['username']}"
        raw_sub = str(subpath or "")
        if (
            "\\" in raw_sub
            or "\x00" in raw_sub
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_sub)
            or "%2e" in raw_sub.lower()
            or "%2f" in raw_sub.lower()
            or "%5c" in raw_sub.lower()
        ):
            raise HubError(400, "Invalid node subpath")
        raw_segments = raw_sub.lstrip("/").split("/")
        if any(seg in ("", ".", "..") for seg in raw_segments):
            raise HubError(400, "Path traversal or empty segment is forbidden in node subpath")
        parts = list(raw_segments)
        clean_sub = "/" + "/".join(parts)
        node_path = f"/api/v1{clean_sub}"

        # Strip any client-supplied owner_uid / owner_name — Hub is the sole authority.
        mine_only = str((query or {}).get("mine", "")).lower() in ("1", "true", "yes")
        owner_filter = str((query or {}).get("owner", "")).strip().lower()
        forwarded_query = {k: v for k, v in (query or {}).items() if k not in ("owner_uid", "owner_name", "mine", "owner")}

        if method == "GET":
            if not _is_allowed_node_get_path(parts):
                raise HubError(404, "Node endpoint not found")
            if parts == ["accounts", "resolve"]:
                self._require_admin(session)
            if len(parts) == 3 and parts[0] == "runs" and parts[2] == "priority-plan":
                self._require_admin(session)
            if mine_only and parts and parts[0] in ("runs", "queue", "tune", "status"):
                scope = self._resolve_member_scope(node, server_username, expected_uid=server_uid)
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
                if isinstance(data, dict):
                    if isinstance(data.get("runs"), list):
                        annotated = [
                            self._annotate_run(r, server_username=server_username, server_uid=server_uid, is_admin=is_admin)
                            for r in data["runs"]
                        ]
                        if owner_filter:
                            annotated = [r for r in annotated if owner_filter in str(r.get("owner_name") or "").lower()]
                        data = {**data, "runs": annotated, "total": len(annotated) if owner_filter else data.get("total", len(annotated))}
                    elif isinstance(data.get("searches"), list):
                        annotated = [
                            self._annotate_run(s, server_username=server_username, server_uid=server_uid, is_admin=is_admin)
                            for s in data["searches"]
                        ]
                        if owner_filter:
                            annotated = [r for r in annotated if owner_filter in str(r.get("owner_name") or "").lower()]
                        data = {**data, "searches": annotated}
                    elif len(parts) == 2 and parts[0] in ("runs", "tune"):
                        data = self._annotate_run(data, server_username=server_username, server_uid=server_uid, is_admin=is_admin)
                return data
            except NodeClientError as exc:
                raise HubError(exc.status, exc.message) from exc

        if method == "POST":
            if parts == ["submit"]:
                if node["status"] == "maintenance":
                    raise HubError(503, f"Node {node_id!r} is in maintenance mode and not accepting new submissions")
                # Always derive submitter UID/username from Hub session's linked server_uid/server_username.
                scope = self._resolve_member_scope(node, server_username, expected_uid=server_uid)
                payload = {
                    **{k: v for k, v in (body or {}).items() if k not in ("owner_uid", "owner_name")},
                    **scope,
                }
                try:
                    data, _ = request_node(
                        api_url=node["api_url"],
                        token=node["token"],
                        method="POST",
                        path=node_path,
                        expected_instance_id=node["node_instance_id"],
                        body=payload,
                        actor=actor,
                        timeout=60.0,
                        verify_tls=self.verify_tls,
                    )
                except NodeClientError as exc:
                    raise HubError(exc.status, exc.message) from exc
                self.store.record_audit(
                    actor=session["username"],
                    role=session["role"],
                    action="node.submit",
                    target_node=node_id,
                    target_run=data.get("run_id"),
                    detail={"project": payload.get("project"), "version": payload.get("version", "v1"), "server_username": server_username},
                )
                return data
            if parts == ["scheduler"]:
                self._require_admin(session)
            elif len(parts) == 3 and parts[0] == "tune" and parts[2] == "policy":
                run_id = parts[1]
                if not is_admin:
                    scope = self._resolve_member_scope(node, server_username, expected_uid=server_uid)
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
            elif len(parts) == 4 and parts[0] == "runs" and parts[2] == "actions":
                run_id, action = parts[1], parts[3]
                if action in _ADMIN_ONLY_ACTIONS:
                    self._require_admin(session)
                elif action not in _MEMBER_ALLOWED_ACTIONS:
                    raise HubError(400, f"Unsupported run action: {action}")
                elif not is_admin:
                    # Verify ownership on the node before forwarding any mutating action.
                    scope = self._resolve_member_scope(node, server_username, expected_uid=server_uid)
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
