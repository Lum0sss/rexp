"""Central Hub HTTP API server (headless; designed for CLI, Agents, and future Web UI)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import mimetypes
import os
from pathlib import Path, PureWindowsPath
import re
import select
import signal
import socket
import ssl
import sys
import threading
import time
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from rexp.hub.kernel.app import HubKernel, create_hub_kernel
from rexp.hub.kernel.contracts import err_envelope
from rexp.hub.kernel.host import HttpResponse, RouteError
from rexp.hub.kernel.sse import SSE_RESPONSE_HEADERS
from rexp.hub.service import HubError, HubService
from rexp.hub.store import HubStore
from rexp.version import __version__

_CHUNK_SIZE_RE = re.compile(rb"[0-9A-Fa-f]{1,8}")
_IPV6_HOST_RE = re.compile(r"^\[([0-9A-Fa-f:]+)\](?::(\d{1,5}))?$")
_HOSTNAME_HOST_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?|[A-Za-z0-9])(?::(\d{1,5}))?$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_TLS_HANDSHAKE_TIMEOUT_S = 10.0


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _parse_host_header(raw_host: str | None) -> tuple[str, int | None] | None:
    """Strictly parse an HTTP Host header into `(normalized_hostname, port_or_none)`."""
    if not raw_host:
        return None
    candidate = str(raw_host).strip()
    if not candidate or len(candidate) > 255:
        return None
    if any(
        ord(ch) < 32 or ord(ch) == 127
        or ch in (" ", "\t", "@", "/", "\\", "?", "#", "'", '"', "`", "$", ";", "|", "&", "<", ">")
        for ch in candidate
    ):
        return None

    m6 = _IPV6_HOST_RE.fullmatch(candidate)
    if m6:
        addr_str, port_str = m6.group(1), m6.group(2)
        try:
            norm_ip = str(ipaddress.IPv6Address(addr_str))
        except ValueError:
            return None
        if port_str is not None:
            port = int(port_str)
            if not (1 <= port <= 65535):
                return None
            return norm_ip, port
        return norm_ip, None

    mh = _HOSTNAME_HOST_RE.fullmatch(candidate)
    if not mh:
        return None
    host_part, port_str = mh.group(1).lower(), mh.group(2)
    labels = host_part.split(".")
    for lbl in labels:
        if not lbl or len(lbl) > 63 or lbl.startswith("-") or lbl.endswith("-"):
            return None
    port: int | None = None
    if port_str is not None:
        port = int(port_str)
        if not (1 <= port <= 65535):
            return None
    try:
        norm_ip = str(ipaddress.IPv4Address(host_part))
        return norm_ip, port
    except ValueError:
        return host_part, port


def _collect_allowed_hosts(
    bind_host: str,
    manifest: Mapping[str, Any] | None = None,
    extra_allowed: list[str] | tuple[str, ...] | None = None,
) -> set[tuple[str, int | None]]:
    """Collect explicit allowed `(hostname, optional_port)` entries from bind host, config, and env."""
    entries: list[str] = []
    clean_bind = str(bind_host or "").strip()
    if clean_bind and clean_bind not in ("0.0.0.0", "::", "[::]"):
        entries.append(clean_bind)
    if extra_allowed:
        entries.extend(str(x).strip() for x in extra_allowed if str(x).strip())
    if isinstance(manifest, Mapping):
        for container in (manifest, manifest.get("server")):
            if isinstance(container, Mapping):
                raw_cfg = container.get("allowedHosts")
                if isinstance(raw_cfg, str):
                    entries.extend(p.strip() for p in raw_cfg.split(",") if p.strip())
                elif isinstance(raw_cfg, (list, tuple, set)):
                    entries.extend(str(p).strip() for p in raw_cfg if str(p).strip())
    env_raw = os.environ.get("REXP_ALLOWED_HOSTS", "").strip()
    if env_raw:
        entries.extend(p.strip() for p in env_raw.split(",") if p.strip())

    allowed: set[tuple[str, int | None]] = set()
    for item in entries:
        parsed = _parse_host_header(item)
        if parsed is not None:
            allowed.add(parsed)
    return allowed


def _is_host_allowed(
    parsed_host: tuple[str, int | None],
    allowed_entries: set[tuple[str, int | None]],
) -> bool:
    """Return True if Host is loopback, IPv4/IPv6 literal, bind host, or explicitly allowlisted."""
    hostname, port = parsed_host
    if hostname in _LOOPBACK_HOSTS:
        return True
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        pass
    if (hostname, None) in allowed_entries:
        return True
    if port is not None and (hostname, port) in allowed_entries:
        return True
    return False


def _origin_matches_host(
    raw_origin: str,
    parsed_host: tuple[str, int | None],
    *,
    effective_scheme: str,
) -> bool:
    """Verify `Origin` header matches the request `Host` (host & port)."""
    origin = str(raw_origin or "").strip()
    if not origin or origin.lower() == "null":
        return False
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False
    if parsed.username or parsed.password or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    if not parsed.hostname:
        return False
    try:
        origin_port = parsed.port
    except ValueError:
        return False
    if origin_port is None:
        origin_port = 443 if scheme == "https" else 80
    elif not (1 <= origin_port <= 65535):
        return False

    raw_origin_host = parsed.hostname.lower()
    try:
        origin_host = str(ipaddress.ip_address(raw_origin_host))
    except ValueError:
        origin_host = raw_origin_host

    host_name, explicit_host_port = parsed_host
    if explicit_host_port is not None:
        host_port = explicit_host_port
    else:
        host_port = 443 if effective_scheme == "https" else 80
    return origin_host == host_name and origin_port == host_port


def _warn_if_insecure_exposure(
    host: str,
    port: int,
    hub_kernel: HubKernel,
    *,
    stream: Any = None,
) -> bool:
    """Emit a prominent stderr warning when binding non-loopback with `auth.strategy: none`."""
    clean_host = str(host or "").strip().strip("[]").lower()
    if clean_host in _LOOPBACK_HOSTS:
        return False
    plugin_host = getattr(hub_kernel, "plugin_host", None)
    if plugin_host is None:
        return False
    if getattr(plugin_host, "active_auth_id", None) != "none":
        return False
    if getattr(plugin_host, "_auth_fail_closed_reason", None) is not None:
        return False
    out = stream if stream is not None else sys.stderr
    banner = (
        "\n"
        "========================================================================\n"
        f"[SECURITY WARNING] REXP Hub is bound to non-loopback '{host}:{port}'\n"
        "with auth.strategy='none' (unauthenticated admin access to /api/* & /mcp).\n"
        "Expose ONLY on a trusted private network, or place behind a TLS reverse\n"
        "proxy with `auth.strategy: forward-auth` and `REXP_ALLOWED_HOSTS`!\n"
        "========================================================================\n"
    )
    out.write(banner)
    out.flush()
    return True


_EXTRA_MIME_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

_FALLBACK_HTML = (
    "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'/>"
    "<title>REXP Lab Hub</title></head><body>"
    "<h1>REXP Lab Hub</h1>"
    "<p>Web UI bundle (<code>web/dist</code>) is not built in this checkout. "
    "Download the CI release artifact or build <code>web/</code> in GitHub Actions.</p>"
    "</body></html>"
).encode("utf-8")


def resolve_web_root() -> Path | None:
    """Locate the built SPA root (env override -> packaged hub/web -> repo web/dist)."""
    env_dir = os.environ.get("REXP_WEB_DIST", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    pkg_web = Path(__file__).resolve().parent / "web"
    candidates.append(pkg_web)
    repo_dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    candidates.append(repo_dist)
    for root in candidates:
        if (root / "index.html").is_file():
            return root.resolve()
    return None


def _content_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME_TYPES:
        return _EXTRA_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


class HubApi:
    def __init__(self, service: HubService):
        self.service = service

    def dispatch(self, method: str, pathname: str, query: dict, body: dict, *, token: str = "") -> dict:
        if pathname == "/api/v1/hub/health" and method == "GET":
            return {"status": "ok", "platform_version": __version__, "api_version": 1}

        if pathname == "/api/v1/hub/auth/login" and method == "POST":
            return self.service.login(str(body.get("username", "")), str(body.get("password", "")))

        if pathname == "/api/v1/hub/auth/logout" and method == "POST":
            return self.service.logout(token)

        if pathname == "/api/v1/hub/nodes/join" and method == "POST":
            return self.service.join_node(
                join_token=str(body.get("join_token", "")),
                api_url=str(body.get("api_url", "")),
                node_token=str(body.get("token", "")),
                node_id=body.get("node_id"),
                description=str(body.get("description", "")),
            )

        session = self.service.authenticate(token)

        if pathname == "/api/v1/hub/auth/me" and method == "GET":
            return session

        if pathname == "/api/v1/hub/auth/password" and method == "POST":
            return self.service.change_own_password(
                session,
                str(body.get("old_password", "")),
                str(body.get("new_password", "")),
            )

        if pathname == "/api/v1/hub/auth/mcp-token":
            if method == "GET":
                return self.service.get_my_mcp_token(session)
            if method == "POST":
                if body.get("action") == "revoke":
                    return self.service.revoke_my_mcp_token(session)
                return self.service.create_my_mcp_token(
                    session,
                    ttl_days=float(body.get("ttl_days", 365.0)),
                )
            if method == "DELETE":
                return self.service.revoke_my_mcp_token(session)

        if pathname == "/api/v1/hub/notifications/me":
            if method == "GET":
                return self.service.get_my_notifications(session)
            if method == "POST":
                return self.service.update_my_notifications(session, body)

        if pathname == "/api/v1/hub/notifications/test" and method == "POST":
            return self.service.test_my_notification(
                session,
                str(body.get("channel", "")),
                override_cfg=body.get("config") if isinstance(body.get("config"), dict) else None,
            )

        if pathname == "/api/v1/hub/settings/smtp":
            if method == "GET":
                return self.service.get_smtp_settings(session)
            if method == "POST":
                return self.service.update_smtp_settings(session, body)

        if pathname == "/api/v1/hub/overview" and method == "GET":
            include_res = query.get("resources", "1") != "0"
            force = str(query.get("fresh", "")).lower() in ("1", "true", "yes")
            return self.service.cluster_overview(session, include_resources=include_res, force_refresh=force)

        if pathname == "/api/v1/hub/runs" and method == "GET":
            mine = str(query.get("mine", "")).lower() in ("1", "true", "yes")
            return self.service.cluster_runs(
                session,
                status=query.get("status", "all"),
                search=query.get("search", ""),
                owner=query.get("owner", ""),
                limit_per_node=int(query.get("limit_per_node", "20")),
                mine=mine,
            )

        if pathname == "/api/v1/hub/queue" and method == "GET":
            mine = str(query.get("mine", "")).lower() in ("1", "true", "yes")
            return self.service.cluster_queue(
                session,
                search=query.get("search", ""),
                owner=query.get("owner", ""),
                limit_per_node=int(query.get("limit_per_node", "50")),
                mine=mine,
            )

        if pathname == "/api/v1/hub/tune" and method == "GET":
            mine = str(query.get("mine", "")).lower() in ("1", "true", "yes")
            return self.service.cluster_tune_searches(
                session,
                owner=query.get("owner", ""),
                mine=mine,
            )

        if pathname == "/api/v1/hub/placement/preview" and method == "POST":
            return self.service.preview_placement(session, body)

        if pathname == "/api/v1/hub/submit" and method == "POST":
            return self.service.submit_auto(session, body)

        if pathname == "/api/v1/hub/join-tokens" and method == "POST":
            return self.service.create_join_token(
                session,
                hub_url=body.get("hub_url"),
                ttl_seconds=float(body.get("ttl_seconds", 900.0)),
                node_id_hint=body.get("node_id"),
                node_host=body.get("node_host"),
                node_port=int(body["node_port"]) if body.get("node_port") else None,
                auto_start=bool(body.get("auto_start", False)),
                description=str(body.get("description", "")),
            )

        if pathname == "/api/v1/hub/nodes":
            if method == "GET":
                return self.service.list_nodes()
            if method == "POST":
                return self.service.register_node(
                    session,
                    api_url=str(body.get("api_url", "")),
                    token=str(body.get("token", "")),
                    node_id=body.get("node_id"),
                    description=str(body.get("description", "")),
                    connection_code=body.get("connection_code"),
                )

        if pathname == "/api/v1/hub/users":
            if method == "GET":
                return self.service.list_users(session)
            if method == "POST":
                raw_uid = body.get("server_uid")
                uid_val = int(raw_uid) if raw_uid not in (None, "") else None
                return self.service.create_user(
                    session,
                    str(body.get("username", "")),
                    str(body.get("password", "")),
                    role=str(body.get("role", "member")),
                    server_username=body.get("server_username"),
                    server_uid=uid_val,
                )

        parts = [p for p in pathname.strip("/").split("/") if p]
        if len(parts) == 5 and parts[:4] == ["api", "v1", "hub", "users"] and method == "POST":
            target_user = parts[4]
            raw_uid = body.get("server_uid")
            clear_uid = "server_uid" in body and raw_uid in (None, "")
            uid_val = int(raw_uid) if raw_uid not in (None, "") else None
            return self.service.update_user(
                session,
                target_user,
                new_username=body.get("new_username"),
                password=body.get("password") or None,
                role=body.get("role"),
                server_username=body.get("server_username"),
                server_uid=uid_val,
                clear_server_uid=clear_uid,
                enabled=body.get("enabled"),
            )

        if pathname == "/api/v1/hub/audit" and method == "GET":
            self.service._require_admin(session)
            limit = int(query.get("limit", "100"))
            return {"entries": self.service.store.list_audit(limit=limit)}

        # /api/v1/hub/nodes/<node_id>...
        if len(parts) >= 5 and parts[:4] == ["api", "v1", "hub", "nodes"]:
            node_id = parts[4]
            if len(parts) == 5 and method == "DELETE":
                return self.service.remove_node(session, node_id)
            if len(parts) == 6 and parts[5] == "status" and method == "POST":
                return self.service.set_node_status(session, node_id, str(body.get("status", "")))
            if len(parts) == 6 and parts[5] == "deploy":
                if method == "GET":
                    return self.service.get_node_deploy_info(session, node_id, query)
                if method == "POST":
                    return self.service.manage_node_deploy(session, node_id, body)
            if len(parts) >= 6:
                subpath = "/" + "/".join(parts[5:])
                return self.service.proxy_node_request(session, node_id, method, subpath, query, body)

        raise HubError(404, "Hub endpoint not found")


def make_hub_server(
    hub_dir: str,
    host: str = "127.0.0.1",
    port: int = 8800,
    *,
    admin_ttl_seconds: float | None = None,
    verify_tls: bool = True,
    config_path: str | Path | None = None,
    kernel_config: dict | None = None,
    plugins_config_path: str | Path | None = None,
    mock_mode: bool = False,
    monitoring_mode: str | None = None,
    standby_grace_s: float | None = None,
    sse_coalesce_ms: int = 1500,
    sse_heartbeat_ms: int = 20000,
    stall_threshold_ms: int | None = None,
    sqlite_path: str | Path | None = None,
    kernel: HubKernel | None = None,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
):
    store = HubStore(hub_dir)
    kwargs = {"verify_tls": verify_tls}
    if admin_ttl_seconds is not None:
        kwargs["admin_ttl_seconds"] = admin_ttl_seconds
    service = HubService(store, **kwargs)
    app = HubApi(service)
    default_telemetry_db = sqlite_path if sqlite_path is not None else (Path(hub_dir) / "telemetry.db")
    hub_kernel = kernel or create_hub_kernel(
        config_path=config_path,
        config_dict=kernel_config,
        plugins_config_path=plugins_config_path,
        mock_mode=mock_mode,
        monitoring_mode=monitoring_mode,
        standby_grace_s=standby_grace_s,
        sqlite_path=default_telemetry_db,
        coalesce_ms=sse_coalesce_ms,
        heartbeat_ms=sse_heartbeat_ms,
        stall_threshold_ms=stall_threshold_ms,
    )
    sse_sock_lock = threading.Lock()
    active_sse_sockets: set[socket.socket] = set()

    class Handler(BaseHTTPRequestHandler):
        server_version = "REXP-Hub/2"

        def setup(self) -> None:
            self._tls_handshake_failed = False
            if isinstance(self.request, ssl.SSLSocket):
                try:
                    self.request.settimeout(_TLS_HANDSHAKE_TIMEOUT_S)
                    self.request.do_handshake()
                except (ssl.SSLError, TimeoutError, socket.timeout, OSError):
                    self._tls_handshake_failed = True
                    return
            super().setup()

        def handle(self) -> None:
            if getattr(self, "_tls_handshake_failed", False):
                return
            super().handle()

        def finish(self) -> None:
            if getattr(self, "_tls_handshake_failed", False):
                return
            super().finish()

        def log_message(self, *_):
            pass  # Never log bearer tokens or credentials.

        def respond(self, code: int, value: dict, *, close_connection: bool = False):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            if close_connection:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def _drain_small_unread_body(self) -> None:
            """Drain small unread request bodies before sending an early error to avoid TCP RST."""
            if getattr(self, "_body_consumed", False):
                return
            if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
                return
            if self.headers.get("Transfer-Encoding"):
                return
            cl_raw = (self.headers.get("Content-Length") or "").strip()
            try:
                size = int(cl_raw) if cl_raw else 0
            except ValueError:
                return
            if 0 < size <= 65536:
                try:
                    self.connection.settimeout(1.0)
                    self.rfile.read(size)
                    self._body_consumed = True
                except OSError:
                    pass

        def respond_bytes(self, code: int, payload: bytes, content_type: str, cache_control: str = "no-store"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", cache_control)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def respond_http_response(self, resp: HttpResponse) -> None:
            if isinstance(resp.body, (bytes, bytearray)):
                data = bytes(resp.body)
            elif isinstance(resp.body, str):
                data = resp.body.encode("utf-8")
            elif resp.body is None:
                data = b""
            else:
                data = json.dumps(resp.body, ensure_ascii=False, allow_nan=False).encode("utf-8")

            self.send_response(resp.status)
            if resp.status != 204:
                if resp.content_type:
                    self.send_header("Content-Type", resp.content_type)
                self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", resp.cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            for hdr_k, hdr_v in resp.headers.items():
                self.send_header(hdr_k, hdr_v)
            self.end_headers()
            if resp.status != 204 and data:
                self.wfile.write(data)

        def _handle_sse_stream(self) -> None:
            auth_ctx = hub_kernel.plugin_host.authenticate(self.headers)
            if auth_ctx is None:
                self.respond(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401))
                return
            self.send_response(200)
            for hdr_k, hdr_v in SSE_RESPONSE_HEADERS:
                self.send_header(hdr_k, hdr_v)
            self.end_headers()
            self.close_connection = True
            # Finite write timeout prevents slow/stalled clients from pinning server threads forever
            try:
                self.connection.settimeout(15.0)
            except OSError:
                pass
            with sse_sock_lock:
                active_sse_sockets.add(self.connection)
            client = hub_kernel.sse_hub.subscribe()
            heartbeat_s = hub_kernel.sse_hub.heartbeat_s
            poll_s = min(0.2, heartbeat_s)
            last_sent = time.monotonic()
            is_tls = isinstance(self.connection, ssl.SSLSocket)

            def _peer_closed() -> bool:
                # SSLSocket does not support MSG_PEEK reliably (raises ValueError on some Python/OpenSSL builds)
                if is_tls:
                    return False
                try:
                    rlist, _, xlist = select.select([self.connection], [], [self.connection], 0)
                    if xlist:
                        return True
                    if rlist:
                        peek = self.connection.recv(1, socket.MSG_PEEK)
                        if not peek:
                            return True
                except (OSError, ValueError):
                    return True
                return False

            try:
                while True:
                    alive, frame = client.get_frame(timeout=poll_s)
                    if not alive:
                        break
                    if frame is not None:
                        self.wfile.write(frame)
                        self.wfile.flush()
                        last_sent = time.monotonic()
                        continue
                    if _peer_closed():
                        break
                    if (time.monotonic() - last_sent) >= heartbeat_s:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        last_sent = time.monotonic()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout, OSError):
                pass
            finally:
                with sse_sock_lock:
                    active_sse_sockets.discard(self.connection)
                hub_kernel.sse_hub.unsubscribe(client)

        def _effective_scheme(self) -> str:
            raw_proto = str(self.headers.get("X-Forwarded-Proto") or "").split(",", 1)[0].strip().lower()
            if raw_proto in ("http", "https"):
                return raw_proto
            return "https" if isinstance(self.connection, ssl.SSLSocket) else "http"

        def _check_host_allowlist(self) -> tuple[str, int | None]:
            parsed_host = _parse_host_header(self.headers.get("Host"))
            if parsed_host is None:
                raise RouteError(403, "Invalid or missing Host header", code="FORBIDDEN")
            allowed = _collect_allowed_hosts(
                host,
                hub_kernel.registry.get_manifest(),
                allowed_hosts,
            )
            if not _is_host_allowed(parsed_host, allowed):
                raise RouteError(403, "Host header is not allowed", code="FORBIDDEN")
            return parsed_host

        def _check_kernel_security(self) -> None:
            """Enforce Host allowlist (DNS rebinding) + CSRF Origin/Sec-Fetch-Site/Content-Type."""
            parsed_host = self._check_host_allowlist()
            if self.command in _SAFE_HTTP_METHODS:
                return

            sec_fetch_site = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                raise RouteError(403, "Cross-site requests are forbidden", code="FORBIDDEN")

            raw_origin = self.headers.get("Origin")
            if raw_origin is not None and str(raw_origin).strip():
                if not _origin_matches_host(
                    raw_origin,
                    parsed_host,
                    effective_scheme=self._effective_scheme(),
                ):
                    raise RouteError(403, "Cross-origin requests are forbidden", code="FORBIDDEN")

            te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
            cl_raw = (self.headers.get("Content-Length") or "").strip()
            has_body = "chunked" in te
            if not has_body and cl_raw:
                try:
                    has_body = int(cl_raw) > 0
                except ValueError:
                    has_body = True
            if has_body:
                ct_raw = (self.headers.get("Content-Type") or "").strip()
                media_type = ct_raw.split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    raise RouteError(
                        415,
                        "Unsupported Media Type: expected application/json",
                        code="UNSUPPORTED_MEDIA_TYPE",
                    )

        def _read_raw_body(self, max_size: int = 1024 * 1024) -> bytes:
            if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
                return b""
            te_raw = (self.headers.get("Transfer-Encoding") or "").strip().lower()
            te_tokens = [t.strip() for t in te_raw.split(",") if t.strip()]
            if te_tokens:
                if te_tokens != ["chunked"]:
                    raise ValueError("Unsupported Transfer-Encoding")
                if self.headers.get("Content-Length") is not None:
                    raise ValueError("Conflicting Transfer-Encoding and Content-Length")
                chunks: list[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline(65536)
                    if not line:
                        raise ValueError("Incomplete chunked body")
                    if not line.endswith(b"\r\n"):
                        raise ValueError("Invalid chunked framing")
                    size_token = line[:-2].split(b";", 1)[0].strip()
                    if not _CHUNK_SIZE_RE.fullmatch(size_token):
                        raise ValueError("Invalid chunk size")
                    chunk_len = int(size_token, 16)
                    if chunk_len == 0:
                        while True:
                            trailer = self.rfile.readline(65536)
                            if not trailer:
                                raise ValueError("Incomplete chunked trailer")
                            if trailer == b"\r\n":
                                break
                            if not trailer.endswith(b"\r\n"):
                                raise ValueError("Invalid chunked trailer")
                        break
                    if total + chunk_len > max_size:
                        raise ValueError("Invalid request size")
                    data = self.rfile.read(chunk_len)
                    if len(data) != chunk_len:
                        raise ValueError("Incomplete chunked body")
                    crlf = self.rfile.read(2)
                    if crlf != b"\r\n":
                        raise ValueError("Invalid chunk terminator")
                    chunks.append(data)
                    total += chunk_len
                self._body_consumed = True
                return b"".join(chunks)
            size = int(self.headers.get("Content-Length", "0") or "0")
            if not 0 <= size <= max_size:
                raise ValueError("Invalid request size")
            if size == 0:
                self._body_consumed = True
                return b""
            data = self.rfile.read(size)
            self._body_consumed = True
            return data

        def _read_json_body(self, clean_path: str) -> dict:
            if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
                self._body_consumed = True
                return {}
            size = int(self.headers.get("Content-Length", "0") or "0")
            max_size = 80 * 1024 * 1024 if clean_path.endswith("/submit") else 1024 * 1024
            if self.headers.get("Transfer-Encoding") or not 0 <= size <= max_size:
                raise ValueError("Invalid request size")
            if size == 0:
                self._body_consumed = True
                return {}
            raw = self.rfile.read(size) or b"{}"
            self._body_consumed = True
            body = json.loads(raw, parse_constant=_reject_json_constant)
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            return body

        def try_serve_web(self, raw_path: str, clean_path: str) -> bool:
            if (
                self.command != "GET"
                or clean_path.startswith("/api/")
                or clean_path == "/mcp"
                or clean_path.startswith("/mcp/")
            ):
                return False
            if (
                "%00" in raw_path.lower()
                or "\x00" in clean_path
                or "\\" in clean_path
                or raw_path.startswith("//")
                or clean_path.startswith("//")
            ):
                raise RouteError(400, "Invalid static asset path", code="INVALID_PATH")
            rel = clean_path.lstrip("/") or "index.html"
            if _WIN_DRIVE_RE.match(rel) or PureWindowsPath(rel).drive:
                raise RouteError(400, "Invalid static asset path", code="INVALID_PATH")
            web_root = resolve_web_root()
            if web_root is None:
                if clean_path in ("/", "/index.html"):
                    self.respond_bytes(200, _FALLBACK_HTML, "text/html; charset=utf-8", "no-store")
                    return True
                return False
            candidate = (web_root / rel).resolve()
            if candidate.is_relative_to(web_root) and candidate.is_file():
                is_hashed_asset = clean_path.startswith("/assets/")
                cache = "public, max-age=31536000, immutable" if is_hashed_asset else "no-store"
                self.respond_bytes(200, candidate.read_bytes(), _content_type_for(candidate), cache)
                return True
            if clean_path in ("/", "/index.html"):
                index_file = web_root / "index.html"
                self.respond_bytes(200, index_file.read_bytes(), "text/html; charset=utf-8", "no-store")
                return True
            return False

        def handle_request(self):
            self.connection.settimeout(30)
            self._body_consumed = False
            raw_path = self.path.split("?", 1)[0].split("#", 1)[0]
            parsed = urlsplit(self.path)
            clean_path = unquote(raw_path if raw_path.startswith("//") else parsed.path)

            if self.command == "OPTIONS" and (clean_path.startswith("/api/") or clean_path == "/mcp"):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Methods", "GET,POST,PUT,PATCH,DELETE,OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type,Authorization,Mcp-Session-Id")
                self.send_header("Access-Control-Expose-Headers", "Mcp-Session-Id")
                self.end_headers()
                return

            if clean_path == "/api/healthz" and self.command == "GET":
                self.respond(200, hub_kernel.healthz())
                return

            try:
                if clean_path == "/api/stream" and self.command == "GET":
                    self._check_host_allowlist()
                    self._handle_sse_stream()
                    return

                if self.try_serve_web(raw_path, clean_path):
                    return

                values = parse_qs(parsed.query, keep_blank_values=True)
                if any(len(v) != 1 for v in values.values()):
                    raise ValueError("Duplicate query parameters")
                query = {k: v[0] for k, v in values.items()}

                is_kernel_route = (
                    clean_path in ("/api/me", "/api/plugins", "/mcp")
                    or clean_path.startswith("/api/plugins/")
                    or clean_path.startswith("/api/ai/")
                )

                # Open Micro-Kernel unified routes (`/api/me`, `/api/plugins*`, `/api/ai/*`, `/mcp`)
                if is_kernel_route:
                    self._check_kernel_security()
                    auth_ctx = hub_kernel.plugin_host.authenticate(self.headers)
                    if auth_ctx is None:
                        self._drain_small_unread_body()
                        self.respond(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401), close_connection=not self._body_consumed)
                        return
                    if clean_path == "/mcp":
                        raw_body = self._read_raw_body() if self.command == "POST" else None
                        body = {}
                    else:
                        raw_body = None
                        body = self._read_json_body(clean_path)
                    req_meta = {
                        "scheme": "https" if isinstance(self.connection, ssl.SSLSocket) else "http",
                        "port": getattr(self.server, "server_port", None),
                    }
                    handled, payload = hub_kernel.router.dispatch(
                        self.command,
                        clean_path,
                        query=query,
                        body=body,
                        raw_body=raw_body,
                        headers=dict(self.headers.items()),
                        user=auth_ctx,
                        meta=req_meta,
                    )
                    if not handled:
                        self.respond(404, err_envelope("NOT_FOUND", f"Not found: {self.command} {clean_path}", status=404))
                        return
                    if isinstance(payload, HttpResponse):
                        self.respond_http_response(payload)
                        return
                    self.respond(200, payload if isinstance(payload, dict) else {"data": payload})
                    return

                body = self._read_json_body(clean_path)
                # Legacy `/api/v1/hub/*` routes preserved for backward compatibility
                auth = self.headers.get("Authorization", "")
                token = auth[7:] if auth.startswith("Bearer ") else ""
                result = app.dispatch(
                    self.command,
                    clean_path,
                    query,
                    body,
                    token=token,
                )
                self.respond(200, result)
            except RouteError as exc:
                self._drain_small_unread_body()
                self.respond(
                    exc.status,
                    err_envelope(exc.code, exc.message, status=exc.status, details=exc.details),
                    close_connection=not self._body_consumed,
                )
            except HubError as exc:
                self._drain_small_unread_body()
                self.respond(exc.status, {"error": exc.message}, close_connection=not self._body_consumed)
            except PermissionError as exc:
                self._drain_small_unread_body()
                self.respond(403, {"error": str(exc) or "Operation not permitted"}, close_connection=not self._body_consumed)
            except FileNotFoundError as exc:
                self._drain_small_unread_body()
                self.respond(404, {"error": str(exc) or "Resource not found"}, close_connection=not self._body_consumed)
            except (ValueError, KeyError, TypeError) as exc:
                self._drain_small_unread_body()
                self.respond(400, {"error": str(exc)}, close_connection=not self._body_consumed)
            except Exception:
                self._drain_small_unread_body()
                self.respond(500, {"error": "Hub internal error; inspect service logs"}, close_connection=not self._body_consumed)

        do_GET = handle_request
        do_POST = handle_request
        do_PUT = handle_request
        do_PATCH = handle_request
        do_DELETE = handle_request
        do_OPTIONS = handle_request

    class HubHTTPServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def server_close(self) -> None:
            try:
                hub_kernel.stop()
            except Exception:
                pass
            with sse_sock_lock:
                open_socks = list(active_sse_sockets)
                active_sse_sockets.clear()
            for sock in open_socks:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            try:
                service.stop_poller()
            except Exception:
                pass
            super().server_close()

    server = HubHTTPServer((host, port), Handler)
    server._hub_store = store  # type: ignore[attr-defined]
    server._hub_service = service  # type: ignore[attr-defined]
    server._hub_kernel = hub_kernel  # type: ignore[attr-defined]
    return server


def serve_hub(
    hub_dir: str,
    host: str = "127.0.0.1",
    port: int = 8800,
    *,
    cert: str | None = None,
    key: str | None = None,
    allow_http: bool = False,
    verify_tls: bool = True,
    config_path: str | None = None,
    plugins_config_path: str | None = None,
    mock_mode: bool = False,
    monitoring_mode: str = "on-demand",
    standby_grace_s: float = 15.0,
) -> None:
    if host not in ("localhost", "127.0.0.1", "::1") and not cert and not allow_http:
        raise ValueError("Non-loopback binding requires TLS or --allow-http for an explicitly trusted private network")
    if bool(cert) != bool(key):
        raise ValueError("Provide both --tls-cert and --tls-key")
    server = make_hub_server(
        hub_dir,
        host,
        port,
        verify_tls=verify_tls,
        config_path=config_path,
        plugins_config_path=plugins_config_path,
        mock_mode=mock_mode,
        monitoring_mode=monitoring_mode,
        standby_grace_s=standby_grace_s,
    )
    if cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(
            server.socket,
            server_side=True,
            do_handshake_on_connect=False,
        )
    _warn_if_insecure_exposure(host, server.server_port, server._hub_kernel)
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _handle_term(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, _handle_term)
    server._hub_service.start_poller()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server._hub_service.stop_poller()
        server.server_close()
        server._hub_store.close()
