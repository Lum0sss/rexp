"""Central Hub HTTP API server (HTTP/1.1 keep-alive, TLS, SSE, Streamable MCP, and SPA)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
import mimetypes
import os
from pathlib import Path, PureWindowsPath
import re
import selectors
import signal
import socket
import ssl
import sys
import tempfile
import threading
import time
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from rexp.hub.kernel.app import HubKernel, create_hub_kernel
from rexp.hub.kernel.contracts import err_envelope, parse_strict_bool, parse_strict_int
from rexp.hub.kernel.contracts import parse_strict_bool
from rexp.hub.kernel.host import HttpResponse, RouteError, authenticate_hub_request
from rexp.hub.kernel.sse import SSE_RESPONSE_HEADERS, SseCapacityError, format_sse_ping
from rexp.hub.plugins.auth.forward_auth import _is_peer_trusted, _parse_trusted_proxies
from rexp.hub.plugins.modules.jobs import (
    STAGE_DOWNLOAD_TOKEN_RE,
    check_stage_head,
    close_stage_download_server_for_host,
    ensure_stage_download_server,
    get_stage_store,
    handle_stage_download,
)
from rexp.hub.service import HubError, HubService
from rexp.hub.store import HubStore
from rexp.version import __version__

_LOG = logging.getLogger("rexp.hub.http_api")

_CHUNK_SIZE_RE = re.compile(rb"[0-9A-Fa-f]{1,8}")
_CONTENT_LENGTH_RE = re.compile(r"^[0-9]{1,12}$")
_IPV6_HOST_RE = re.compile(r"^\[([0-9A-Fa-f:]+)\](?::(\d{1,5}))?$")
_HOSTNAME_HOST_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?|[A-Za-z0-9])(?::(\d{1,5}))?$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_TLS_HANDSHAKE_TIMEOUT_S = 10.0
_MAX_CONNECTIONS = 256
_MAX_CHUNKED_TRAILER_LINES = 32
_MAX_CHUNKED_TRAILER_BYTES = 16384
_MAX_SUBMIT_BODY_BYTES = 80 * 1024 * 1024
_STAGE_BINARY_CONTENT_TYPES = frozenset({"application/gzip", "application/x-tar", "application/octet-stream"})
_STAGE_DOWNLOAD_PATH_RE = re.compile(r"^/api/plugins/jobs/stages/([^/]+)/download$")
_STAGE_HEAD_PATH_RE = re.compile(r"^/api/plugins/jobs/stages/([^/]+)$")
_STAGE_STREAM_CHUNK_BYTES = 65536
_SINGLETON_SECURITY_HEADERS = (
    "Host",
    "Origin",
    "Authorization",
    "Sec-Fetch-Site",
    "Content-Length",
    "Transfer-Encoding",
    "Mcp-Session-Id",
    "MCP-Protocol-Version",
    "X-Forwarded-Proto",
)
_SECRET_TRACE_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)


class _BadFramingError(ValueError):
    """Malformed HTTP framing or partial request body requiring immediate connection close."""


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
    raw_manifest_hosts: tuple[str, ...] | Mapping[str, Any] | None = None,
    extra_allowed: list[str] | tuple[str, ...] | None = None,
) -> set[tuple[str, int | None]]:
    """Collect explicit allowed `(hostname, optional_port)` entries from bind host, cached registry config, and env."""
    entries: list[str] = []
    clean_bind = str(bind_host or "").strip()
    if clean_bind and clean_bind not in ("0.0.0.0", "::", "[::]"):
        entries.append(clean_bind)
    if extra_allowed:
        entries.extend(str(x).strip() for x in extra_allowed if str(x).strip())
    if isinstance(raw_manifest_hosts, Mapping):
        for container in (raw_manifest_hosts, raw_manifest_hosts.get("server")):
            if isinstance(container, Mapping):
                raw_cfg = container.get("allowedHosts")
                if isinstance(raw_cfg, str):
                    entries.extend(p.strip() for p in raw_cfg.split(",") if p.strip())
                elif isinstance(raw_cfg, (list, tuple, set)):
                    entries.extend(str(p).strip() for p in raw_cfg if str(p).strip())
    elif raw_manifest_hosts:
        entries.extend(str(x).strip() for x in raw_manifest_hosts if str(x).strip())
    env_raw = os.environ.get("REXP_ALLOWED_HOSTS", "").strip()
    if env_raw:
        entries.extend(p.strip() for p in env_raw.split(",") if p.strip())

    allowed: set[tuple[str, int | None]] = set()
    for item in entries:
        parsed = _parse_host_header(item)
        if parsed is not None:
            allowed.add(parsed)
    return allowed


def _extract_bearer_token(raw_header: str | None) -> str:
    """Parse RFC 9110 case-insensitive `Bearer <token>` header value."""
    text = str(raw_header or "").strip()
    if not text:
        return ""
    parts = text.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def _is_host_allowed(
    parsed_host: tuple[str, int | None],
    allowed_entries: set[tuple[str, int | None]],
    *,
    allow_private_ip_literals: bool = False,
) -> bool:
    """Return True if Host is loopback, explicitly allowlisted, or (when wildcard-bound) a private/link-local IP."""
    hostname, port = parsed_host
    if hostname in _LOOPBACK_HOSTS:
        return True
    if (hostname, None) in allowed_entries:
        return True
    if port is not None and (hostname, port) in allowed_entries:
        return True
    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_loopback:
            return True
        if allow_private_ip_literals and (ip.is_private or ip.is_link_local):
            return True
        return False
    except ValueError:
        pass
    return False


def _origin_matches_host(
    raw_origin: str,
    parsed_host: tuple[str, int | None],
    *,
    effective_scheme: str,
) -> bool:
    """Verify `Origin` header matches the request `Host` (scheme, host, and port)."""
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
    if scheme != effective_scheme.lower():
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
        try:
            if (root / "index.html").is_file():
                return root.resolve()
        except OSError:
            continue
    return None


def _content_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME_TYPES:
        return _EXTRA_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _is_ipv6_bind_host(host: str) -> bool:
    clean = str(host or "").strip()
    if clean.startswith("[") and clean.endswith("]"):
        clean = clean[1:-1]
    try:
        return isinstance(ipaddress.ip_address(clean), ipaddress.IPv6Address)
    except ValueError:
        return False


def _normalize_bind_host(host: str) -> str:
    clean = str(host or "").strip()
    if clean.startswith("[") and clean.endswith("]"):
        return clean[1:-1]
    return clean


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
                limit_per_node=parse_strict_int(query.get("limit_per_node", "20"), "limit_per_node"),
                mine=mine,
            )

        if pathname == "/api/v1/hub/queue" and method == "GET":
            mine = str(query.get("mine", "")).lower() in ("1", "true", "yes")
            return self.service.cluster_queue(
                session,
                search=query.get("search", ""),
                owner=query.get("owner", ""),
                limit_per_node=parse_strict_int(query.get("limit_per_node", "50"), "limit_per_node"),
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
            raw_port = body.get("node_port")
            node_port = parse_strict_int(raw_port, "node_port") if raw_port not in (None, "") else None
            return self.service.create_join_token(
                session,
                hub_url=body.get("hub_url"),
                ttl_seconds=float(body.get("ttl_seconds", 900.0)),
                node_id_hint=body.get("node_id"),
                node_host=body.get("node_host"),
                node_port=node_port,
                auto_start=parse_strict_bool(body.get("auto_start"), "auto_start", default=False),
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
                uid_val = parse_strict_int(raw_uid, "server_uid") if raw_uid not in (None, "") else None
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
            uid_val = parse_strict_int(raw_uid, "server_uid") if raw_uid not in (None, "") else None
            enabled_val = parse_strict_bool(body.get("enabled"), "enabled") if body.get("enabled") is not None else None
            return self.service.update_user(
                session,
                target_user,
                new_username=body.get("new_username"),
                password=body.get("password") or None,
                role=body.get("role"),
                server_username=body.get("server_username"),
                server_uid=uid_val,
                clear_server_uid=clear_uid,
                enabled=enabled_val,
            )

        if pathname == "/api/v1/hub/audit" and method == "GET":
            self.service._require_admin(session)
            raw_limit = query.get("limit", "100")
            limit = max(1, min(1000, parse_strict_int(raw_limit, "limit")))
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
    max_connections: int = _MAX_CONNECTIONS,
):
    store = HubStore(hub_dir)
    kwargs = {"verify_tls": verify_tls}
    if admin_ttl_seconds is not None:
        kwargs["admin_ttl_seconds"] = admin_ttl_seconds
    service = HubService(store, **kwargs)
    app = HubApi(service)
    default_telemetry_db = sqlite_path if sqlite_path is not None else (Path(hub_dir) / "telemetry.db")
    try:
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
            hub_store=store,
        )
    except Exception:
        store.close()
        raise

    sock_lock = threading.Lock()
    active_sockets: set[socket.socket] = set()
    conn_sem = threading.BoundedSemaphore(max(4, int(max_connections)))
    bind_host = _normalize_bind_host(host)
    use_ipv6 = _is_ipv6_bind_host(bind_host)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 65.0
        server_version = "REXP-Hub/2"

        def setup(self) -> None:
            self._tls_handshake_failed = False
            self._headers_sent = False
            try:
                self.request.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            except OSError:
                pass
            if isinstance(self.request, ssl.SSLSocket):
                try:
                    self.request.settimeout(_TLS_HANDSHAKE_TIMEOUT_S)
                    self.request.do_handshake()
                    self.request.settimeout(self.timeout)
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

        def send_response(self, code: int, message: str | None = None) -> None:
            self._headers_sent = True
            super().send_response(code, message)

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
            self.close_connection = True
            if getattr(self, "_headers_sent", False):
                return
            payload = json.dumps(
                err_envelope("HTTP_ERROR", message or f"HTTP {code}", status=code),
                ensure_ascii=False,
            ).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if self.command != "HEAD" and code not in (204, 304) and not (100 <= code < 200):
                    self.wfile.write(payload)
                self.wfile.flush()
            except OSError:
                pass

        def handle_expect_100(self) -> bool:
            cl_all = self.headers.get_all("Content-Length") or []
            if len(cl_all) == 1 and _CONTENT_LENGTH_RE.fullmatch(cl_all[0].strip()):
                if int(cl_all[0].strip()) > _MAX_SUBMIT_BODY_BYTES:
                    self.send_error(413, "Payload Too Large")
                    return False
            self.send_response_only(100, "Continue")
            self.end_headers()
            try:
                self.wfile.flush()
            except OSError:
                return False
            return True

        def _suppress_body(self, code: int) -> bool:
            return self.command == "HEAD" or code in (204, 304) or (100 <= code < 200)

        def respond(self, code: int, value: dict, *, close_connection: bool = False):
            if getattr(self, "_headers_sent", False):
                return
            try:
                data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                _LOG.exception("Failed to serialize JSON response (code=%s): %s", code, exc)
                code = 500
                close_connection = True
                data = b'{"ok":false,"error":"Hub internal serialization error"}'
            try:
                self.send_response(code)
                if code not in (204, 304) and not (100 <= code < 200):
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if close_connection or self.close_connection:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                if not self._suppress_body(code) and data:
                    self.wfile.write(data)
                self.wfile.flush()
            except ConnectionError as exc:
                _LOG.debug(
                    "Client disconnected while writing JSON response (code=%s, %s: %s)",
                    code,
                    type(exc).__name__,
                    exc,
                )
                self.close_connection = True
                return

        def respond_bytes(
            self,
            code: int,
            payload: bytes,
            content_type: str,
            cache_control: str = "no-store",
            *,
            close_connection: bool = False,
        ):
            if getattr(self, "_headers_sent", False):
                return
            try:
                self.send_response(code)
                if code not in (204, 304) and not (100 <= code < 200):
                    if content_type:
                        self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", cache_control)
                self.send_header("X-Content-Type-Options", "nosniff")
                if close_connection or self.close_connection:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                if not self._suppress_body(code) and payload:
                    self.wfile.write(payload)
                self.wfile.flush()
            except ConnectionError as exc:
                _LOG.debug(
                    "Client disconnected while writing byte response (code=%s, %s: %s)",
                    code,
                    type(exc).__name__,
                    exc,
                )
                self.close_connection = True
                return

        def respond_http_response(self, resp: HttpResponse) -> None:
            if getattr(self, "_headers_sent", False):
                return
            if isinstance(resp.body, (bytes, bytearray)):
                data = bytes(resp.body)
            elif isinstance(resp.body, str):
                data = resp.body.encode("utf-8")
            elif resp.body is None:
                data = b""
            else:
                try:
                    data = json.dumps(resp.body, ensure_ascii=False, allow_nan=False).encode("utf-8")
                except (TypeError, ValueError) as exc:
                    _LOG.exception("Failed to serialize HttpResponse JSON body: %s", exc)
                    self.respond(500, {"ok": False, "error": "Hub internal serialization error"}, close_connection=True)
                    return

            custom_headers = {str(k).lower(): (str(k), str(v)) for k, v in (resp.headers or {}).items()}
            conn_val = custom_headers.get("connection", ("", ""))[1].strip().lower()
            want_close = self.close_connection or conn_val == "close"

            try:
                self.send_response(resp.status)
                no_entity_status = resp.status in (204, 304) or (100 <= resp.status < 200)
                if not no_entity_status:
                    if "content-type" not in custom_headers:
                        # Omit Content-Type on empty 202/204 responses or when explicitly empty
                        if resp.content_type and not (resp.status == 202 and len(data) == 0):
                            self.send_header("Content-Type", resp.content_type)
                    if "content-length" not in custom_headers:
                        self.send_header("Content-Length", str(len(data)))
                if "cache-control" not in custom_headers and resp.cache_control:
                    self.send_header("Cache-Control", resp.cache_control)
                if "x-content-type-options" not in custom_headers:
                    self.send_header("X-Content-Type-Options", "nosniff")
                for low_k, (orig_k, orig_v) in custom_headers.items():
                    if low_k == "connection":
                        continue
                    if no_entity_status and low_k in ("content-type", "content-length"):
                        continue
                    self.send_header(orig_k, orig_v)
                if want_close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                if not self._suppress_body(resp.status) and data:
                    self.wfile.write(data)
                self.wfile.flush()
            except ConnectionError as exc:
                _LOG.debug(
                    "Client disconnected while writing HttpResponse (status=%s, %s: %s)",
                    resp.status,
                    type(exc).__name__,
                    exc,
                )
                self.close_connection = True
                return

        def _read_exact(self, size: int) -> bytes:
            """Read exactly `size` bytes from rfile; raise _BadFramingError on short read / EOF."""
            chunks: list[bytes] = []
            remaining = size
            while remaining > 0:
                piece = self.rfile.read(remaining)
                if not piece:
                    self.close_connection = True
                    raise _BadFramingError("Incomplete request body")
                chunks.append(piece)
                remaining -= len(piece)
            return b"".join(chunks)

        def _drain_unread_body_or_close(self) -> None:
            """Drain small unread request bodies (restoring timeout) or force Connection: close."""
            if getattr(self, "_body_consumed", False):
                return
            if self.headers.get_all("Transfer-Encoding"):
                self.close_connection = True
                return
            cl_list = self.headers.get_all("Content-Length") or []
            if not cl_list:
                self._body_consumed = True
                return
            if len(cl_list) > 1:
                self.close_connection = True
                return
            cl_raw = cl_list[0].strip()
            if not _CONTENT_LENGTH_RE.fullmatch(cl_raw):
                self.close_connection = True
                return
            size = int(cl_raw)
            if size == 0:
                self._body_consumed = True
                return
            if size > 65536:
                self.close_connection = True
                return
            orig_timeout = None
            try:
                orig_timeout = self.connection.gettimeout()
                self.connection.settimeout(1.0)
                data = self._read_exact(size)
                if len(data) == size:
                    self._body_consumed = True
                else:
                    self.close_connection = True
            except (OSError, _BadFramingError):
                self.close_connection = True
            finally:
                try:
                    self.connection.settimeout(orig_timeout if orig_timeout is not None else self.timeout)
                except OSError:
                    pass

        def _validate_singleton_headers(self) -> None:
            """Reject duplicate security/framing headers or conflicting CL+TE with 400 Connection: close."""
            for hdr in _SINGLETON_SECURITY_HEADERS:
                vals = self.headers.get_all(hdr)
                if vals and len(vals) > 1:
                    self.close_connection = True
                    raise _BadFramingError(f"Duplicate {hdr} header is forbidden")
            cl_vals = self.headers.get_all("Content-Length") or []
            te_vals = self.headers.get_all("Transfer-Encoding") or []
            if cl_vals and te_vals:
                self.close_connection = True
                raise _BadFramingError("Conflicting Transfer-Encoding and Content-Length")
            if cl_vals:
                cl_text = cl_vals[0].strip()
                if not _CONTENT_LENGTH_RE.fullmatch(cl_text):
                    self.close_connection = True
                    raise _BadFramingError("Invalid Content-Length header")
            if te_vals:
                te_tokens = [t.strip().lower() for t in te_vals[0].split(",") if t.strip()]
                if te_tokens != ["chunked"]:
                    self.close_connection = True
                    raise _BadFramingError("Unsupported Transfer-Encoding")

        def _remote_addr(self) -> str | None:
            addr = getattr(self, "client_address", None)
            if isinstance(addr, (tuple, list)) and addr:
                return str(addr[0])
            return None

        def _is_trusted_proxy_peer(self) -> bool:
            fa_cfg = hub_kernel.registry.get_plugin_config("auth", "forward-auth") or {}
            try:
                trust_headers = parse_strict_bool(fa_cfg.get("trustProxyHeaders"), "trustProxyHeaders", default=False)
            except ValueError:
                return False
            if not trust_headers:
                return False
            trusted_nets = _parse_trusted_proxies(fa_cfg.get("trustedProxies"))
            return _is_peer_trusted(self._remote_addr(), trusted_nets)

        def _effective_scheme(self) -> str:
            if self._is_trusted_proxy_peer():
                raw_hdr = str(self.headers.get("X-Forwarded-Proto") or "")
                if any(ch in raw_hdr for ch in ("\r", "\n", "\x00")):
                    raise RouteError(400, "Invalid x-forwarded-proto header", code="BAD_REQUEST")
                raw_proto = raw_hdr.split(",", 1)[0].strip().lower()
                if raw_proto in ("http", "https"):
                    return raw_proto
            return "https" if isinstance(self.connection, ssl.SSLSocket) else "http"

        def _check_host_allowlist(self) -> tuple[str, int | None]:
            parsed_host = _parse_host_header(self.headers.get("Host"))
            if parsed_host is None:
                raise RouteError(403, "Invalid or missing Host header", code="FORBIDDEN")
            allowed = _collect_allowed_hosts(
                bind_host,
                hub_kernel.registry.get_allowed_hosts_raw(),
                allowed_hosts,
            )
            if not _is_host_allowed(
                parsed_host,
                allowed,
                allow_private_ip_literals=(bind_host in ("0.0.0.0", "::", "[::]")),
            ):
                raise RouteError(403, "Host header is not allowed", code="FORBIDDEN")
            return parsed_host

        def _check_kernel_security(self, norm_path: str = "") -> None:
            """Enforce Host allowlist (DNS rebinding) + CSRF Origin/Sec-Fetch-Site/Content-Type."""
            parsed_host = self._check_host_allowlist()
            if self.command in _SAFE_HTTP_METHODS:
                return

            sec_fetch_site = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site not in ("", "same-origin", "none"):
                raise RouteError(403, "Cross-site requests are forbidden", code="FORBIDDEN")

            raw_origin = self.headers.get("Origin")
            if raw_origin is not None:
                if not str(raw_origin).strip() or not _origin_matches_host(
                    raw_origin,
                    parsed_host,
                    effective_scheme=self._effective_scheme(),
                ):
                    raise RouteError(403, "Cross-origin requests are forbidden", code="FORBIDDEN")

            te_vals = self.headers.get_all("Transfer-Encoding") or []
            cl_vals = self.headers.get_all("Content-Length") or []
            has_body = bool(te_vals)
            if not has_body and cl_vals:
                has_body = int(cl_vals[0].strip()) > 0
            if has_body:
                ct_raw = (self.headers.get("Content-Type") or "").strip()
                media_type = ct_raw.split(";", 1)[0].strip().lower()
                allow_binary = self.command == "POST" and norm_path == "/api/plugins/jobs/stage"
                if media_type != "application/json" and not (
                    allow_binary and media_type in _STAGE_BINARY_CONTENT_TYPES
                ):
                    raise RouteError(
                        415,
                        "Unsupported Media Type: expected application/json",
                        code="UNSUPPORTED_MEDIA_TYPE",
                    )

        def _stream_binary_body_to_file(self, dst_path: Path, *, max_size: int) -> int:
            """Stream a binary HTTP request body (chunked or Content-Length) directly to disk."""
            te_vals = self.headers.get_all("Transfer-Encoding") or []
            total = 0
            with open(dst_path, "wb") as out_f:
                if te_vals:
                    while True:
                        line = self.rfile.readline(65536)
                        if not line:
                            self.close_connection = True
                            raise _BadFramingError("Incomplete chunked body")
                        if not line.endswith(b"\r\n"):
                            self.close_connection = True
                            raise _BadFramingError("Invalid chunked framing")
                        size_token = line[:-2].split(b";", 1)[0].strip()
                        if not _CHUNK_SIZE_RE.fullmatch(size_token):
                            self.close_connection = True
                            raise _BadFramingError("Invalid chunk size")
                        chunk_len = int(size_token, 16)
                        if chunk_len == 0:
                            trailer_lines = 0
                            trailer_bytes = 0
                            while True:
                                trailer = self.rfile.readline(4096)
                                if not trailer:
                                    self.close_connection = True
                                    raise _BadFramingError("Incomplete chunked trailer")
                                if trailer == b"\r\n":
                                    break
                                if not trailer.endswith(b"\r\n"):
                                    self.close_connection = True
                                    raise _BadFramingError("Invalid chunked trailer")
                                trailer_lines += 1
                                trailer_bytes += len(trailer)
                                if (
                                    trailer_lines > _MAX_CHUNKED_TRAILER_LINES
                                    or trailer_bytes > _MAX_CHUNKED_TRAILER_BYTES
                                ):
                                    self.close_connection = True
                                    raise _BadFramingError("Chunked trailers exceed safety limits")
                            break
                        if total + chunk_len > max_size:
                            self.close_connection = True
                            raise RouteError(
                                413,
                                f"Stage archive exceeds maximum size ({max_size} bytes)",
                                code="STAGE_TOO_LARGE",
                            )
                        rem = chunk_len
                        while rem > 0:
                            piece = self.rfile.read(min(rem, _STAGE_STREAM_CHUNK_BYTES))
                            if not piece:
                                self.close_connection = True
                                raise _BadFramingError("Incomplete request body")
                            out_f.write(piece)
                            rem -= len(piece)
                            total += len(piece)
                        crlf = self._read_exact(2)
                        if crlf != b"\r\n":
                            self.close_connection = True
                            raise _BadFramingError("Invalid chunk terminator")
                    self._body_consumed = True
                    return total

                cl_vals = self.headers.get_all("Content-Length") or []
                if not cl_vals:
                    self._body_consumed = True
                    return 0
                size = int(cl_vals[0].strip())
                if size < 0:
                    self.close_connection = True
                    raise _BadFramingError("Invalid request size")
                if size > max_size:
                    self.close_connection = True
                    raise RouteError(
                        413,
                        f"Stage archive exceeds maximum size ({max_size} bytes)",
                        code="STAGE_TOO_LARGE",
                    )
                rem = size
                while rem > 0:
                    piece = self.rfile.read(min(rem, _STAGE_STREAM_CHUNK_BYTES))
                    if not piece:
                        self.close_connection = True
                        raise _BadFramingError("Incomplete request body")
                    out_f.write(piece)
                    rem -= len(piece)
                    total += len(piece)
                self._body_consumed = True
                return total

        def _read_raw_body(self, max_size: int = 1024 * 1024) -> bytes:
            te_vals = self.headers.get_all("Transfer-Encoding") or []
            if te_vals:
                chunks: list[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline(65536)
                    if not line:
                        self.close_connection = True
                        raise _BadFramingError("Incomplete chunked body")
                    if not line.endswith(b"\r\n"):
                        self.close_connection = True
                        raise _BadFramingError("Invalid chunked framing")
                    size_token = line[:-2].split(b";", 1)[0].strip()
                    if not _CHUNK_SIZE_RE.fullmatch(size_token):
                        self.close_connection = True
                        raise _BadFramingError("Invalid chunk size")
                    chunk_len = int(size_token, 16)
                    if chunk_len == 0:
                        trailer_lines = 0
                        trailer_bytes = 0
                        while True:
                            trailer = self.rfile.readline(4096)
                            if not trailer:
                                self.close_connection = True
                                raise _BadFramingError("Incomplete chunked trailer")
                            if trailer == b"\r\n":
                                break
                            if not trailer.endswith(b"\r\n"):
                                self.close_connection = True
                                raise _BadFramingError("Invalid chunked trailer")
                            trailer_lines += 1
                            trailer_bytes += len(trailer)
                            if trailer_lines > _MAX_CHUNKED_TRAILER_LINES or trailer_bytes > _MAX_CHUNKED_TRAILER_BYTES:
                                self.close_connection = True
                                raise _BadFramingError("Chunked trailers exceed safety limits")
                        break
                    if total + chunk_len > max_size:
                        self.close_connection = True
                        raise _BadFramingError("Invalid request size")
                    data = self._read_exact(chunk_len)
                    crlf = self._read_exact(2)
                    if crlf != b"\r\n":
                        self.close_connection = True
                        raise _BadFramingError("Invalid chunk terminator")
                    chunks.append(data)
                    total += chunk_len
                self._body_consumed = True
                return b"".join(chunks)

            cl_vals = self.headers.get_all("Content-Length") or []
            if not cl_vals:
                self._body_consumed = True
                return b""
            size = int(cl_vals[0].strip())
            if not 0 <= size <= max_size:
                self.close_connection = True
                raise _BadFramingError("Invalid request size")
            if size == 0:
                self._body_consumed = True
                return b""
            data = self._read_exact(size)
            self._body_consumed = True
            return data

        def _read_json_body(self, clean_path: str) -> dict:
            if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
                self._drain_unread_body_or_close()
                return {}
            max_size = (
                _MAX_SUBMIT_BODY_BYTES
                if (clean_path.endswith("/submit") or clean_path == "/api/plugins/jobs/stage")
                else 1024 * 1024
            )
            raw = self._read_raw_body(max_size=max_size)
            if not raw:
                return {}
            body = json.loads(raw, parse_constant=_reject_json_constant)
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            return body

        def _handle_sse_stream(self) -> None:
            self._drain_unread_body_or_close()
            auth_ctx = authenticate_hub_request(
                hub_kernel.plugin_host,
                self.headers,
                remote_addr=self._remote_addr(),
                hub_store=store,
            )
            if auth_ctx is None:
                self.respond(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401), close_connection=True)
                return
            self.send_response(200)
            for hdr_k, hdr_v in SSE_RESPONSE_HEADERS:
                self.send_header(hdr_k, hdr_v)
            self.end_headers()
            self.wfile.flush()
            self.close_connection = True
            if self.command == "HEAD":
                return
            try:
                self.connection.settimeout(15.0)
            except OSError:
                pass
            try:
                client = hub_kernel.sse_hub.subscribe()
            except SseCapacityError as exc:
                self.respond(503, err_envelope("SSE_CAPACITY_EXCEEDED", str(exc), status=503), close_connection=True)
                return
            heartbeat_s = hub_kernel.sse_hub.heartbeat_s
            poll_s = min(0.2, heartbeat_s)
            last_sent = time.monotonic()
            is_tls = isinstance(self.connection, ssl.SSLSocket)
            sel = selectors.DefaultSelector()
            try:
                sel.register(self.connection, selectors.EVENT_READ)
            except (OSError, ValueError):
                sel.close()
                sel = None  # type: ignore[assignment]

            def _peer_closed() -> bool:
                if sel is None:
                    return False
                try:
                    events = sel.select(timeout=0)
                    if not events:
                        return False
                    if not is_tls:
                        peek = self.connection.recv(1, socket.MSG_PEEK)
                        return not peek
                    # On TLS, if socket became readable during server-push SSE, peer likely sent close_notify
                    orig_to = self.connection.gettimeout()
                    try:
                        self.connection.settimeout(0.0)
                        try:
                            chunk = self.connection.recv(1)
                            if not chunk:
                                return True
                        except ssl.SSLWantReadError:
                            return False
                        except (ssl.SSLError, OSError):
                            return True
                    finally:
                        try:
                            self.connection.settimeout(orig_to)
                        except OSError:
                            pass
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
                        self.wfile.write(format_sse_ping())
                        self.wfile.flush()
                        last_sent = time.monotonic()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout, OSError):
                pass
            finally:
                if sel is not None:
                    try:
                        sel.close()
                    except Exception:
                        pass
                hub_kernel.sse_hub.unsubscribe(client)

        def try_serve_web(self, raw_path: str, clean_path: str) -> bool:
            if (
                self.command not in ("GET", "HEAD")
                or clean_path == "/api"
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
            self._drain_unread_body_or_close()
            web_root = resolve_web_root()
            has_ext = "." in (Path(rel).name if rel else "")
            if web_root is None:
                if not has_ext or clean_path in ("/", "/index.html"):
                    self.respond_bytes(200, _FALLBACK_HTML, "text/html; charset=utf-8", "no-store")
                    return True
                self.respond(404, err_envelope("NOT_FOUND", f"Asset not found: {clean_path}", status=404))
                return True
            try:
                candidate = (web_root / rel).resolve()
            except OSError as exc:
                raise RouteError(400, "Invalid static asset path", code="INVALID_PATH") from exc
            if candidate.is_relative_to(web_root) and candidate.is_file():
                assets_dir = (web_root / "assets").resolve()
                is_hashed_asset = candidate.is_relative_to(assets_dir)
                cache = "public, max-age=31536000, immutable" if is_hashed_asset else "no-store"
                self.respond_bytes(200, candidate.read_bytes(), _content_type_for(candidate), cache)
                return True
            if not has_ext or clean_path in ("/", "/index.html"):
                index_file = web_root / "index.html"
                self.respond_bytes(200, index_file.read_bytes(), "text/html; charset=utf-8", "no-store")
                return True
            self.respond(404, err_envelope("NOT_FOUND", f"Asset not found: {clean_path}", status=404))
            return True

        def handle_request(self):
            self._headers_sent = False
            self._body_consumed = False
            try:
                self.connection.settimeout(self.timeout)
            except OSError:
                pass
            raw_path = self.path.split("?", 1)[0].split("#", 1)[0]
            parsed = urlsplit(self.path)
            raw_pathname = raw_path if raw_path.startswith("//") else parsed.path
            clean_path = unquote(raw_pathname)
            norm_path = clean_path.rstrip("/") or "/"
            raw_norm_path = raw_pathname.rstrip("/") or "/"

            try:
                self._validate_singleton_headers()
                self._check_host_allowlist()

                if self.command == "OPTIONS" and (norm_path.startswith("/api/") or norm_path == "/mcp"):
                    self._drain_unread_body_or_close()
                    self.send_response(204)
                    self.send_header("Access-Control-Allow-Methods", "GET,POST,PUT,PATCH,DELETE,OPTIONS")
                    self.send_header(
                        "Access-Control-Allow-Headers",
                        "Content-Type,Authorization,Mcp-Session-Id,MCP-Protocol-Version,Accept",
                    )
                    self.send_header("Access-Control-Expose-Headers", "Mcp-Session-Id")
                    if self.close_connection:
                        self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.flush()
                    return

                if norm_path == "/api/healthz" and self.command in ("GET", "HEAD"):
                    self._drain_unread_body_or_close()
                    self.respond(200, hub_kernel.healthz())
                    return

                if norm_path in ("/api/stream", "/events") and self.command in ("GET", "HEAD"):
                    self._handle_sse_stream()
                    return

                if self.try_serve_web(raw_path, clean_path):
                    return

                values = parse_qs(parsed.query, keep_blank_values=True)
                if any(len(v) != 1 for v in values.values()):
                    raise ValueError("Duplicate query parameters")
                query = {k: v[0] for k, v in values.items()}

                is_kernel_route = (
                    norm_path in ("/api/me", "/api/plugins", "/mcp")
                    or norm_path.startswith("/api/plugins/")
                    or norm_path.startswith("/api/ai/")
                    or norm_path.startswith("/api/preemption/")
                )

                # Open Micro-Kernel unified routes (`/api/me`, `/api/plugins*`, `/api/ai/*`, `/api/preemption/*`, `/mcp`)
                if is_kernel_route:
                    self._check_kernel_security(norm_path)

                    # Dual-auth raw stage archive download: `GET/HEAD /api/plugins/jobs/stages/:stageId/download`
                    m_stage_dl = (
                        _STAGE_DOWNLOAD_PATH_RE.fullmatch(norm_path)
                        if self.command in ("GET", "HEAD")
                        else None
                    )
                    if m_stage_dl is not None:
                        self._drain_unread_body_or_close()
                        if hub_kernel.plugin_host.is_auth_fail_closed:
                            self.respond(
                                401,
                                err_envelope("UNAUTHORIZED", "Unauthorized", status=401),
                                close_connection=self.close_connection,
                            )
                            return
                        dl_stage_id = m_stage_dl.group(1)
                        raw_stage_tok: str | None = None
                        cand_tok = _extract_bearer_token(self.headers.get("Authorization"))
                        if cand_tok and STAGE_DOWNLOAD_TOKEN_RE.fullmatch(cand_tok):
                            raw_stage_tok = cand_tok

                        dl_auth_ctx = None
                        token_valid = False
                        if raw_stage_tok:
                            try:
                                token_valid = get_stage_store(hub_kernel).verify_download_token(
                                    raw_stage_tok, dl_stage_id
                                )
                            except Exception:
                                token_valid = False
                            if not token_valid:
                                self.respond(
                                    401,
                                    err_envelope("UNAUTHORIZED", "Invalid or expired stage download token", status=401),
                                    close_connection=self.close_connection,
                                )
                                return
                        else:
                            dl_auth_ctx = authenticate_hub_request(
                                hub_kernel.plugin_host,
                                self.headers,
                                remote_addr=self._remote_addr(),
                                hub_store=store,
                            )
                            if dl_auth_ctx is None:
                                self.respond(
                                    401,
                                    err_envelope("UNAUTHORIZED", "Unauthorized", status=401),
                                    close_connection=self.close_connection,
                                )
                                return
                        if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                            self.respond(
                                404,
                                err_envelope("NOT_FOUND", f"Not found: {self.command} {norm_path}", status=404),
                            )
                            return
                        blob_path, stage_meta = handle_stage_download(
                            hub_kernel,
                            dl_stage_id,
                            auth_user=dl_auth_ctx,
                            raw_token=raw_stage_tok if token_valid else None,
                        )
                        try:
                            bf = open(blob_path, "rb")
                        except OSError as exc:
                            raise RouteError(404, f"Stage archive not found: {dl_stage_id}", code="STAGE_NOT_FOUND") from exc
                        try:
                            blob_size = int(os.fstat(bf.fileno()).st_size)
                            self._headers_sent = True
                            self.send_response(200)
                            self.send_header("Content-Type", "application/gzip")
                            self.send_header("Content-Length", str(blob_size))
                            self.send_header("X-REXP-Stage-Sha256", str(stage_meta["stageId"]))
                            self.send_header("Cache-Control", "private, no-store")
                            self.send_header("X-Content-Type-Options", "nosniff")
                            if self.close_connection:
                                self.send_header("Connection", "close")
                            self.end_headers()
                            if self.command != "HEAD":
                                while True:
                                    chunk = bf.read(_STAGE_STREAM_CHUNK_BYTES)
                                    if not chunk:
                                        break
                                    self.wfile.write(chunk)
                            self.wfile.flush()
                        finally:
                            bf.close()
                        return

                    # Zero-upload pre-check: `HEAD /api/plugins/jobs/stages/:stageId`
                    m_stage_head = (
                        _STAGE_HEAD_PATH_RE.fullmatch(norm_path)
                        if self.command == "HEAD"
                        else None
                    )
                    if m_stage_head is not None:
                        self._drain_unread_body_or_close()
                        auth_ctx = authenticate_hub_request(
                            hub_kernel.plugin_host,
                            self.headers,
                            remote_addr=self._remote_addr(),
                            hub_store=store,
                        )
                        if auth_ctx is None:
                            self.respond(
                                401,
                                err_envelope("UNAUTHORIZED", "Unauthorized", status=401),
                                close_connection=self.close_connection,
                            )
                            return
                        if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                            self.respond(
                                404,
                                err_envelope("NOT_FOUND", f"Not found: HEAD {norm_path}", status=404),
                            )
                            return
                        stage_meta = check_stage_head(hub_kernel, m_stage_head.group(1), auth_user=auth_ctx)
                        self._headers_sent = True
                        self.send_response(200)
                        self.send_header("Content-Length", "0")
                        self.send_header("X-REXP-Stage-Sha256", str(stage_meta["stageId"]))
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("X-Content-Type-Options", "nosniff")
                        if self.close_connection:
                            self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.flush()
                        return

                    auth_ctx = authenticate_hub_request(
                        hub_kernel.plugin_host,
                        self.headers,
                        remote_addr=self._remote_addr(),
                        hub_store=store,
                    )
                    if auth_ctx is None:
                        self._drain_unread_body_or_close()
                        self.respond(
                            401,
                            err_envelope("UNAUTHORIZED", "Unauthorized", status=401),
                            close_connection=self.close_connection,
                        )
                        return

                    # Streaming binary upload: `POST /api/plugins/jobs/stage`
                    ct_media = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    if (
                        self.command == "POST"
                        and norm_path == "/api/plugins/jobs/stage"
                        and ct_media in _STAGE_BINARY_CONTENT_TYPES
                    ):
                        if getattr(auth_ctx, "role", None) == "viewer":
                            self._drain_unread_body_or_close()
                            raise RouteError(403, "Write access denied for viewer role", code="FORBIDDEN")
                        if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                            self._drain_unread_body_or_close()
                            self.respond(
                                404,
                                err_envelope("NOT_FOUND", f"Not found: POST {norm_path}", status=404),
                            )
                            return
                        stage_store = get_stage_store(hub_kernel)
                        stage_store.tmp_dir.mkdir(parents=True, exist_ok=True)
                        tmp_fd, tmp_name = tempfile.mkstemp(
                            prefix=".http-stage.",
                            suffix=".tmp",
                            dir=str(stage_store.tmp_dir),
                        )
                        os.close(tmp_fd)
                        tmp_path = Path(tmp_name)
                        try:
                            self._stream_binary_body_to_file(tmp_path, max_size=stage_store.max_stage_bytes)
                            req_meta = {
                                "scheme": self._effective_scheme(),
                                "port": getattr(self.server, "server_port", None),
                                "remoteAddr": self._remote_addr(),
                                "_raw_archive_path": str(tmp_path),
                            }
                            handled, payload = hub_kernel.router.dispatch(
                                "POST",
                                raw_norm_path,
                                query=query,
                                body={},
                                headers=dict(self.headers.items()),
                                user=auth_ctx,
                                meta=req_meta,
                            )
                        finally:
                            try:
                                tmp_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        if not handled:
                            self.respond(
                                404,
                                err_envelope("NOT_FOUND", f"Not found: POST {norm_path}", status=404),
                            )
                            return
                        if isinstance(payload, HttpResponse):
                            self.respond_http_response(payload)
                            return
                        self.respond(200, payload if isinstance(payload, dict) else {"data": payload})
                        return

                    if norm_path == "/mcp":
                        if self.command == "POST":
                            raw_body = self._read_raw_body()
                        else:
                            self._drain_unread_body_or_close()
                            raw_body = None
                        body = {}
                    else:
                        raw_body = None
                        body = self._read_json_body(norm_path)
                    dispatch_method = "GET" if self.command == "HEAD" else self.command
                    req_meta = {
                        "scheme": self._effective_scheme(),
                        "port": getattr(self.server, "server_port", None),
                        "remoteAddr": self._remote_addr(),
                    }
                    handled, payload = hub_kernel.router.dispatch(
                        dispatch_method,
                        raw_norm_path,
                        query=query,
                        body=body,
                        raw_body=raw_body,
                        headers=dict(self.headers.items()),
                        user=auth_ctx,
                        meta=req_meta,
                    )
                    if not handled:
                        self.respond(404, err_envelope("NOT_FOUND", f"Not found: {self.command} {norm_path}", status=404))
                        return
                    if isinstance(payload, HttpResponse):
                        self.respond_http_response(payload)
                        return
                    self.respond(200, payload if isinstance(payload, dict) else {"data": payload})
                    return

                # Legacy `/api/v1/hub/*` routes preserved for backward compatibility
                if not norm_path.startswith("/api/v1/hub/"):
                    self._drain_unread_body_or_close()
                    self.respond(
                        404,
                        err_envelope("NOT_FOUND", f"Not found: {self.command} {norm_path}", status=404),
                        close_connection=self.close_connection,
                    )
                    return

                self._check_kernel_security()
                body = self._read_json_body(norm_path)
                token = _extract_bearer_token(self.headers.get("Authorization"))
                dispatch_method = "GET" if self.command == "HEAD" else self.command
                result = app.dispatch(
                    dispatch_method,
                    norm_path,
                    query,
                    body,
                    token=token,
                )
                self.respond(200, result)
            except _BadFramingError as exc:
                self.close_connection = True
                if not self._headers_sent:
                    self.respond(400, err_envelope("BAD_REQUEST", str(exc), status=400), close_connection=True)
            except RouteError as exc:
                self._drain_unread_body_or_close()
                if not self._headers_sent:
                    self.respond(
                        exc.status,
                        err_envelope(exc.code, exc.message, status=exc.status, details=exc.details),
                        close_connection=self.close_connection,
                    )
            except HubError as exc:
                self._drain_unread_body_or_close()
                if not self._headers_sent:
                    self.respond(exc.status, {"error": exc.message}, close_connection=self.close_connection)
            except PermissionError as exc:
                self._drain_unread_body_or_close()
                if not self._headers_sent:
                    self.respond(403, {"error": str(exc) or "Operation not permitted"}, close_connection=self.close_connection)
            except FileNotFoundError as exc:
                self._drain_unread_body_or_close()
                if not self._headers_sent:
                    self.respond(404, {"error": str(exc) or "Resource not found"}, close_connection=self.close_connection)
            except ValueError as exc:
                self._drain_unread_body_or_close()
                if not self._headers_sent:
                    self.respond(400, {"error": str(exc)}, close_connection=self.close_connection)
            except ConnectionError as exc:
                _LOG.debug(
                    "Client disconnected during %s %s (%s: %s)",
                    self.command,
                    norm_path,
                    type(exc).__name__,
                    exc,
                )
                self.close_connection = True
                return
            except Exception as exc:
                safe_msg = _SECRET_TRACE_RE.sub(r"\1<REDACTED>", f"{type(exc).__name__}: {exc}")
                _LOG.exception("Unhandled Hub HTTP error on %s %s: %s", self.command, norm_path, safe_msg)
                self._drain_unread_body_or_close()
                if not self._headers_sent:
                    self.respond(
                        500,
                        {"error": "Hub internal error; inspect service logs"},
                        close_connection=True,
                    )

        do_GET = handle_request
        do_HEAD = handle_request
        do_POST = handle_request
        do_PUT = handle_request
        do_PATCH = handle_request
        do_DELETE = handle_request
        do_OPTIONS = handle_request

    class HubHTTPServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = 128
        address_family = socket.AF_INET6 if use_ipv6 else socket.AF_INET

        def process_request(self, request, client_address) -> None:
            if not conn_sem.acquire(blocking=False):
                try:
                    msg = b'{"ok":false,"error":"Too many connections"}'
                    request.settimeout(1.0)
                    request.sendall(
                        b"HTTP/1.1 503 Service Unavailable\r\n"
                        b"Content-Type: application/json; charset=utf-8\r\n"
                        b"Connection: close\r\n"
                        + f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii")
                        + msg
                    )
                except OSError:
                    pass
                finally:
                    try:
                        request.close()
                    except OSError:
                        pass
                return
            with sock_lock:
                active_sockets.add(request)
            try:
                super().process_request(request, client_address)
            except Exception:
                with sock_lock:
                    active_sockets.discard(request)
                conn_sem.release()
                raise

        def process_request_thread(self, request, client_address) -> None:
            try:
                super().process_request_thread(request, client_address)
            finally:
                with sock_lock:
                    active_sockets.discard(request)
                conn_sem.release()

        def server_close(self) -> None:
            try:
                close_stage_download_server_for_host(hub_kernel.plugin_host)
            except Exception:
                pass
            try:
                hub_kernel.stop()
            except Exception:
                pass
            with sock_lock:
                open_socks = list(active_sockets)
                active_sockets.clear()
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
            try:
                store.close()
            except Exception:
                pass
            super().server_close()

    server = HubHTTPServer((bind_host, port), Handler)
    hub_kernel.set_runtime_bind(scheme="http", host=bind_host, port=int(server.server_port))
    stage_dl_server = ensure_stage_download_server(hub_kernel)
    server._hub_store = store  # type: ignore[attr-defined]
    server._hub_service = service  # type: ignore[attr-defined]
    server._hub_kernel = hub_kernel  # type: ignore[attr-defined]
    server._stage_download_server = stage_dl_server  # type: ignore[attr-defined]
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
    monitoring_mode: str | None = None,
    standby_grace_s: float | None = None,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
) -> None:
    clean_host = _normalize_bind_host(host)
    if clean_host not in ("localhost", "127.0.0.1", "::1") and not cert and not allow_http:
        raise ValueError("Non-loopback binding requires TLS or --allow-http for an explicitly trusted private network")
    if bool(cert) != bool(key):
        raise ValueError("Provide both --tls-cert and --tls-key")
    server = make_hub_server(
        hub_dir,
        clean_host,
        port,
        verify_tls=verify_tls,
        config_path=config_path,
        plugins_config_path=plugins_config_path,
        mock_mode=mock_mode,
        monitoring_mode=monitoring_mode,
        standby_grace_s=standby_grace_s,
        allowed_hosts=allowed_hosts,
    )
    try:
        if cert:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)
            server.socket = context.wrap_socket(
                server.socket,
                server_side=True,
                do_handshake_on_connect=False,
            )
            server._hub_kernel.set_runtime_bind(
                scheme="https",
                host=clean_host,
                port=int(server.server_port),
                insecure_tls=not verify_tls,
            )
        _warn_if_insecure_exposure(clean_host, server.server_port, server._hub_kernel)
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
            shutdown_once = threading.Event()

            def _handle_term(*_):
                if not shutdown_once.is_set():
                    shutdown_once.set()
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
