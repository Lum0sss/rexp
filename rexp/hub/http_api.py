"""Central Hub HTTP API server (headless; designed for CLI, Agents, and future Web UI)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import select
import signal
import socket
import ssl
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

from rexp.hub.kernel.app import HubKernel, create_hub_kernel
from rexp.hub.kernel.contracts import err_envelope
from rexp.hub.kernel.host import HttpResponse, RouteError
from rexp.hub.kernel.sse import SSE_RESPONSE_HEADERS
from rexp.hub.service import HubError, HubService
from rexp.hub.store import HubStore
from rexp.version import __version__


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

        def log_message(self, *_):
            pass  # Never log bearer tokens or credentials.

        def respond(self, code: int, value: dict):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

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

        def _read_raw_body(self, max_size: int = 1024 * 1024) -> bytes:
            if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
                return b""
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline(65536)
                    if not line:
                        break
                    size_token = line.split(b";", 1)[0].strip()
                    chunk_len = int(size_token, 16)
                    if chunk_len == 0:
                        while True:
                            trailer = self.rfile.readline(65536)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    if total + chunk_len > max_size:
                        raise ValueError("Invalid request size")
                    data = self.rfile.read(chunk_len)
                    if len(data) != chunk_len:
                        raise ValueError("Incomplete chunked body")
                    chunks.append(data)
                    total += chunk_len
                    self.rfile.readline(2)
                return b"".join(chunks)
            if te:
                raise ValueError("Invalid request size")
            size = int(self.headers.get("Content-Length", "0") or "0")
            if not 0 <= size <= max_size:
                raise ValueError("Invalid request size")
            if size == 0:
                return b""
            return self.rfile.read(size)

        def _read_json_body(self, clean_path: str) -> dict:
            if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
                return {}
            size = int(self.headers.get("Content-Length", "0") or "0")
            max_size = 80 * 1024 * 1024 if clean_path.endswith("/submit") else 1024 * 1024
            if self.headers.get("Transfer-Encoding") or not 0 <= size <= max_size:
                raise ValueError("Invalid request size")
            if size == 0:
                return {}
            body = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            return body

        def try_serve_web(self, clean_path: str) -> bool:
            if (
                self.command != "GET"
                or clean_path.startswith("/api/")
                or clean_path == "/mcp"
                or clean_path.startswith("/mcp/")
            ):
                return False
            web_root = resolve_web_root()
            if web_root is None:
                if clean_path in ("/", "/index.html"):
                    self.respond_bytes(200, _FALLBACK_HTML, "text/html; charset=utf-8", "no-store")
                    return True
                return False
            rel = clean_path.lstrip("/") or "index.html"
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
            parsed = urlsplit(self.path)
            clean_path = unquote(parsed.path)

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

            if clean_path == "/api/stream" and self.command == "GET":
                self._handle_sse_stream()
                return

            if self.try_serve_web(clean_path):
                return

            try:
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
                    auth_ctx = hub_kernel.plugin_host.authenticate(self.headers)
                    if auth_ctx is None:
                        self.respond(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401))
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
                self.respond(exc.status, err_envelope(exc.code, exc.message, status=exc.status, details=exc.details))
            except HubError as exc:
                self.respond(exc.status, {"error": exc.message})
            except PermissionError as exc:
                self.respond(403, {"error": str(exc) or "Operation not permitted"})
            except FileNotFoundError as exc:
                self.respond(404, {"error": str(exc) or "Resource not found"})
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, {"error": str(exc)})
            except Exception:
                self.respond(500, {"error": "Hub internal error; inspect service logs"})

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
        server.socket = context.wrap_socket(server.socket, server_side=True)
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
