#!/usr/bin/env python3
"""Standalone pure black-box & live-cluster E2E system test runner for REXP Hub.

Exercises a live running `rexp hub serve` OS process strictly over external TCP/HTTP/TLS/SSE/MCP
sockets and CLI/HubClient interfaces — ZERO mocks, ZERO hardcoded private IPs.

Works identically in two modes:
1. GitHub Actions CI (`blackbox-e2e` job): against real `rexp hub serve` HTTP + TLS daemons
   backed by real executable Slurm CLI wrapper binaries and a real `local: true` Linux collector
   (`--skip-gpu-hardware`).
2. Live GPU cluster: against a deployed Hub + real Slurm 26.11 + real GPUs
   (`--hub-url http://<hub>:8800 --gpu-nodes node-a:rtx4080s,node-b:v100`).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import ssl
import sys
import time
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


class BlackBoxFailure(AssertionError):
    """Raised when a black-box check fails."""


def _parse_url(url: str) -> tuple[str, str, int, str]:
    parsed = urlsplit(url.rstrip("/"))
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid Hub URL: {url!r}")
    port = parsed.port or (443 if scheme == "https" else 80)
    host_hdr = f"{parsed.hostname}:{port}" if parsed.port else parsed.hostname
    if ":" in parsed.hostname:
        host_hdr = f"[{parsed.hostname}]:{port}" if parsed.port else f"[{parsed.hostname}]"
    return scheme, parsed.hostname, port, host_hdr


def _make_ssl_context(ca_cert: str | None, insecure: bool) -> ssl.SSLContext:
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    if ca_cert:
        return ssl.create_default_context(cafile=ca_cert)
    return ssl.create_default_context()


def _make_conn(
    url: str,
    *,
    ca_cert: str | None = None,
    insecure_tls: bool = False,
    timeout: float = 15.0,
) -> tuple[http.client.HTTPConnection, str]:
    scheme, host, port, host_hdr = _parse_url(url)
    if scheme == "https":
        ctx = _make_ssl_context(ca_cert, insecure_tls)
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=ctx), host_hdr
    return http.client.HTTPConnection(host, port, timeout=timeout), host_hdr


def _raw_http_exchange(
    host: str,
    port: int,
    raw_bytes: bytes,
    *,
    use_tls: bool = False,
    ca_cert: str | None = None,
    insecure_tls: bool = False,
    half_close: bool = False,
    timeout: float = 5.0,
) -> bytes:
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        if use_tls:
            ctx = _make_ssl_context(ca_cert, insecure_tls)
            sock = ctx.wrap_socket(sock, server_hostname=host)
        sock.settimeout(timeout)
        sock.sendall(raw_bytes)
        if half_close and not use_tls:
            try:
                sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        chunks: list[bytes] = []
        while True:
            try:
                buf = sock.recv(4096)
            except (socket.timeout, TimeoutError):
                break
            if not buf:
                break
            chunks.append(buf)
            # Stop once we have full status + headers + body if Content-Length satisfied
            joined = b"".join(chunks)
            if b"\r\n\r\n" in joined:
                hdr_raw, body_raw = joined.split(b"\r\n\r\n", 1)
                cl_val = None
                for ln in hdr_raw.decode("iso-8859-1", errors="replace").split("\r\n")[1:]:
                    if ln.lower().startswith("content-length:"):
                        try:
                            cl_val = int(ln.split(":", 1)[1].strip())
                        except ValueError:
                            pass
                if cl_val is not None and len(body_raw) >= cl_val:
                    break
        return b"".join(chunks)
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _json_req(
    conn: http.client.HTTPConnection,
    method: str,
    path: str,
    *,
    body: Any = None,
    extra_headers: dict[str, str] | None = None,
    base_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], Any, bytes]:
    hdrs: dict[str, str] = dict(base_headers or {})
    if extra_headers:
        hdrs.update(extra_headers)
    payload: bytes | None = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        else:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json; charset=utf-8")
    conn.request(method, path, body=payload, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    parsed: Any = None
    if raw:
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except ValueError:
            parsed = raw.decode("utf-8", errors="replace")
    return resp.status, resp_hdrs, parsed, raw


def _read_sse_events(
    url: str,
    *,
    base_headers: dict[str, str],
    ca_cert: str | None = None,
    insecure_tls: bool = False,
    max_events: int = 3,
    wait_for_event: str | None = None,
    timeout_s: float = 8.0,
) -> tuple[int, dict[str, str], list[tuple[str, Any]]]:
    conn, _ = _make_conn(url, ca_cert=ca_cert, insecure_tls=insecure_tls, timeout=timeout_s)
    events: list[tuple[str, Any]] = []
    resp = None
    try:
        conn.request("GET", "/api/stream", headers=dict(base_headers))
        resp = conn.getresponse()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            resp.read()
            return resp.status, resp_hdrs, events

        deadline = time.monotonic() + timeout_s
        cur_event = "message"
        data_lines: list[str] = []
        while time.monotonic() < deadline:
            if resp.fp is not None and hasattr(resp.fp, "raw") and hasattr(resp.fp.raw, "_sock"):
                try:
                    resp.fp.raw._sock.settimeout(max(0.2, deadline - time.monotonic()))
                except OSError:
                    pass
            elif conn.sock is not None:
                conn.sock.settimeout(max(0.2, deadline - time.monotonic()))
            try:
                raw_line = resp.fp.readline()
            except (socket.timeout, TimeoutError):
                break
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if data_lines:
                    joined = "\n".join(data_lines)
                    try:
                        parsed_data = json.loads(joined)
                    except ValueError:
                        parsed_data = joined
                    events.append((cur_event, parsed_data))
                    if wait_for_event and cur_event == wait_for_event:
                        break
                    if not wait_for_event and len(events) >= max_events:
                        break
                cur_event = "message"
                data_lines = []
            elif line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        return resp.status, resp_hdrs, events
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        conn.close()


class LiveClusterRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.hub_url = str(args.hub_url).rstrip("/")
        self.scheme, self.host, self.port, self.host_hdr = _parse_url(self.hub_url)
        self.base_headers: dict[str, str] = {}
        for item in args.auth_header or []:
            if ":" in item:
                k, v = item.split(":", 1)
                self.base_headers[k.strip()] = v.strip()
        self.results: list[dict[str, Any]] = []
        self.submitted_job_ids: list[str] = []

    def run_check(self, name: str, fn: Callable[[], str | None]) -> bool:
        t0 = time.monotonic()
        try:
            detail = fn() or "ok"
            dur = round((time.monotonic() - t0) * 1000, 1)
            self.results.append({"name": name, "passed": True, "durationMs": dur, "detail": detail})
            print(f"[PASS] {name} ({dur} ms) — {detail}", flush=True)
            return True
        except Exception as exc:
            dur = round((time.monotonic() - t0) * 1000, 1)
            self.results.append({"name": name, "passed": False, "durationMs": dur, "error": str(exc)})
            print(f"[FAIL] {name} ({dur} ms) — {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return False

    def _conn(self, url: str | None = None, timeout: float = 15.0) -> http.client.HTTPConnection:
        conn, _ = _make_conn(
            url or self.hub_url,
            ca_cert=self.args.ca_cert,
            insecure_tls=self.args.insecure_tls,
            timeout=timeout,
        )
        return conn

    # ------------------------------------------------------------------
    # 1. HTTP/1.1 Keep-Alive & Framing / Security Hardening
    # ------------------------------------------------------------------

    def check_http11_keepalive(self) -> str:
        conn = self._conn()
        try:
            endpoints = [
                "/api/healthz",
                "/api/me",
                "/api/plugins",
                "/api/plugins/monitor/snapshot",
                "/api/plugins/jobs/capabilities",
            ]
            first_fd: int | None = None
            count = 0
            for cycle in range(3):
                for ep in endpoints:
                    status, _, data, _ = _json_req(conn, "GET", ep, base_headers=self.base_headers)
                    if status != 200 or not isinstance(data, dict):
                        raise BlackBoxFailure(f"GET {ep} returned {status}: {data!r}")
                    assert conn.sock is not None, "Expected persistent open TCP socket"
                    fd = conn.sock.fileno()
                    if first_fd is None:
                        first_fd = fd
                    elif fd != first_fd:
                        raise BlackBoxFailure(f"TCP socket changed mid-keep-alive ({first_fd} -> {fd})")
                    count += 1
                if cycle == 1:
                    time.sleep(0.3)
            # HEAD must have 0 body bytes and valid Content-Length
            status, hdrs, _, raw = _json_req(conn, "HEAD", "/api/healthz", base_headers=self.base_headers)
            if status != 200 or raw != b"" or int(hdrs.get("content-length", "0")) <= 0:
                raise BlackBoxFailure(f"HEAD /api/healthz invalid: status={status} len={len(raw)} hdrs={hdrs}")
            # OPTIONS CORS headers must include MCP-Protocol-Version
            status, hdrs, _, raw = _json_req(conn, "OPTIONS", "/mcp", base_headers=self.base_headers)
            if status != 204 or raw != b"":
                raise BlackBoxFailure(f"OPTIONS /mcp returned {status}")
            allow_hdrs = hdrs.get("access-control-allow-headers", "")
            if "MCP-Protocol-Version" not in allow_hdrs:
                raise BlackBoxFailure(f"OPTIONS /mcp missing MCP-Protocol-Version: {allow_hdrs!r}")
            return f"{count} keep-alive GETs + HEAD + OPTIONS reused single TCP socket"
        finally:
            conn.close()

    def check_http_framing_and_security(self) -> str:
        use_tls = self.scheme == "https"
        # 1) Chunked JSON POST to /mcp
        chunk_body = b'{"jsonrpc":"2.0","id":7,"method":"ping"}'
        extra_hdrs = "".join(f"{k}: {v}\r\n" for k, v in self.base_headers.items())
        req_chunked = (
            f"POST /mcp HTTP/1.1\r\n"
            f"Host: {self.host_hdr}\r\n"
            f"{extra_hdrs}"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Connection: close\r\n\r\n"
            f"{len(chunk_body):x}\r\n"
        ).encode("ascii") + chunk_body + b"\r\n0\r\n\r\n"
        raw_resp = _raw_http_exchange(
            self.host, self.port, req_chunked,
            use_tls=use_tls, ca_cert=self.args.ca_cert, insecure_tls=self.args.insecure_tls,
        )
        if b"200 OK" not in raw_resp or b"\r\n\r\n" not in raw_resp:
            raise BlackBoxFailure(f"Chunked JSON POST /mcp failed: {raw_resp[:300]!r}")
        _, chunk_body_resp = raw_resp.split(b"\r\n\r\n", 1)
        try:
            parsed_chunk = json.loads(chunk_body_resp.decode("utf-8"))
        except ValueError as exc:
            raise BlackBoxFailure(f"Chunked JSON POST /mcp non-JSON body: {chunk_body_resp[:200]!r}") from exc
        if parsed_chunk.get("result") != {}:
            raise BlackBoxFailure(f"Chunked JSON POST /mcp unexpected payload: {parsed_chunk!r}")

        # 2) Partial Content-Length abort -> 400 Connection: close
        partial_req = (
            f"POST /mcp HTTP/1.1\r\n"
            f"Host: {self.host_hdr}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 500\r\n\r\n"
            f'{{"a":'
        ).encode("ascii")
        if not use_tls:
            raw_part = _raw_http_exchange(self.host, self.port, partial_req, half_close=True, timeout=4.0)
            if b"400 " not in raw_part or b"connection: close" not in raw_part.lower():
                raise BlackBoxFailure(f"Partial body did not yield 400 Connection: close: {raw_part[:300]!r}")

        # 3) Duplicate Host header -> 400 Connection: close
        dup_host = (
            f"GET /api/healthz HTTP/1.1\r\n"
            f"Host: {self.host_hdr}\r\n"
            f"Host: {self.host_hdr}\r\n\r\n"
        ).encode("ascii")
        raw_dup = _raw_http_exchange(
            self.host, self.port, dup_host,
            use_tls=use_tls, ca_cert=self.args.ca_cert, insecure_tls=self.args.insecure_tls,
        )
        if b"400 " not in raw_dup or b"connection: close" not in raw_dup.lower():
            raise BlackBoxFailure(f"Duplicate Host did not yield 400 Connection: close: {raw_dup[:300]!r}")

        # 4) Duplicate Content-Length header -> 400 Connection: close
        dup_cl = (
            f"POST /mcp HTTP/1.1\r\n"
            f"Host: {self.host_hdr}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 2\r\n"
            f"Content-Length: 2\r\n\r\n{{}}"
        ).encode("ascii")
        raw_dup_cl = _raw_http_exchange(
            self.host, self.port, dup_cl,
            use_tls=use_tls, ca_cert=self.args.ca_cert, insecure_tls=self.args.insecure_tls,
        )
        if b"400 " not in raw_dup_cl or b"connection: close" not in raw_dup_cl.lower():
            raise BlackBoxFailure(f"Duplicate Content-Length did not yield 400: {raw_dup_cl[:300]!r}")

        # 5) Host allowlist, Origin/CSRF, Sec-Fetch-Site, Content-Type, SPA/404 checks
        conn = self._conn()
        try:
            st, _, _, _ = _json_req(conn, "GET", "/api/me", extra_headers={"Host": "evil.example.com"})
            if st != 403:
                raise BlackBoxFailure(f"Evil Host returned {st}, expected 403")
        finally:
            conn.close()

        for label, hdrs, expected_status in (
            ("cross-origin", {"Origin": "http://evil.example.com"}, 403),
            ("empty-origin", {"Origin": ""}, 403),
            ("cross-site", {"Sec-Fetch-Site": "cross-site"}, 403),
            ("bad-content-type", {"Content-Type": "text/plain"}, 415),
        ):
            conn = self._conn()
            try:
                st, _, _, _ = _json_req(
                    conn,
                    "POST",
                    "/api/plugins/jobs/submit",
                    body=b"{}",
                    extra_headers=hdrs,
                    base_headers=self.base_headers,
                )
                if st != expected_status:
                    raise BlackBoxFailure(f"CSRF check {label} returned {st}, expected {expected_status}")
            finally:
                conn.close()

        conn = self._conn()
        try:
            st_spa, hdrs_spa, _, _ = _json_req(conn, "GET", "/jobs", base_headers=self.base_headers)
            if st_spa != 200 or "text/html" not in hdrs_spa.get("content-type", ""):
                raise BlackBoxFailure(f"SPA fallback /jobs returned {st_spa} ({hdrs_spa.get('content-type')})")
            st_miss, _, _, _ = _json_req(conn, "GET", "/missing-nonexistent-asset.js", base_headers=self.base_headers)
            if st_miss != 404:
                raise BlackBoxFailure(f"Missing static asset returned {st_miss}, expected 404 (not 401)")
        finally:
            conn.close()
        return "chunked JSON, partial-body 400, duplicate headers 400, CSRF/Host 403/415, SPA/404 verified"

    # ------------------------------------------------------------------
    # 2. Streamable HTTP `/mcp` Full Lifecycle (32 tools)
    # ------------------------------------------------------------------

    def check_mcp_full_lifecycle(self) -> str:
        conn = self._conn()
        try:
            # 1) initialize (2025-06-18 negotiation)
            st, hdrs, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "live-test", "version": "1.0"}},
                },
                base_headers=self.base_headers,
            )
            if st != 200 or not isinstance(data, dict) or data.get("result", {}).get("protocolVersion") != "2025-06-18":
                raise BlackBoxFailure(f"MCP initialize failed: {st} {data!r}")
            sid = hdrs.get("mcp-session-id")
            if not sid:
                raise BlackBoxFailure("MCP initialize missing Mcp-Session-Id header")
            s_hdrs = {**self.base_headers, "Mcp-Session-Id": sid}

            # 2) notifications/initialized -> 202 with NO Content-Type: application/json
            st, hdrs, _, raw = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "method": "notifications/initialized"},
                extra_headers=s_hdrs,
            )
            if st != 202 or raw != b"" or "application/json" in hdrs.get("content-type", ""):
                raise BlackBoxFailure(f"MCP notification returned status={st} ct={hdrs.get('content-type')!r} body={raw!r}")

            # 3) JSON-RPC response object -> 202 empty
            st, hdrs, _, raw = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 99, "result": {}},
                extra_headers=s_hdrs,
            )
            if st != 202 or raw != b"":
                raise BlackBoxFailure(f"MCP JSON-RPC response object returned {st} {raw!r}")

            # 4) Reject "id": null -> 400 -32600
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": None, "method": "ping"},
                extra_headers=s_hdrs,
            )
            if st != 400 or data.get("error", {}).get("code") != -32600:
                raise BlackBoxFailure(f"MCP id:null expected 400/-32600, got {st} {data!r}")

            # 5) Trailing slash `/mcp/` -> tools/list with 32 tools + annotations
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp/",
                body={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                extra_headers=s_hdrs,
            )
            if st != 200:
                raise BlackBoxFailure(f"POST /mcp/ tools/list returned {st}: {data!r}")
            tools = data.get("result", {}).get("tools") or []
            tool_names = {t["name"] for t in tools}
            if (
                len(tools) != 32
                or "slurm_job_logs" not in tool_names
                or "slurm_container_images" not in tool_names
                or "slurm_import_container_image" not in tool_names
                or "slurm_stage_files" not in tool_names
                or "slurm_wait_jobs" not in tool_names
                or "slurm_update_job" not in tool_names
                or "slurm_reserve_node" not in tool_names
                or "preemption_status" not in tool_names
                or "zone_storage_info" not in tool_names
                or "zone_storage_update" not in tool_names
                or "zone_storage_reset" not in tool_names
                or "scnet_hpc_queues" not in tool_names
                or "scnet_hpc_jobs" not in tool_names
                or "scnet_hpc_submit" not in tool_names
                or "scnet_hpc_cancel" not in tool_names
                or "scnet_efile_ls" not in tool_names
                or "cloud_slurm_attach" not in tool_names
                or "cloud_slurm_detach" not in tool_names
            ):
                raise BlackBoxFailure(
                    f"Expected 32 MCP tools including slurm_job_logs, slurm_container_images, slurm_import_container_image, slurm_stage_files, slurm_wait_jobs, slurm_update_job, slurm_reserve_node, preemption_status, zone_storage_*, scnet_*, and cloud_slurm_*, got {len(tools)}: {sorted(tool_names)}"
                )
            if not all(isinstance(t.get("annotations"), dict) for t in tools):
                raise BlackBoxFailure("Every MCP tool must include annotations")

            # 6) slurm_history with {"limit": null} + camelCase alias & slurm_container_images check
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "slurm_history", "arguments": {"limit": None}}},
                extra_headers=s_hdrs,
            )
            if st != 200 or data.get("result", {}).get("isError"):
                raise BlackBoxFailure(f"slurm_history(limit=null) failed: {st} {data!r}")
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 31, "method": "tools/call", "params": {"name": "monitor_snapshot", "arguments": {"minFreeVramGb": 0}}},
                extra_headers=s_hdrs,
            )
            if st != 200 or data.get("result", {}).get("isError"):
                raise BlackBoxFailure(f"monitor_snapshot(minFreeVramGb=0) camelCase alias failed: {st} {data!r}")
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 32, "method": "tools/call", "params": {"name": "slurm_container_images", "arguments": {"refresh": False}}},
                extra_headers=s_hdrs,
            )
            if st != 200 or data.get("result", {}).get("isError"):
                raise BlackBoxFailure(f"slurm_container_images(refresh=False) failed: {st} {data!r}")

            # 7) slurm_submit_job + slurm_job_logs + cancel confirm guard
            marker = f"REXP_BLACKBOX_MARKER_{uuid.uuid4().hex[:10]}"
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "rexp-e2e-log-test",
                            "command": f"echo {marker}",
                            "cpus": 1,
                            "mem_mb": 256,
                            "time_limit": "00:05:00",
                        },
                    },
                },
                extra_headers=s_hdrs,
            )
            if st != 200 or data.get("result", {}).get("isError"):
                raise BlackBoxFailure(f"MCP slurm_submit_job failed: {st} {data!r}")
            submit_payload = json.loads(data["result"]["content"][0]["text"])
            job_id = str(submit_payload.get("jobId") or "")
            if not job_id:
                raise BlackBoxFailure(f"MCP submit did not return jobId: {submit_payload!r}")
            self.submitted_job_ids.append(job_id)

            # Poll slurm_job_logs via MCP until marker appears
            log_text = ""
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                st, _, data, _ = _json_req(
                    conn,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "slurm_job_logs", "arguments": {"job_id": job_id, "lines": 50, "stream": "stdout"}},
                    },
                    extra_headers=s_hdrs,
                )
                if st == 200 and not data.get("result", {}).get("isError"):
                    log_obj = json.loads(data["result"]["content"][0]["text"])
                    log_text = str(log_obj.get("content") or "")
                    if marker in log_text:
                        break
                time.sleep(0.4)
            if marker not in log_text:
                raise BlackBoxFailure(f"MCP slurm_job_logs for job {job_id} did not contain {marker!r}; got {log_text!r}")

            # Confirm guard on slurm_cancel_job
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "slurm_cancel_job", "arguments": {"job_id": job_id, "confirm": False}},
                },
                extra_headers=s_hdrs,
            )
            if st != 200 or not data.get("result", {}).get("isError"):
                raise BlackBoxFailure(f"slurm_cancel_job(confirm=false) should return isError=true: {data!r}")

            # 8) Milestone 4 E2E: slurm_wait_jobs, slurm_capabilities(include_env=True),
            #    slurm_reserve_node (guard + reserve + release), and slurm_update_job
            st, _, wait_data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_wait_jobs",
                        "arguments": {
                            "job_ids": [job_id],
                            "timeout_seconds": 15,
                            "poll_interval_seconds": 0.5,
                            "mode": "all",
                        },
                    },
                },
                extra_headers=s_hdrs,
            )
            if st != 200 or wait_data.get("result", {}).get("isError"):
                raise BlackBoxFailure(f"MCP slurm_wait_jobs failed: {st} {wait_data!r}")
            wait_payload = json.loads(wait_data["result"]["content"][0]["text"])
            if not wait_payload.get("ok") or wait_payload.get("timedOut"):
                raise BlackBoxFailure(f"MCP slurm_wait_jobs did not finish cleanly: {wait_payload!r}")
            completed_ids = {str(item.get("jobId") or "") for item in (wait_payload.get("completed") or [])}
            if job_id not in completed_ids:
                raise BlackBoxFailure(f"MCP slurm_wait_jobs missing job {job_id} in completed: {wait_payload!r}")

            st, _, caps_env_data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "slurm_capabilities", "arguments": {"include_env": True}},
                },
                extra_headers=s_hdrs,
            )
            if st != 200 or caps_env_data.get("result", {}).get("isError"):
                raise BlackBoxFailure(f"MCP slurm_capabilities(include_env=True) failed: {st} {caps_env_data!r}")
            caps_env_payload = json.loads(caps_env_data["result"]["content"][0]["text"])
            cap_nodes = caps_env_payload.get("nodes") or []
            if cap_nodes:
                env_prof = cap_nodes[0].get("envProfile")
                if not isinstance(env_prof, dict) or not {
                    "recommendedPython",
                    "pythonCandidates",
                    "venvs",
                    "modelDirs",
                    "models",
                    "notes",
                    "source",
                }.issubset(env_prof.keys()):
                    raise BlackBoxFailure(f"MCP slurm_capabilities(include_env=True) invalid envProfile: {cap_nodes[0]!r}")

                unreserved = [n for n in cap_nodes if not n.get("reservedProject")]
                rsv_node = str((unreserved[0] if unreserved else cap_nodes[0]).get("name") or "")
                prev_rsv = None if unreserved else cap_nodes[0].get("reservation")
                if rsv_node:
                    # Unsafe omit project with release=False must fail closed (never silently DELETE)
                    st, _, bad_rsv_data, _ = _json_req(
                        conn,
                        "POST",
                        "/mcp",
                        body={
                            "jsonrpc": "2.0",
                            "id": 9,
                            "method": "tools/call",
                            "params": {"name": "slurm_reserve_node", "arguments": {"node": rsv_node}},
                        },
                        extra_headers=s_hdrs,
                    )
                    if st != 200 or not bad_rsv_data.get("result", {}).get("isError"):
                        raise BlackBoxFailure(f"slurm_reserve_node without project/release must fail: {bad_rsv_data!r}")

                    try:
                        st, _, set_rsv_data, _ = _json_req(
                            conn,
                            "POST",
                            "/mcp",
                            body={
                                "jsonrpc": "2.0",
                                "id": 10,
                                "method": "tools/call",
                                "params": {
                                    "name": "slurm_reserve_node",
                                    "arguments": {
                                        "node": rsv_node,
                                        "project": "rexp-e2e-probe",
                                        "note": "live-cluster-test",
                                    },
                                },
                            },
                            extra_headers=s_hdrs,
                        )
                        if st != 200 or set_rsv_data.get("result", {}).get("isError"):
                            raise BlackBoxFailure(f"MCP slurm_reserve_node claim failed: {st} {set_rsv_data!r}")
                        set_rsv_payload = json.loads(set_rsv_data["result"]["content"][0]["text"])
                        if (set_rsv_payload.get("reservation") or {}).get("project") != "rexp-e2e-probe":
                            raise BlackBoxFailure(f"Unexpected slurm_reserve_node payload: {set_rsv_payload!r}")

                        # Contradictory release=True + project must fail closed
                        st, _, conflict_rsv, _ = _json_req(
                            conn,
                            "POST",
                            "/mcp",
                            body={
                                "jsonrpc": "2.0",
                                "id": 11,
                                "method": "tools/call",
                                "params": {
                                    "name": "slurm_reserve_node",
                                    "arguments": {
                                        "node": rsv_node,
                                        "project": "rexp-e2e-probe",
                                        "release": True,
                                    },
                                },
                            },
                            extra_headers=s_hdrs,
                        )
                        if st != 200 or not conflict_rsv.get("result", {}).get("isError"):
                            raise BlackBoxFailure(f"slurm_reserve_node(release=true, project=...) must fail: {conflict_rsv!r}")
                    finally:
                        if isinstance(prev_rsv, dict) and prev_rsv.get("project"):
                            restore_args: dict[str, Any] = {
                                "node": rsv_node,
                                "project": str(prev_rsv["project"]),
                            }
                            if prev_rsv.get("note"):
                                restore_args["note"] = str(prev_rsv["note"])
                            _json_req(
                                conn,
                                "POST",
                                "/mcp",
                                body={
                                    "jsonrpc": "2.0",
                                    "id": 12,
                                    "method": "tools/call",
                                    "params": {"name": "slurm_reserve_node", "arguments": restore_args},
                                },
                                extra_headers=s_hdrs,
                            )
                        else:
                            st, _, rel_rsv_data, _ = _json_req(
                                conn,
                                "POST",
                                "/mcp",
                                body={
                                    "jsonrpc": "2.0",
                                    "id": 12,
                                    "method": "tools/call",
                                    "params": {"name": "slurm_reserve_node", "arguments": {"node": rsv_node, "release": True}},
                                },
                                extra_headers=s_hdrs,
                            )
                            if st != 200 or rel_rsv_data.get("result", {}).get("isError"):
                                raise BlackBoxFailure(f"MCP slurm_reserve_node release failed: {st} {rel_rsv_data!r}")

            # Verify slurm_update_job round-trip (on a PENDING job when a full GPU node exists, else structured error on finished job)
            busy_gpu_nodes = [
                n for n in cap_nodes
                if int(n.get("gpusTotal") or 0) > 0 and int(n.get("availableGpus") or 0) == 0
            ]
            if busy_gpu_nodes:
                busy_name = str(busy_gpu_nodes[0]["name"])
                pend_jid = ""
                try:
                    st, _, pend_sub, _ = _json_req(
                        conn,
                        "POST",
                        "/mcp",
                        body={
                            "jsonrpc": "2.0",
                            "id": 13,
                            "method": "tools/call",
                            "params": {
                                "name": "slurm_submit_job",
                                "arguments": {
                                    "name": "rexp-e2e-update-pend",
                                    "command": "sleep 30",
                                    "nodelist": [busy_name],
                                    "gpu_count": 1,
                                    "cpus": 1,
                                    "mem_mb": 256,
                                    "time_limit": "00:05:00",
                                },
                            },
                        },
                        extra_headers=s_hdrs,
                    )
                    if st == 200 and not pend_sub.get("result", {}).get("isError"):
                        pend_payload = json.loads(pend_sub["result"]["content"][0]["text"])
                        pend_jid = str(pend_payload.get("jobId") or "")
                        if pend_jid and pend_payload.get("state") == "queued":
                            st, _, upd_data, _ = _json_req(
                                conn,
                                "POST",
                                "/mcp",
                                body={
                                    "jsonrpc": "2.0",
                                    "id": 14,
                                    "method": "tools/call",
                                    "params": {
                                        "name": "slurm_update_job",
                                        "arguments": {"job_id": pend_jid, "time_limit": "00:08:00"},
                                    },
                                },
                                extra_headers=s_hdrs,
                            )
                            if st != 200 or upd_data.get("result", {}).get("isError"):
                                raise BlackBoxFailure(f"MCP slurm_update_job on PENDING job failed: {st} {upd_data!r}")
                finally:
                    if pend_jid:
                        _json_req(
                            conn,
                            "POST",
                            "/mcp",
                            body={
                                "jsonrpc": "2.0",
                                "id": 15,
                                "method": "tools/call",
                                "params": {"name": "slurm_cancel_job", "arguments": {"job_id": pend_jid, "confirm": True}},
                            },
                            extra_headers=s_hdrs,
                        )
            else:
                st, _, upd_done, _ = _json_req(
                    conn,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 14,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_update_job",
                            "arguments": {"job_id": job_id, "time_limit": "00:08:00"},
                        },
                    },
                    extra_headers=s_hdrs,
                )
                if st != 200 or not upd_done.get("result", {}).get("isError"):
                    raise BlackBoxFailure(
                        f"MCP slurm_update_job on finished job {job_id} expected structured isError=true, got {st} {upd_done!r}"
                    )

            # DELETE /mcp closes session -> 204; subsequent request with old sid -> 404
            st, _, _, _ = _json_req(conn, "DELETE", "/mcp", extra_headers=s_hdrs)
            if st != 204:
                raise BlackBoxFailure(f"DELETE /mcp returned {st}, expected 204")
            st, _, _, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 16, "method": "ping"},
                extra_headers=s_hdrs,
            )
            if st != 404:
                raise BlackBoxFailure(f"Deleted MCP session returned {st}, expected 404")

            return (
                f"{len(tools)} MCP tools + slurm_job_logs/slurm_wait_jobs(job {job_id}) + "
                f"slurm_capabilities(include_env) + slurm_reserve_node + slurm_update_job + "
                f"202/204/404 session lifecycle verified"
            )
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 3. Slurm Capabilities, Interactive, Job Logs REST & History Validation
    # ------------------------------------------------------------------

    def check_jobs_and_capabilities(self) -> str:
        conn = self._conn()
        try:
            st, _, caps, _ = _json_req(conn, "GET", "/api/plugins/jobs/capabilities", base_headers=self.base_headers)
            if st != 200 or not isinstance(caps, dict):
                raise BlackBoxFailure(f"capabilities returned {st}: {caps!r}")
            for gt in caps.get("gpuTypes") or []:
                gname = str(gt.get("name") or "").lower()
                if gname.endswith(("_faulty", "_broken", "_disabled")):
                    raise BlackBoxFailure(f"Faulty GPU type leaked into capabilities.gpuTypes: {gname!r}")
            gt_feats = caps.get("gpuTypeFeatures")
            if not isinstance(gt_feats, dict) or "rtx5090" not in gt_feats or "v100" not in gt_feats:
                raise BlackBoxFailure(f"capabilities.gpuTypeFeatures missing expected architectures: {gt_feats!r}")

            # Verify REST GET /api/plugins/jobs/:id/logs on our earlier job (even after sacct)
            if self.submitted_job_ids:
                jid = self.submitted_job_ids[0]
                st, _, log_data, _ = _json_req(
                    conn, "GET", f"/api/plugins/jobs/{jid}/logs?lines=100&stream=stdout", base_headers=self.base_headers
                )
                if st != 200 or not log_data.get("ok") or "REXP_BLACKBOX_MARKER_" not in str(log_data.get("content") or ""):
                    raise BlackBoxFailure(f"REST job logs failed for {jid}: {st} {log_data!r}")

            # Interactive session: no local-admin, --overlap present, clean cancel
            inter_id = ""
            try:
                st, _, inter, _ = _json_req(
                    conn,
                    "POST",
                    "/api/plugins/jobs/interactive",
                    body={"name": "e2e-interactive", "cpus": 1, "memMb": 256, "timeLimit": "00:05:00"},
                    base_headers=self.base_headers,
                )
                if st != 200 or not inter.get("ok"):
                    raise BlackBoxFailure(f"POST /api/plugins/jobs/interactive failed: {st} {inter!r}")
                inter_id = str(inter.get("jobId") or "")
                if inter.get("user") == "local-admin":
                    raise BlackBoxFailure("Interactive session leaked synthetic 'local-admin' username!")
                srun_cmd = str(inter.get("srunAttachCommand") or "")
                if "--overlap" not in srun_cmd:
                    raise BlackBoxFailure(f"Interactive srunAttachCommand missing --overlap: {srun_cmd!r}")
                if inter.get("status") == "pending_allocation":
                    if inter.get("sshCommand") is not None or inter.get("vscodeUri") is not None:
                        raise BlackBoxFailure(f"Pending interactive session must have null sshCommand/vscodeUri: {inter!r}")
            finally:
                if inter_id:
                    try:
                        _json_req(conn, "POST", f"/api/plugins/jobs/{inter_id}/cancel", body={}, base_headers=self.base_headers)
                    except Exception:
                        pass

            # Invalid history range -> 400
            st, _, snap, _ = _json_req(conn, "GET", "/api/plugins/monitor/snapshot", base_headers=self.base_headers)
            nodes = snap.get("nodes") or []
            if nodes:
                nid = nodes[0]["id"]
                st_r, _, _, _ = _json_req(
                    conn, "GET", f"/api/plugins/monitor/nodes/{nid}/history?range=invalid99y", base_headers=self.base_headers
                )
                if st_r != 400:
                    raise BlackBoxFailure(f"Invalid monitor history range returned {st_r}, expected 400")

            return f"capabilities clean, interactive job {inter_id} user={inter.get('user')!r} (--overlap), REST logs OK"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 4. SSE `/api/stream` + Ping Heartbeat + Zero-Viewer Standby
    # ------------------------------------------------------------------

    def check_sse_and_standby(self) -> str:
        st, hdrs, events = _read_sse_events(
            self.hub_url,
            base_headers=self.base_headers,
            ca_cert=self.args.ca_cert,
            insecure_tls=self.args.insecure_tls,
            wait_for_event="ping",
            timeout_s=8.0,
        )
        if st != 200:
            raise BlackBoxFailure(f"GET /api/stream returned {st}")
        if hdrs.get("connection", "").lower() != "close":
            raise BlackBoxFailure(f"SSE expected Connection: close, got {hdrs.get('connection')!r}")
        if "text/event-stream" not in hdrs.get("content-type", ""):
            raise BlackBoxFailure(f"SSE wrong Content-Type: {hdrs.get('content-type')!r}")
        ev_names = [e[0] for e in events]
        if len(ev_names) < 2 or ev_names[0] != "snapshot" or ev_names[1] != "plugins":
            raise BlackBoxFailure(f"SSE initial frames must be [snapshot, plugins], got {ev_names[:4]}")
        ping_seen = "ping" in ev_names

        # Check standby behavior if mode == on-demand (poll up to 3s for server disconnect cleanup)
        conn = self._conn()
        try:
            hz: dict[str, Any] = {}
            disconnect_deadline = time.monotonic() + 3.0
            while True:
                st, _, hz, _ = _json_req(conn, "GET", "/api/healthz", base_headers=self.base_headers)
                if int((hz or {}).get("sseClients") or 0) == 0 or time.monotonic() >= disconnect_deadline:
                    break
                time.sleep(0.15)
            mon = (hz or {}).get("monitoring") or {}
            if mon.get("mode") == "on-demand" and int(hz.get("sseClients") or 0) == 0:
                grace_s = float(mon.get("standbyGraceMs", 15000)) / 1000.0
                if grace_s <= 6.0:
                    deadline = time.monotonic() + grace_s + 4.0
                    while time.monotonic() < deadline:
                        _, _, hz2, _ = _json_req(conn, "GET", "/api/healthz", base_headers=self.base_headers)
                        if not (hz2.get("monitoring") or {}).get("active") and int(hz2.get("activeSshProcesses") or 0) == 0:
                            break
                        time.sleep(0.3)
                    _, _, hz_final, _ = _json_req(conn, "GET", "/api/healthz", base_headers=self.base_headers)
                    if (hz_final.get("monitoring") or {}).get("active") or int(hz_final.get("activeSshProcesses") or 0) != 0:
                        raise BlackBoxFailure(f"On-demand standby did not stop collectors: {hz_final!r}")
                    return f"SSE Connection:close + initial [snapshot,plugins] + ping={ping_seen} + standby 0 procs verified"
            return f"SSE Connection:close + initial [snapshot,plugins] + ping={ping_seen} verified"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 5. Dynamic `POST /api/plugins/reload` gating `/mcp`
    # ------------------------------------------------------------------

    def check_dynamic_reload(self) -> str:
        cfg_path = Path(self.args.test_reload_config)
        orig_text = cfg_path.read_text(encoding="utf-8")
        conn = self._conn()
        try:
            import yaml

            doc = yaml.safe_load(orig_text) or {}
            doc.setdefault("plugins", {}).setdefault("modules", {}).setdefault("ai-mcp", {})["enabled"] = False
            cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

            st, _, _, _ = _json_req(conn, "POST", "/api/plugins/reload", body={}, base_headers=self.base_headers)
            if st != 200:
                raise BlackBoxFailure(f"POST /api/plugins/reload (disable ai-mcp) returned {st}")
            st_off, _, _, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                base_headers=self.base_headers,
            )
            if st_off != 404:
                raise BlackBoxFailure(f"Expected 404 on /mcp after disabling ai-mcp, got {st_off}")

            # Restore
            cfg_path.write_text(orig_text, encoding="utf-8")
            st2, _, _, _ = _json_req(conn, "POST", "/api/plugins/reload", body={}, base_headers=self.base_headers)
            if st2 != 200:
                raise BlackBoxFailure(f"POST /api/plugins/reload (restore ai-mcp) returned {st2}")
            st_on, _, _, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                base_headers=self.base_headers,
            )
            if st_on != 200:
                raise BlackBoxFailure(f"Expected 200 on /mcp after re-enabling ai-mcp, got {st_on}")
            return "POST /api/plugins/reload dynamically disabled (404) & re-enabled (200) /mcp"
        finally:
            cfg_path.write_text(orig_text, encoding="utf-8")
            conn.close()

    # ------------------------------------------------------------------
    # 6. Real TLS HTTPS Hub Check (`--verify-tls-url`)
    # ------------------------------------------------------------------

    def check_tls_hub(self) -> str:
        tls_url = str(self.args.verify_tls_url).rstrip("/")
        conn = self._conn(url=tls_url)
        try:
            for _ in range(5):
                st, _, data, _ = _json_req(conn, "GET", "/api/healthz", base_headers=self.base_headers)
                if st != 200 or not data.get("ok"):
                    raise BlackBoxFailure(f"TLS GET /api/healthz failed: {st} {data!r}")
            st, _, data, _ = _json_req(
                conn,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                base_headers=self.base_headers,
            )
            if st != 200 or len((data.get("result") or {}).get("tools") or []) != 32:
                raise BlackBoxFailure(f"TLS POST /mcp tools/list failed: {st} {data!r}")
        finally:
            conn.close()

        st, hdrs, events = _read_sse_events(
            tls_url,
            base_headers=self.base_headers,
            ca_cert=self.args.ca_cert,
            insecure_tls=self.args.insecure_tls,
            max_events=2,
            timeout_s=5.0,
        )
        if st != 200 or len(events) < 2 or events[0][0] != "snapshot":
            raise BlackBoxFailure(f"TLS SSE /api/stream failed: st={st} events={[e[0] for e in events]}")
        return "TLS HTTPS keep-alive + /mcp + SSE /api/stream verified"

    # ------------------------------------------------------------------
    # 7. ForwardAuth Untrusted Peer Check (`--forward-auth-untrusted-url`)
    # ------------------------------------------------------------------

    def check_forward_auth_untrusted(self) -> str:
        fa_url = str(self.args.forward_auth_untrusted_url).rstrip("/")
        conn = self._conn(url=fa_url)
        try:
            st, _, _, _ = _json_req(
                conn,
                "GET",
                "/api/me",
                extra_headers={
                    "X-Auth-Request-User": "spoofed-admin",
                    "X-Auth-Request-Groups": "admin",
                },
            )
            if st != 401:
                raise BlackBoxFailure(f"ForwardAuth untrusted peer spoofing returned {st}, expected 401")
            return "ForwardAuth rejected spoofed headers from untrusted peer with 401"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 8. Real `HubClient` Black-Box Checks
    # ------------------------------------------------------------------

    def check_hub_client(self) -> str:
        from rexp.hub.client import HubClient

        client = HubClient(
            base_url=self.hub_url,
            token="",
            verify_tls=not self.args.insecure_tls,
            ca_cert=self.args.ca_cert,
            extra_headers=self.base_headers or None,
        )
        snap = client.monitor_snapshot()
        caps = client.slurm_capabilities()
        jobs = client.slurm_jobs()
        hist = client.slurm_history(limit=10)
        if "nodes" not in snap or "gpuTypes" not in caps or "jobs" not in jobs or "jobs" not in hist:
            raise BlackBoxFailure("HubClient responses missing expected top-level keys")
        if self.submitted_job_ids:
            logs = client.slurm_job_logs(self.submitted_job_ids[0], lines=50)
            if not logs.get("ok"):
                raise BlackBoxFailure(f"HubClient.slurm_job_logs failed: {logs!r}")
        tls_note = ""
        if self.args.verify_tls_url:
            tls_client = HubClient(
                base_url=str(self.args.verify_tls_url).rstrip("/"),
                token="",
                verify_tls=not self.args.insecure_tls,
                ca_cert=self.args.ca_cert,
                extra_headers=self.base_headers or None,
            )
            tls_caps = tls_client.slurm_capabilities()
            if "gpuTypes" not in tls_caps:
                raise BlackBoxFailure(f"TLS HubClient.slurm_capabilities missing gpuTypes: {tls_caps!r}")
            tls_note = " + TLS HubClient"
        return f"HubClient black-box API calls{tls_note} passed"

    # ------------------------------------------------------------------
    # 9. Optional Live GPU Hardware eBPF Cgroup Isolation Test
    # ------------------------------------------------------------------

    def check_live_gpu_isolation(self) -> str:
        pairs = [p.strip() for p in (self.args.gpu_nodes or "").split(",") if p.strip()]
        if not pairs:
            return "no --gpu-nodes specified; skipped hardware allocation"
        conn = self._conn()
        tested: list[str] = []
        try:
            for item in pairs:
                if ":" in item:
                    node_name, gpu_type = item.split(":", 1)
                else:
                    node_name, gpu_type = item, ""
                marker = f"GPU_ISO_{node_name}_{uuid.uuid4().hex[:6]}"
                body: dict[str, Any] = {
                    "name": f"rexp-gpu-iso-{node_name}",
                    "nodelist": [node_name],
                    "gpuCount": 1,
                    "cpus": 2,
                    "memMb": 2048,
                    "timeLimit": "00:05:00",
                    "command": f"echo {marker}; echo CVD=$CUDA_VISIBLE_DEVICES; nvidia-smi -L | wc -l",
                }
                if gpu_type:
                    body["gpuType"] = gpu_type
                st, _, res, _ = _json_req(conn, "POST", "/api/plugins/jobs/submit", body=body, base_headers=self.base_headers)
                if st != 200 or not res.get("ok"):
                    raise BlackBoxFailure(f"GPU isolation submit on {item} failed: {st} {res!r}")
                jid = str(res["jobId"])
                try:
                    deadline = time.monotonic() + 60.0
                    content = ""
                    while time.monotonic() < deadline:
                        st_l, _, logs, _ = _json_req(conn, "GET", f"/api/plugins/jobs/{jid}/logs?lines=50", base_headers=self.base_headers)
                        if st_l == 200 and marker in str(logs.get("content") or ""):
                            content = str(logs["content"])
                            break
                        time.sleep(1.0)
                    if marker not in content:
                        raise BlackBoxFailure(f"GPU isolation job {jid} on {item} timed out waiting for output")
                    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                    if lines[-1] != "1":
                        raise BlackBoxFailure(f"GPU isolation on {item} saw {lines[-1]!r} GPUs instead of 1: {content!r}")
                    tested.append(f"{item}(job={jid})")
                finally:
                    try:
                        _json_req(conn, "POST", f"/api/plugins/jobs/{jid}/cancel", body={}, base_headers=self.base_headers)
                    except Exception:
                        pass
            return f"1-GPU cgroup isolation verified on: {', '.join(tested)}"
        finally:
            conn.close()

    def run_all(self) -> int:
        checks: list[tuple[str, Callable[[], str | None]]] = [
            ("http11_keepalive_head_options", self.check_http11_keepalive),
            ("http_framing_and_security", self.check_http_framing_and_security),
            ("mcp_tools_lifecycle", self.check_mcp_full_lifecycle),
            ("jobs_capabilities_interactive_logs", self.check_jobs_and_capabilities),
            ("sse_stream_ping_and_standby", self.check_sse_and_standby),
            ("hub_client_blackbox", self.check_hub_client),
        ]
        if self.args.test_reload_config:
            checks.append(("dynamic_reload_mcp_gate", self.check_dynamic_reload))
        if self.args.verify_tls_url:
            checks.append(("tls_https_keepalive_mcp_sse", self.check_tls_hub))
        if self.args.forward_auth_untrusted_url:
            checks.append(("forward_auth_untrusted_peer", self.check_forward_auth_untrusted))
        if not self.args.skip_gpu_hardware and self.args.gpu_nodes:
            checks.append(("live_gpu_cgroup_isolation", self.check_live_gpu_isolation))

        all_ok = True
        for name, fn in checks:
            if not self.run_check(name, fn):
                all_ok = False

        if self.args.json_report:
            Path(self.args.json_report).write_text(
                json.dumps({"ok": all_ok, "hubUrl": self.hub_url, "results": self.results}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        passed = sum(1 for r in self.results if r["passed"])
        print(f"\nLive Cluster Black-Box Summary: {passed}/{len(self.results)} passed", flush=True)
        return 0 if all_ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="REXP Hub pure black-box & live-cluster system test runner.")
    p.add_argument(
        "--hub-url",
        default=os.environ.get("REXP_HUB_URL", "http://127.0.0.1:8800"),
        help="Target Hub HTTP(S) base URL (default: $REXP_HUB_URL or http://127.0.0.1:8800).",
    )
    p.add_argument(
        "--verify-tls-url",
        default=None,
        help="Optional second HTTPS Hub URL to verify real TLS keep-alive, /mcp, and SSE.",
    )
    p.add_argument(
        "--forward-auth-untrusted-url",
        default=None,
        help="Optional Hub URL configured with forward-auth rejecting this client IP (asserts 401).",
    )
    p.add_argument("--ca-cert", default=None, help="Optional PEM CA/self-signed cert path for TLS verification.")
    p.add_argument("--insecure-tls", action="store_true", help="Disable TLS certificate verification.")
    p.add_argument("--test-reload-config", default=None, help="Optional writable plugins.yaml path to test live reload.")
    p.add_argument("--skip-gpu-hardware", action="store_true", help="Skip physical GPU allocation tests (CI runners).")
    p.add_argument("--gpu-nodes", default="", help="Comma-separated node[:gpu_type] targets for 1-GPU isolation tests.")
    p.add_argument("--auth-header", action="append", default=[], help="Optional extra request header ('Name: Value').")
    p.add_argument("--json-report", default=None, help="Optional output path for JSON summary report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return LiveClusterRunner(parse_args(argv)).run_all()


if __name__ == "__main__":
    raise SystemExit(main())
