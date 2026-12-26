"""Integration & unit tests for Stage 2c: Streamable HTTP MCP (/mcp), /api/ai/skill, /api/ai/config,
heterogeneous `availableGpuTypes`, and Cloud `_require_admin` 401 parity.
"""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.contracts import SubmitJobSpec
from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.modules.ai_mcp import (
    MCP_PROTOCOL_VERSION,
    MCP_SERVER_NAME,
    resolve_public_base_url,
    validate_http_host,
)
from rexp.hub.plugins.modules.cloud import _require_admin as cloud_require_admin
from rexp.hub.plugins.schedulers.slurm import MockSlurmSchedulerPlugin, parse_scontrol_nodes_json
from rexp.version import __version__

PRIVATE_IP_RE = re.compile(
    r"(?<![0-9.])(?:"
    r"10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}|"
    r"192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r")(?![0-9.])"
)


def _raw_http(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | str | dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    payload: bytes | None = None
    if isinstance(body, dict):
        payload = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, str):
        payload = body.encode("utf-8")
    elif isinstance(body, (bytes, bytearray)):
        payload = bytes(body)

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


class TestStreamableHttpMcp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.hub_dir = Path(self.tmp.name) / "hub"
        self.server = make_hub_server(
            str(self.hub_dir),
            "127.0.0.1",
            0,
            mock_mode=True,
            monitoring_mode="on-demand",
            standby_grace_s=0.15,
        )
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server._hub_store.close()
        self.thread.join(timeout=3)
        self.tmp.cleanup()

    def _rpc(
        self,
        payload: dict,
        *,
        headers: dict[str, str] | None = None,
        port: int | None = None,
    ) -> tuple[int, dict[str, str], dict | None]:
        status, resp_hdrs, raw = _raw_http(
            port or self.port,
            "POST",
            "/mcp",
            body=payload,
            headers=headers,
        )
        data = json.loads(raw.decode("utf-8")) if raw else None
        return status, resp_hdrs, data

    def test_mcp_full_handshake_tools_and_safety_guardrails(self):
        # 1. initialize -> protocolVersion 2025-03-26 + Mcp-Session-Id header
        status, hdrs, init_res = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0.0"},
                },
            }
        )
        self.assertEqual(status, 200)
        self.assertIsNotNone(init_res)
        assert init_res is not None
        self.assertEqual(init_res["jsonrpc"], "2.0")
        self.assertEqual(init_res["id"], 1)
        result = init_res["result"]
        self.assertEqual(result["protocolVersion"], MCP_PROTOCOL_VERSION)
        self.assertEqual(result["capabilities"], {"tools": {"listChanged": False}})
        self.assertEqual(result["serverInfo"], {"name": MCP_SERVER_NAME, "version": __version__})
        session_id = hdrs.get("mcp-session-id")
        self.assertTrue(session_id and len(session_id) >= 16)
        sess_hdrs = {"Mcp-Session-Id": session_id}

        # 2. notifications/initialized -> 202 Accepted with empty body
        status, _, notif_res = self._rpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=sess_hdrs,
        )
        self.assertEqual(status, 202)
        self.assertIsNone(notif_res)

        # 3. ping -> {}
        status, _, ping_res = self._rpc({"jsonrpc": "2.0", "id": 2, "method": "ping"}, headers=sess_hdrs)
        self.assertEqual(status, 200)
        assert ping_res is not None
        self.assertEqual(ping_res["result"], {})

        # 4. tools/list -> exactly 12 tools, NEVER exposing cloud_release or destructive cloud power
        status, _, list_res = self._rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, headers=sess_hdrs)
        self.assertEqual(status, 200)
        assert list_res is not None
        tools = list_res["result"]["tools"]
        self.assertEqual(len(tools), 12)
        tool_names = [t["name"] for t in tools]
        expected_names = {
            "monitor_snapshot",
            "node_health_check",
            "slurm_capabilities",
            "slurm_jobs",
            "slurm_history",
            "cloud_instances",
            "cloud_wallet",
            "slurm_submit_job",
            "slurm_cancel_job",
            "slurm_report_job",
            "slurm_drain_gpu",
            "slurm_resume_gpu",
        }
        self.assertEqual(set(tool_names), expected_names)
        for forbidden in ("cloud_release", "cloud_power", "release_instance"):
            self.assertNotIn(forbidden, tool_names)

        # 5. tools/call: monitor_snapshot
        status, _, snap_res = self._rpc(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "monitor_snapshot", "arguments": {}}},
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert snap_res is not None
        self.assertFalse(snap_res["result"]["isError"])
        snap_data = json.loads(snap_res["result"]["content"][0]["text"])
        self.assertEqual(len(snap_data["nodes"]), 4)
        self.assertEqual(snap_data["summary"]["totalGpus"], 14)

        # 6. tools/call: slurm_capabilities (verifies heterogeneous availableGpuTypes)
        status, _, caps_res = self._rpc(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "slurm_capabilities", "arguments": {}}},
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert caps_res is not None
        self.assertFalse(caps_res["result"]["isError"])
        caps_data = json.loads(caps_res["result"]["content"][0]["text"])
        flagship = next(n for n in caps_data["nodes"] if n["name"] == "node-flagship")
        self.assertEqual(flagship["gpuTypes"], {"rtx4090": 2, "rtx5090": 2})
        self.assertEqual(flagship["availableGpuTypes"], {"rtx4090": 1, "rtx5090": 1})

        # 7. tools/call: slurm_submit_job
        status, _, sub_res = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "slurm_submit_job",
                    "arguments": {
                        "name": "mcp-eval",
                        "command": "python eval.py",
                        "gpu_count": 1,
                        "gpu_type": "rtx5090",
                        "features": ["bf16", "fp8"],
                    },
                },
            },
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert sub_res is not None
        self.assertFalse(sub_res["result"]["isError"])
        sub_data = json.loads(sub_res["result"]["content"][0]["text"])
        self.assertTrue(sub_data["ok"])
        job_id = sub_data["jobId"]

        # 8. tools/call: slurm_report_job
        status, _, rep_res = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "slurm_report_job",
                    "arguments": {"job_id": job_id, "progress": 55.0, "stage": "eval", "metrics": {"acc": 0.91}},
                },
            },
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert rep_res is not None
        self.assertFalse(rep_res["result"]["isError"])

        # 9. tools/call: slurm_cancel_job(confirm=False) MUST be rejected with isError=True
        status, _, cancel_denied = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "slurm_cancel_job", "arguments": {"job_id": job_id, "confirm": False}},
            },
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert cancel_denied is not None
        self.assertTrue(cancel_denied["result"]["isError"])
        denied_payload = json.loads(cancel_denied["result"]["content"][0]["text"])
        self.assertEqual(denied_payload["code"], "CONFIRMATION_REQUIRED")

        # 10. tools/call: slurm_cancel_job(confirm=True) succeeds
        status, _, cancel_ok = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "slurm_cancel_job", "arguments": {"job_id": job_id, "confirm": True}},
            },
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert cancel_ok is not None
        self.assertFalse(cancel_ok["result"]["isError"])
        ok_payload = json.loads(cancel_ok["result"]["content"][0]["text"])
        self.assertEqual(ok_payload["state"], "cancelled")

        # 11. tools/call: cloud_instances & cloud_wallet
        status, _, cloud_res = self._rpc(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "cloud_instances", "arguments": {}}},
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert cloud_res is not None
        self.assertFalse(cloud_res["result"]["isError"])
        cloud_data = json.loads(cloud_res["result"]["content"][0]["text"])
        self.assertGreaterEqual(len(cloud_data["instances"]), 2)

        status, _, wallet_res = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "cloud_wallet", "arguments": {"provider": "autodl"}},
            },
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert wallet_res is not None
        self.assertFalse(wallet_res["result"]["isError"])

        # 12. tools/call: node_health_check
        status, _, health_res = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "node_health_check", "arguments": {"node_id": "node-kss"}},
            },
            headers=sess_hdrs,
        )
        self.assertEqual(status, 200)
        assert health_res is not None
        self.assertFalse(health_res["result"]["isError"])

        # 13. GET /mcp -> 405 Method Not Allowed with Allow: POST, DELETE
        status, get_hdrs, _ = _raw_http(self.port, "GET", "/mcp")
        self.assertEqual(status, 405)
        self.assertIn("POST", get_hdrs.get("allow", ""))
        self.assertIn("DELETE", get_hdrs.get("allow", ""))

        # 14. DELETE /mcp -> 204 No Content
        status, _, del_raw = _raw_http(self.port, "DELETE", "/mcp", headers=sess_hdrs)
        self.assertEqual(status, 204)
        self.assertEqual(del_raw, b"")

    def test_mcp_jsonrpc_error_codes(self):
        # Invalid JSON -> -32700 Parse error
        status, _, raw = _raw_http(
            self.port,
            "POST",
            "/mcp",
            body=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        err_parse = json.loads(raw.decode("utf-8"))
        self.assertEqual(err_parse["error"]["code"], -32700)

        # Unknown method -> -32601 Method not found
        status, _, err_method = self._rpc({"jsonrpc": "2.0", "id": 100, "method": "nonexistent/method"})
        self.assertEqual(status, 200)
        assert err_method is not None
        self.assertEqual(err_method["error"]["code"], -32601)

        # Missing required parameter -> -32602 Invalid params
        status, _, err_params = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {"name": "node_health_check", "arguments": {}},
            }
        )
        self.assertEqual(status, 200)
        assert err_params is not None
        self.assertEqual(err_params["error"]["code"], -32602)

        # Unknown tool name -> -32602 Invalid params
        status, _, err_tool = self._rpc(
            {
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {"name": "cloud_release", "arguments": {}},
            }
        )
        self.assertEqual(status, 200)
        assert err_tool is not None
        self.assertEqual(err_tool["error"]["code"], -32602)

    def test_forward_auth_rbac_for_mcp_and_ai_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp2:
            srv2 = make_hub_server(
                str(Path(tmp2) / "hub"),
                "127.0.0.1",
                0,
                mock_mode=True,
                kernel_config={
                    "auth": {"strategy": "forward-auth"},
                    "plugins": {"auth": {"forward-auth": {"enabled": True, "trustProxyHeaders": True}}},
                },
            )
            t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
            t2.start()
            try:
                p2 = srv2.server_port
                # Unauthenticated -> HTTP 401 on /mcp, /api/ai/skill, /api/ai/config
                self.assertEqual(
                    self._rpc({"jsonrpc": "2.0", "id": 1, "method": "ping"}, port=p2)[0],
                    401,
                )
                self.assertEqual(_raw_http(p2, "GET", "/api/ai/skill")[0], 401)
                self.assertEqual(_raw_http(p2, "GET", "/api/ai/config")[0], 401)

                viewer_hdrs = {"X-Auth-Request-User": "student1", "X-Auth-Request-Groups": "students"}
                admin_hdrs = {"X-Auth-Request-User": "boss", "X-Auth-Request-Groups": "admin"}

                # Viewer can call read-only tools -> isError=False
                for ro_tool in ("monitor_snapshot", "slurm_capabilities", "cloud_instances"):
                    st, _, res = self._rpc(
                        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": ro_tool, "arguments": {}}},
                        headers=viewer_hdrs,
                        port=p2,
                    )
                    self.assertEqual(st, 200)
                    assert res is not None
                    self.assertFalse(res["result"]["isError"], f"Expected viewer to call {ro_tool}")

                # Viewer CANNOT call write or admin tools -> isError=True
                for denied_call in (
                    {"name": "slurm_submit_job", "arguments": {"name": "j", "command": "echo hi"}},
                    {"name": "slurm_cancel_job", "arguments": {"job_id": "101", "confirm": True}},
                    {"name": "slurm_report_job", "arguments": {"job_id": "101", "progress": 10}},
                    {"name": "slurm_drain_gpu", "arguments": {"node": "node-win-b", "gpu_index": 0}},
                    {"name": "slurm_resume_gpu", "arguments": {"node": "node-win-b", "gpu_index": 0}},
                ):
                    st, _, res = self._rpc(
                        {"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": denied_call},
                        headers=viewer_hdrs,
                        port=p2,
                    )
                    self.assertEqual(st, 200)
                    assert res is not None
                    self.assertTrue(res["result"]["isError"], f"Expected viewer denied on {denied_call['name']}")
                    body = json.loads(res["result"]["content"][0]["text"])
                    self.assertEqual(body["code"], "FORBIDDEN")

                # Admin CAN call admin tools -> isError=False
                st, _, dr = self._rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 30,
                        "method": "tools/call",
                        "params": {"name": "slurm_drain_gpu", "arguments": {"node": "node-win-b", "gpu_index": 0, "reason": "maint"}},
                    },
                    headers=admin_hdrs,
                    port=p2,
                )
                self.assertEqual(st, 200)
                assert dr is not None
                self.assertFalse(dr["result"]["isError"])
            finally:
                srv2.shutdown()
                srv2.server_close()
                srv2._hub_store.close()
                t2.join(timeout=3)

    def test_ai_skill_markdown_and_json_and_config_with_host_hardening(self):
        # Markdown format (default & Accept: text/markdown)
        status, hdrs, raw_md = _raw_http(self.port, "GET", "/api/ai/skill", headers={"Accept": "text/markdown"})
        self.assertEqual(status, 200)
        self.assertIn("text/markdown", hdrs.get("content-type", ""))
        md_text = raw_md.decode("utf-8")
        self.assertIn("name: rexp-cluster", md_text)
        self.assertIn("bf16", md_text)
        self.assertIn("fp8", md_text)
        self.assertIn("nvlink", md_text)
        self.assertIn("confirm: true", md_text)
        self.assertIn("Extra", md_text)
        self.assertIsNone(PRIVATE_IP_RE.search(md_text), f"Private IP leaked into dynamic SKILL.md:\n{md_text}")

        # JSON format (?format=json)
        status, hdrs, raw_json = _raw_http(self.port, "GET", "/api/ai/skill?format=json")
        self.assertEqual(status, 200)
        self.assertIn("application/json", hdrs.get("content-type", ""))
        skill_json = json.loads(raw_json.decode("utf-8"))
        self.assertEqual(skill_json["version"], __version__)
        self.assertIn("markdown", skill_json)
        self.assertIn("generatedAt", skill_json)
        summary = skill_json["capabilitiesSummary"]
        self.assertTrue(summary["schedulerAvailable"])
        self.assertEqual(summary["toolsCount"], 12)
        self.assertEqual(summary["availableGpuTypes"]["rtx4090"], 1)
        self.assertEqual(summary["availableGpuTypes"]["rtx5090"], 1)
        self.assertIsNone(PRIVATE_IP_RE.search(skill_json["markdown"]))

        # GET /api/ai/config with clean forwarded proto + allowlisted public host
        with mock.patch.dict(os.environ, {"REXP_ALLOWED_HOSTS": "hub.lab.example"}):
            status, _, cfg_raw = _raw_http(
                self.port,
                "GET",
                "/api/ai/config",
                headers={"Host": "hub.lab.example:8443", "X-Forwarded-Proto": "https"},
            )
            self.assertEqual(status, 200)
            cfg = json.loads(cfg_raw.decode("utf-8"))
            self.assertEqual(cfg["protocolVersion"], MCP_PROTOCOL_VERSION)
            self.assertEqual(cfg["baseUrl"], "https://hub.lab.example:8443")
            self.assertEqual(cfg["mcpUrl"], "https://hub.lab.example:8443/mcp")
            self.assertEqual(cfg["skillUrl"], "https://hub.lab.example:8443/api/ai/skill")
            self.assertEqual(cfg["toolsCount"], 12)
            self.assertEqual(len(cfg["tools"]), 12)
            self.assertEqual(
                cfg["clients"]["claude"],
                "claude mcp add --transport http rexp https://hub.lab.example:8443/mcp",
            )
            self.assertEqual(
                cfg["clients"]["codex"],
                "codex mcp add rexp --url https://hub.lab.example:8443/mcp",
            )
            agy_parsed = json.loads(cfg["clients"]["agy"])
            self.assertEqual(agy_parsed["mcpServers"]["rexp"]["url"], "https://hub.lab.example:8443/mcp")
            self.assertIn("curl", cfg["clients"]["skillInstall"])
            self.assertIn("https://hub.lab.example:8443/api/ai/skill", cfg["clients"]["skillInstall"])

        # Host header injection & unallowlisted DNS-rebinding Host MUST return 403
        status, _, _ = _raw_http(
            self.port,
            "GET",
            "/api/ai/config",
            headers={"Host": "evil.example;rm -rf /", "X-Forwarded-Proto": "javascript"},
        )
        self.assertEqual(status, 403)
        status, _, _ = _raw_http(
            self.port,
            "GET",
            "/api/ai/config",
            headers={"Host": "rebind.evil.example"},
        )
        self.assertEqual(status, 403)

        # Defense-in-depth in resolve_public_base_url still falls back safely on bad headers
        fallback_url = resolve_public_base_url(
            {"host": "evil.example;rm -rf /", "x-forwarded-proto": "javascript"},
            {"port": self.port},
        )
        self.assertEqual(fallback_url, f"http://127.0.0.1:{self.port}")
        self.assertIsNone(validate_http_host("evil.example;id"))
        self.assertIsNone(validate_http_host("bad..host"))
        self.assertIsNone(validate_http_host("host:99999"))
        self.assertEqual(validate_http_host("[::1]:8800"), "[::1]:8800")

    def test_mcp_csrf_host_chunked_dos_batch_limit_nan_session_ttl_and_skill_fallback(self):
        ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8")

        # 1. CSRF: text/plain + cross-origin Origin on /mcp -> 403; text/plain alone -> 415
        st, _, _ = _raw_http(
            self.port,
            "POST",
            "/mcp",
            body=ping_bytes,
            headers={"Content-Type": "text/plain", "Origin": "https://evil.example"},
        )
        self.assertEqual(st, 403)
        st, _, _ = _raw_http(
            self.port,
            "POST",
            "/mcp",
            body=ping_bytes,
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(st, 415)
        st, _, _ = _raw_http(
            self.port,
            "POST",
            "/mcp",
            body=ping_bytes,
            headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(st, 403)

        # 2. DNS rebinding malicious Host on /mcp -> 403
        st, _, _ = _raw_http(
            self.port,
            "POST",
            "/mcp",
            body=ping_bytes,
            headers={"Content-Type": "application/json", "Host": "attacker.example"},
        )
        self.assertEqual(st, 403)

        # 3. Same-origin application/json on /mcp -> 200
        st, _, raw = _raw_http(
            self.port,
            "POST",
            "/mcp",
            body=ping_bytes,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Origin": f"http://127.0.0.1:{self.port}",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw.decode("utf-8"))["result"], {})

        # 4. Negative chunked size DoS MUST be rejected with HTTP 400 (never bypassing max_size)
        def _send_raw_tcp(payload: bytes) -> bytes:
            with socket.create_connection(("127.0.0.1", self.port), timeout=5) as sock:
                sock.sendall(payload)
                sock.shutdown(socket.SHUT_WR)
                chunks = []
                while True:
                    buf = sock.recv(4096)
                    if not buf:
                        break
                    chunks.append(buf)
                return b"".join(chunks)

        neg_chunk_req = (
            f"POST /mcp HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Connection: close\r\n\r\n"
            f"-1\r\n"
            f"0\r\n\r\n"
        ).encode("ascii")
        resp_neg = _send_raw_tcp(neg_chunk_req)
        self.assertTrue(resp_neg.startswith(b"HTTP/1.0 400") or resp_neg.startswith(b"HTTP/1.1 400"), resp_neg[:120])

        # Missing CRLF chunk terminator MUST be rejected with 400
        bad_term_req = (
            f"POST /mcp HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Connection: close\r\n\r\n"
            f"{len(ping_bytes):x}\r\n"
        ).encode("ascii") + ping_bytes + b"XX0\r\n\r\n"
        resp_bad_term = _send_raw_tcp(bad_term_req)
        self.assertTrue(resp_bad_term.startswith(b"HTTP/1.0 400") or resp_bad_term.startswith(b"HTTP/1.1 400"), resp_bad_term[:120])

        # Valid chunked request succeeds with 200
        ok_chunk_req = (
            f"POST /mcp HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Connection: close\r\n\r\n"
            f"{len(ping_bytes):x}\r\n"
        ).encode("ascii") + ping_bytes + b"\r\n0\r\n\r\n"
        resp_ok_chunk = _send_raw_tcp(ok_chunk_req)
        self.assertTrue(resp_ok_chunk.startswith(b"HTTP/1.0 200") or resp_ok_chunk.startswith(b"HTTP/1.1 200"), resp_ok_chunk[:120])

        # 5. JSON-RPC batch > 64 -> 400; NaN / Infinity -> 400
        big_batch = [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in range(65)]
        st, _, raw = _raw_http(
            self.port,
            "POST",
            "/mcp",
            body=json.dumps(big_batch).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(raw.decode("utf-8"))["error"]["code"], -32600)

        for bad_const in (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":NaN}}', b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":Infinity}}'):
            st, _, raw = _raw_http(
                self.port,
                "POST",
                "/mcp",
                body=bad_const,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st, 400)
            self.assertEqual(json.loads(raw.decode("utf-8"))["error"]["code"], -32700)

        # 6. Mcp-Session-Id: unknown, deleted, and TTL-expired sessions return HTTP 404
        st, _, _ = self._rpc({"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Mcp-Session-Id": "nonexistent-sid"})
        self.assertEqual(st, 404)

        st, init_hdrs, _ = self._rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(st, 200)
        sid = init_hdrs["mcp-session-id"]
        st, _, _ = _raw_http(self.port, "DELETE", "/mcp", headers={"Mcp-Session-Id": sid})
        self.assertEqual(st, 204)
        # Reusing deleted session -> 404
        st, _, _ = self._rpc({"jsonrpc": "2.0", "id": 2, "method": "ping"}, headers={"Mcp-Session-Id": sid})
        self.assertEqual(st, 404)

        # Simulate TTL expiration (3600s idle) -> lazy purge returns 404
        st, init_hdrs2, _ = self._rpc({"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}})
        sid2 = init_hdrs2["mcp-session-id"]
        ai_mod = self.server._hub_kernel.plugin_host.modules["ai-mcp"]["plugin"]
        with ai_mod._sessions_lock:
            ai_mod._sessions[sid2] = time.time() - 3700.0
        st, _, _ = self._rpc({"jsonrpc": "2.0", "id": 4, "method": "ping"}, headers={"Mcp-Session-Id": sid2})
        self.assertEqual(st, 404)

        # 7. GET /api/ai/skill gracefully degrades even when scheduler raises unexpected Exception
        sched = self.server._hub_kernel.plugin_host.get_active_scheduler()
        with mock.patch.object(sched, "list_nodes", side_effect=RuntimeError("scontrol crashed")):
            st, _, raw_json = _raw_http(self.port, "GET", "/api/ai/skill?format=json")
            self.assertEqual(st, 200)
            skill_data = json.loads(raw_json.decode("utf-8"))
            self.assertFalse(skill_data["capabilitiesSummary"]["schedulerAvailable"])
            self.assertIn("name: rexp-cluster", skill_data["markdown"])

    def test_ai_mcp_module_can_be_disabled_via_plugin_manifest(self):
        with tempfile.TemporaryDirectory() as tmp3:
            srv3 = make_hub_server(
                str(Path(tmp3) / "hub"),
                "127.0.0.1",
                0,
                mock_mode=True,
                kernel_config={"plugins": {"modules": {"ai-mcp": {"enabled": False}}}},
            )
            t3 = threading.Thread(target=srv3.serve_forever, daemon=True)
            t3.start()
            try:
                p3 = srv3.server_port
                self.assertEqual(_raw_http(p3, "POST", "/mcp", body={"jsonrpc": "2.0", "id": 1, "method": "ping"})[0], 404)
                self.assertEqual(_raw_http(p3, "GET", "/api/ai/skill")[0], 404)
                self.assertEqual(_raw_http(p3, "GET", "/api/ai/config")[0], 404)
            finally:
                srv3.shutdown()
                srv3.server_close()
                srv3._hub_store.close()
                t3.join(timeout=3)

    def test_heterogeneous_available_gpu_types_and_cloud_401_parity(self):
        # 1. parse_scontrol_nodes_json on mixed 2x4090 + 2x5090 node with per-type allocation & drains
        mixed_payload = {
            "nodes": [
                {
                    "name": "node-mixed",
                    "hostname": "mixed-host",
                    "state": ["MIXED", "DEGRADED"],
                    "partitions": ["zone-a"],
                    "cpus": 64,
                    "alloc_cpus": 16,
                    "alloc_idle_cpus": 48,
                    "real_memory": 512000,
                    "alloc_memory": 64000,
                    "features": ["fp16", "bf16", "fp8", "fp4"],
                    "active_features": ["fp16", "bf16", "fp8", "fp4"],
                    "gres": "gpu:rtx4090:2(S:0),gpu:rtx5090:2(S:1)",
                    "gres_used": "gpu:rtx4090:1(IDX:0),gpu:rtx5090:1(IDX:2)",
                    "drained_tres": [
                        # Drained index 3 (rtx5090) without explicit :type suffix, plus overlap on already-allocated idx 0!
                        {"index": "3", "reason": "manual_exclude:maint", "tres_name": "gres/gpu", "uuid": ""},
                        {"index": "0", "reason": "external_process:overlap", "tres_name": "gres/gpu:rtx4090", "uuid": ""},
                    ],
                }
            ]
        }
        nodes = parse_scontrol_nodes_json(mixed_payload)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0]["gpuTypes"], {"rtx4090": 2, "rtx5090": 2})
        # rtx4090: idx 0 is both allocated & drained -> 1 unavailable -> 1 available
        # rtx5090: idx 2 allocated + idx 3 drained -> 2 unavailable -> 0 available
        self.assertEqual(nodes[0]["availableGpuTypes"], {"rtx4090": 1, "rtx5090": 0})
        self.assertEqual(nodes[0]["availableGpus"], 1)

        # 2. MockSlurmSchedulerPlugin heterogeneous matching & single-GPU drain/resume per type
        ms = MockSlurmSchedulerPlugin()
        flagship = next(n for n in ms.list_nodes() if n["name"] == "node-flagship")
        self.assertEqual(flagship["availableGpuTypes"], {"rtx4090": 1, "rtx5090": 1})

        # Requesting 2x rtx5090 on node-flagship (which only has 1x rtx5090 free, even though total availableGpus=2!) MUST queue
        sub_2x5090 = ms.submit_job(
            SubmitJobSpec(name="need-2x5090", command="python train.py", gpu_type="rtx5090", gpu_count=2)
        )
        self.assertEqual(sub_2x5090["state"], "queued")

        # Draining GPU index 3 on node-flagship reduces rtx5090 availability to 0 while keeping rtx4090 at 1
        ms.drain_gpu("node-flagship", 3, "manual_exclude:test")
        flagship_after_drain = next(n for n in ms.list_nodes() if n["name"] == "node-flagship")
        self.assertEqual(flagship_after_drain["availableGpuTypes"], {"rtx4090": 1, "rtx5090": 0})
        self.assertEqual(flagship_after_drain["drainedGpus"][0]["gpuType"], "rtx5090")

        ms.resume_gpu("node-flagship", 3)
        flagship_after_resume = next(n for n in ms.list_nodes() if n["name"] == "node-flagship")
        self.assertEqual(flagship_after_resume["availableGpuTypes"], {"rtx4090": 1, "rtx5090": 1})

        # 3. Cloud `_require_admin` returns 401 when user is None (parity with jobs.py)
        with self.assertRaises(RouteError) as ctx_401:
            cloud_require_admin({"user": None})
        self.assertEqual(ctx_401.exception.status, 401)
        self.assertEqual(ctx_401.exception.code, "UNAUTHORIZED")


if __name__ == "__main__":
    unittest.main()
