"""100% Real Black-Box HTTP/1.1, TLS, IPv6, ForwardAuth, Streamable MCP, Slurm CLI & HubClient Tests."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import yaml

from rexp.hub.client import HubClient, HubClientError
from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.contracts import build_safe_remote_log_tail_cmd
from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard
from rexp.hub.plugins.schedulers.slurm import SlurmSchedulerPlugin
from rexp.hub.service import HubError, HubService
from rexp.hub.store import HubStore


_BLACKBOX_SLURM_SHIM = r"""
import json, os, pathlib, subprocess, sys, time

STATE_FILE = pathlib.Path(os.environ["REXP_BB_SLURM_STATE"])
LOG_DIR = pathlib.Path(os.environ["REXP_BB_LOG_DIR"])
LOG_DIR.mkdir(parents=True, exist_ok=True)

def load_state():
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    now = int(time.time())
    return {
        "next_id": 900,
        "nodes": [
            {
                "name": "node-mixed-a",
                "hostname": "node-mixed-a",
                "state": ["IDLE", "DEGRADED"],
                "partitions": ["zone-a"],
                "features": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
                "active_features": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
                "cpus": 32,
                "real_memory": 128000,
                "gres": "gpu:v100_faulty:1(S:0),gpu:rtx4080s:1(S:0)",
                "gres_used": "gpu:v100_faulty:0(IDX:N/A),gpu:rtx4080s:0(IDX:N/A)",
                "drained_tres": [
                    {"tres_name": "gres/gpu:v100_faulty", "index": 0, "reason": "hardware_fault:dead_v100", "uuid": "GPU-FAULT-0"}
                ],
                "boot_time": {"set": True, "infinite": False, "number": now - 3600},
                "slurmd_start_time": {"set": True, "infinite": False, "number": now - 3500},
                "version": "26.11.1",
            },
            {
                "name": "node-offline-a",
                "hostname": "node-offline-a",
                "state": ["UNKNOWN", "NOT_RESPONDING"],
                "partitions": ["zone-a"],
                "features": ["fp16", "zone-a"],
                "active_features": [],
                "cpus": 16,
                "real_memory": 64000,
                "gres": "gpu:rtx2080ti:2(S:0)",
                "gres_used": "gpu:rtx2080ti:0(IDX:N/A)",
                "drained_tres": [],
                "boot_time": {"set": True, "infinite": False, "number": 0},
                "slurmd_start_time": {"set": True, "infinite": False, "number": 0},
                "version": "26.11.1",
            },
        ],
        "jobs": [],
        "history": [],
    }

def save_state(st):
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st), encoding="utf-8")
    tmp.replace(STATE_FILE)

cmd = sys.argv[1]
args = sys.argv[2:]
st = load_state()

if cmd == "scontrol":
    if args[:2] == ["show", "node"] and "--json" in args:
        print(json.dumps({"meta": {"slurm": {"release": "26.11.1", "cluster": "bb-test"}, "plugin": {"data_parser": "data_parser/v0.0.46"}}, "nodes": st["nodes"], "errors": []}))
        sys.exit(0)
    if args[:2] == ["show", "job"] and "--json" in args:
        jid = args[2]
        print(json.dumps({"jobs": [j for j in st["jobs"] if str(j["job_id"]) == str(jid)], "errors": []}))
        sys.exit(0)
    if args[:1] == ["update"]:
        kv = dict(a.split("=", 1) for a in args[1:] if "=" in a)
        node_name = kv.get("NodeName", "")
        idx = int(kv.get("Index", "-1"))
        action = kv.get("Action", "")
        reason = kv.get("Reason", "")
        for n in st["nodes"]:
            if n["name"] == node_name:
                drained = [d for d in n["drained_tres"] if int(d["index"]) != idx]
                if action == "Drain":
                    drained.append({"tres_name": "gres/gpu:rtx4080s", "index": idx, "reason": reason, "uuid": ""})
                n["drained_tres"] = drained
        save_state(st)
        print("ok")
        sys.exit(0)
    sys.exit(0)

if cmd == "squeue":
    target = args[args.index("-j") + 1] if "-j" in args else None
    print(json.dumps({"jobs": [j for j in st["jobs"] if target is None or str(j["job_id"]) == str(target)], "errors": []}))
    sys.exit(0)

if cmd == "sacct":
    target = args[args.index("-j") + 1] if "-j" in args else None
    print(json.dumps({"jobs": [j for j in st["history"] if target is None or str(j["job_id"]) == str(target)], "errors": []}))
    sys.exit(0)

if cmd == "sbatch":
    jid = st["next_id"]
    st["next_id"] += 1
    out_tpl = str(LOG_DIR / "rexp-slurm-%j.out")
    name, wrap, comment = "job", "", ""
    for a in args:
        if a.startswith("--job-name="): name = a.split("=", 1)[1]
        elif a.startswith("--wrap="): wrap = a.split("=", 1)[1]
        elif a.startswith("--output="): out_tpl = a.split("=", 1)[1]
        elif a.startswith("--comment="): comment = a.split("=", 1)[1]
    out_path = out_tpl.replace("%j", str(jid)).replace("%J", str(jid))
    now = int(time.time())
    if comment == "rexp:interactive":
        st["jobs"].append({
            "job_id": jid, "name": name, "user_name": "tester", "partition": "zone-a",
            "job_state": ["RUNNING"], "state_reason": "None", "nodes": "node-mixed-a", "batch_host": "node-mixed-a",
            "cpus": {"set": True, "number": 2}, "memory_per_node": {"set": True, "number": 4096},
            "submit_time": {"set": True, "number": now}, "start_time": {"set": True, "number": now},
            "standard_output": out_path, "command": wrap, "comment": comment,
            "current_working_directory": str(LOG_DIR),
        })
        pathlib.Path(out_path).write_text(f"interactive session {jid} ready on node-mixed-a\n", encoding="utf-8")
    else:
        pathlib.Path(out_path).write_text(f"BLACKBOX_LOG_OK job={jid} cmd={wrap}\n", encoding="utf-8")
        st["history"].append({
            "job_id": jid, "name": name, "user": "tester", "partition": "zone-a",
            "state": {"current": ["COMPLETED"], "reason": "None"},
            "nodes": "node-mixed-a", "required": {"CPUs": 1},
            "time": {"submission": now, "start": now, "end": now + 1, "elapsed": 1},
            "tres": {"allocated": [], "requested": []}, "stdout": out_path,
            "comment": {"job": comment}, "exit_code": {"return_code": {"set": True, "number": 0}},
        })
    save_state(st)
    print(f"Submitted batch notice\n{jid};bb-test")
    sys.exit(0)

if cmd == "scancel":
    st.setdefault("scancel_calls", []).append(list(args))
    pending_only = False
    jids = []
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--state="):
            pending_only = a.split("=", 1)[1].strip().upper() == "PENDING"
            i += 1
        elif a == "--state" and i + 1 < len(args):
            pending_only = args[i + 1].strip().upper() == "PENDING"
            i += 2
        elif a.startswith("-"):
            i += 1
        else:
            jids.append(str(a))
            i += 1
    kept = []
    for j in st["jobs"]:
        if str(j["job_id"]) in jids:
            if j.pop("flip_to_running_on_scancel", False):
                j["job_state"] = ["RUNNING"]
            raw_states = [str(s).strip().upper() for s in (j.get("job_state") or []) if str(s).strip()]
            if pending_only:
                if raw_states == ["PENDING"]:
                    continue
                kept.append(j)
                continue
            continue
        kept.append(j)
    st["jobs"] = kept
    save_state(st)
    sys.exit(0)
"""


def _install_bb_slurm_wrappers(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "_bb_slurm_shim.py"
    shim.write_text(_BLACKBOX_SLURM_SHIM, encoding="utf-8")
    for name in ("scontrol", "squeue", "sbatch", "scancel", "sacct"):
        if os.name == "nt":
            wrapper = bin_dir / f"{name}.cmd"
            wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{shim}" {name} %*\r\n', encoding="ascii")
        else:
            wrapper = bin_dir / name
            wrapper.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{shim}" {name} "$@"\n', encoding="utf-8")
            wrapper.chmod(0o755)


def _raw_tcp(host: str, port: int, payload: bytes, *, half_close: bool = False) -> bytes:
    with socket.create_connection((host, port), timeout=5.0) as s:
        s.settimeout(4.0)
        s.sendall(payload)
        if half_close:
            try:
                s.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        chunks: list[bytes] = []
        while True:
            try:
                b = s.recv(4096)
            except (socket.timeout, TimeoutError):
                break
            if not b:
                break
            chunks.append(b)
        return b"".join(chunks)


class TestBlackBoxHttpMcpSlurm(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._td.name)
        self.bin_dir = self.root / "bin"
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir()
        self.state_file = self.root / "slurm_state.json"
        _install_bb_slurm_wrappers(self.bin_dir)

        self._orig_env = {
            "PATH": os.environ.get("PATH", ""),
            "REXP_BB_SLURM_STATE": os.environ.get("REXP_BB_SLURM_STATE"),
            "REXP_BB_LOG_DIR": os.environ.get("REXP_BB_LOG_DIR"),
            "REXP_SLURM_LOG_DIR": os.environ.get("REXP_SLURM_LOG_DIR"),
        }
        os.environ["PATH"] = str(self.bin_dir) + os.pathsep + self._orig_env["PATH"]
        os.environ["REXP_BB_SLURM_STATE"] = str(self.state_file)
        os.environ["REXP_BB_LOG_DIR"] = str(self.log_dir)
        os.environ["REXP_SLURM_LOG_DIR"] = str(self.log_dir)

        self.plugins_yaml = self.root / "plugins.yaml"
        self.plugins_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "monitoring": {"mode": "on-demand", "standbyGraceSeconds": 1},
                    "plugins": {
                        "schedulers": {"slurm": {"enabled": True, "logDir": self.log_dir.as_posix()}},
                        "providers": {
                            "static-ssh": {
                                "enabled": True,
                                "hosts": [
                                    {
                                        "id": "node-mixed-a",
                                        "name": "Local Slurm Mixed Node",
                                        "local": True,
                                        "slurmNode": "node-mixed-a",
                                        "os": "linux",
                                        "accelerator": "none",
                                        "noGpu": True,
                                        "zone": "zone-a",
                                    }
                                ],
                            }
                        },
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        self.server = make_hub_server(
            str(self.root / "hub"),
            "127.0.0.1",
            0,
            plugins_config_path=self.plugins_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=300,
        )
        self.port = self.server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._srv_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._srv_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._srv_thread.join(timeout=3.0)
        os.environ["PATH"] = self._orig_env["PATH"]
        for k in ("REXP_BB_SLURM_STATE", "REXP_BB_LOG_DIR", "REXP_SLURM_LOG_DIR"):
            if self._orig_env[k] is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = self._orig_env[k]
        import gc

        gc.collect()
        for attempt in range(5):
            try:
                self._td.cleanup()
                return
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.08)

    def test_http11_keepalive_chunked_partial_dup_headers_head_options_csrf(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            first_fd = None
            for _ in range(12):
                conn.request("GET", "/api/healthz")
                r = conn.getresponse()
                body = r.read()
                self.assertEqual(r.status, 200)
                self.assertTrue(json.loads(body)["ok"])
                assert conn.sock is not None
                if first_fd is None:
                    first_fd = conn.sock.fileno()
                else:
                    self.assertEqual(conn.sock.fileno(), first_fd)

            # HEAD returns 0 body bytes with Content-Length > 0
            conn.request("HEAD", "/api/healthz")
            rh = conn.getresponse()
            self.assertEqual(rh.status, 200)
            self.assertEqual(rh.read(), b"")
            self.assertGreater(int(rh.getheader("Content-Length") or "0"), 0)

            # OPTIONS /mcp exposes MCP-Protocol-Version
            conn.request("OPTIONS", "/mcp")
            ro = conn.getresponse()
            self.assertEqual(ro.status, 204)
            self.assertEqual(ro.read(), b"")
            self.assertIn("MCP-Protocol-Version", ro.getheader("Access-Control-Allow-Headers") or "")

            # SPA route vs missing static file (404, NOT 401!)
            conn.request("GET", "/jobs")
            rs = conn.getresponse()
            rs.read()
            self.assertEqual(rs.status, 200)
            conn.request("GET", "/nonexistent-bundle.js")
            rm = conn.getresponse()
            rm.read()
            self.assertEqual(rm.status, 404)
        finally:
            conn.close()

        # Chunked JSON POST on /api/plugins/jobs/submit AND /mcp
        c_body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
        raw_chunked = (
            f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            f"{len(c_body):x}\r\n"
        ).encode("ascii") + c_body + b"\r\n0\r\n\r\n"
        resp_c = _raw_tcp("127.0.0.1", self.port, raw_chunked)
        self.assertIn(b"200 OK", resp_c)
        _, body_c = resp_c.split(b"\r\n\r\n", 1)
        self.assertEqual(json.loads(body_c.decode("utf-8")).get("result"), {})

        # Partial Content-Length -> 400 Connection: close
        raw_partial = (
            f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: 500\r\n\r\n{{\"x\":"
        ).encode("ascii")
        resp_p = _raw_tcp("127.0.0.1", self.port, raw_partial, half_close=True)
        self.assertIn(b"400 ", resp_p)
        self.assertIn(b"connection: close", resp_p.lower())

        # Duplicate Host & duplicate Mcp-Session-Id -> 400 Connection: close
        for bad_hdr in (
            f"GET /api/me HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nHost: 127.0.0.1:{self.port}\r\n\r\n",
            f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nMcp-Session-Id: a\r\nMcp-Session-Id: b\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}",
        ):
            r_dup = _raw_tcp("127.0.0.1", self.port, bad_hdr.encode("ascii"))
            self.assertIn(b"400 ", r_dup)
            self.assertIn(b"connection: close", r_dup.lower())

        # CSRF & Host allowlist checks (including legacy /api/v1/hub/*!)
        for path, hdrs, exp in (
            ("/api/me", {"Host": "evil.example.com"}, 403),
            ("/api/plugins/jobs/submit", {"Origin": "http://evil.example.com", "Content-Type": "application/json"}, 403),
            ("/api/plugins/jobs/submit", {"Origin": "", "Content-Type": "application/json"}, 403),
            ("/api/plugins/jobs/submit", {"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"}, 403),
            ("/api/v1/hub/auth/login", {"Origin": "http://evil.example.com", "Content-Type": "application/json"}, 403),
            ("/api/plugins/jobs/submit", {"Content-Type": "text/plain"}, 415),
        ):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
            try:
                method = "GET" if path == "/api/me" else "POST"
                c.request(method, path, body=None if method == "GET" else b"{}", headers=hdrs)
                resp = c.getresponse()
                resp.read()
                self.assertEqual(resp.status, exp, f"{path} {hdrs} -> {resp.status}")
            finally:
                c.close()

    def test_mcp_13_tools_slurm_logs_interactive_unregistered_node_and_hub_client(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            def _rpc(payload, sid=None, path="/mcp"):
                h = {"Content-Type": "application/json"}
                if sid:
                    h["Mcp-Session-Id"] = sid
                conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=h)
                r = conn.getresponse()
                raw = r.read()
                return r.status, {k.lower(): v for k, v in r.getheaders()}, (json.loads(raw) if raw else None), raw

            # Initialize 2025-06-18
            st, hdrs, data, _ = _rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
            self.assertEqual(st, 200)
            self.assertEqual(data["result"]["protocolVersion"], "2025-06-18")
            sid = hdrs["mcp-session-id"]

            # Notification -> 202 with NO Content-Type: application/json
            st, hdrs, _, raw = _rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}, sid=sid)
            self.assertEqual(st, 202)
            self.assertEqual(raw, b"")
            self.assertNotIn("application/json", hdrs.get("content-type", ""))

            # JSON-RPC response object -> 202
            st, _, _, raw = _rpc({"jsonrpc": "2.0", "id": 55, "result": {}}, sid=sid)
            self.assertEqual(st, 202)
            self.assertEqual(raw, b"")

            # Trailing slash `/mcp/` -> 32 tools
            st, _, data, _ = _rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, sid=sid, path="/mcp/")
            self.assertEqual(st, 200)
            names = [t["name"] for t in data["result"]["tools"]]
            self.assertEqual(len(names), 32)
            self.assertIn("slurm_container_images", names)
            self.assertIn("slurm_import_container_image", names)
            self.assertIn("slurm_stage_files", names)
            self.assertIn("slurm_job_logs", names)
            self.assertIn("slurm_wait_jobs", names)
            self.assertIn("slurm_update_job", names)
            self.assertIn("slurm_reserve_node", names)
            self.assertIn("preemption_status", names)
            self.assertIn("preemption_submit_borrow", names)
            self.assertIn("preemption_cancel_borrow", names)
            self.assertIn("zone_storage_info", names)
            self.assertIn("cloud_slurm_attach", names)
            self.assertIn("cloud_slurm_detach", names)
            self.assertIn("zone_storage_update", names)
            self.assertIn("zone_storage_reset", names)
            self.assertIn("scnet_hpc_queues", names)
            self.assertIn("scnet_hpc_jobs", names)
            self.assertIn("scnet_hpc_submit", names)
            self.assertIn("scnet_hpc_cancel", names)
            self.assertIn("scnet_efile_ls", names)

            # slurm_history with {"limit": null}
            st, _, data, _ = _rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "slurm_history", "arguments": {"limit": None}}}, sid=sid)
            self.assertEqual(st, 200)
            self.assertFalse(data["result"]["isError"])

            # Submit job via MCP & read its real stdout log via slurm_job_logs
            st, _, data, _ = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "slurm_submit_job", "arguments": {"name": "bb-job", "command": "echo hello_bb"}},
                },
                sid=sid,
            )
            self.assertEqual(st, 200)
            sub_res = json.loads(data["result"]["content"][0]["text"])
            jid = sub_res["jobId"]

            st, _, data, _ = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "slurm_job_logs", "arguments": {"job_id": jid, "lines": 50}},
                },
                sid=sid,
            )
            self.assertEqual(st, 200)
            log_res = json.loads(data["result"]["content"][0]["text"])
            self.assertIn(f"BLACKBOX_LOG_OK job={jid}", log_res["content"])

            # DELETE /mcp -> 204
            conn.request("DELETE", "/mcp", headers={"Mcp-Session-Id": sid})
            rd = conn.getresponse()
            rd.read()
            self.assertEqual(rd.status, 204)

            # Capabilities filters v100_faulty and provides gpuTypeFeatures
            conn.request("GET", "/api/plugins/jobs/capabilities")
            rc = conn.getresponse()
            caps = json.loads(rc.read())
            self.assertEqual(rc.status, 200)
            self.assertNotIn("v100_faulty", [g["name"] for g in caps["gpuTypes"]])
            self.assertIn("rtx4080s", [g["name"] for g in caps["gpuTypes"]])
            self.assertIn("rtx5090", caps["gpuTypeFeatures"])

            # Interactive session: real OS user (never local-admin), --overlap, allocated node
            conn.request("POST", "/api/plugins/jobs/interactive", body=json.dumps({"name": "bb-dev", "cpus": 2}).encode(), headers={"Content-Type": "application/json"})
            ri = conn.getresponse()
            inter = json.loads(ri.read())
            self.assertEqual(ri.status, 200)
            self.assertNotEqual(inter.get("user"), "local-admin")
            self.assertEqual(inter.get("status"), "ready")
            self.assertEqual(inter.get("node"), "node-mixed-a")
            self.assertIn("--overlap", inter.get("srunAttachCommand", ""))

            # Regression: Drain on unregistered UNKNOWN+NOT_RESPONDING node `node-offline-a` -> 409 SLURM_NODE_UNAVAILABLE!
            conn.request(
                "POST",
                "/api/plugins/jobs/nodes/node-offline-a/gpus/0/drain",
                body=json.dumps({"reason": "manual_test"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            ru = conn.getresponse()
            unreg = json.loads(ru.read())
            self.assertEqual(ru.status, 409, unreg)
            self.assertEqual(unreg["errorDetail"]["code"], "SLURM_NODE_UNAVAILABLE")
            self.assertIn("slurmd", unreg["error"].lower())
        finally:
            conn.close()

        # Real HubClient black-box checks (including slurm_job_logs & 204 empty body handling)
        client = HubClient(base_url=self.base_url, token="")
        self.assertTrue(client.slurm_job_logs(jid)["ok"])
        self.assertIn("gpuTypeFeatures", client.slurm_capabilities())
        self.assertTrue(client.request("DELETE", "/mcp", auth=False)["ok"])
        with self.assertRaises(HubClientError):
            client.request("GET", "/api/plugins/monitor/nodes/node-mixed-a/history", query={"range": "invalid"})

    def test_sse_ping_and_forward_auth_peer_and_service_path_traversal(self) -> None:
        # 1) SSE Connection: close + named event: ping
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        r = None
        try:
            c.request("GET", "/api/stream")
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual((r.getheader("Connection") or "").lower(), "close")
            seen_events: list[str] = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and "ping" not in seen_events:
                ln = r.fp.readline().decode("utf-8", errors="replace").strip()
                if ln.startswith("event:"):
                    seen_events.append(ln[6:].strip())
            self.assertEqual(seen_events[:2], ["snapshot", "plugins"])
            self.assertIn("ping", seen_events)
        finally:
            if r is not None:
                r.close()
            c.close()

        # 2) ForwardAuth untrusted peer vs trusted loopback
        fa_yaml = self.root / "fa.yaml"
        fa_yaml.write_text(
            yaml.safe_dump({
                "schemaVersion": 1,
                "auth": {"strategy": "forward-auth"},
                "plugins": {
                    "auth": {
                        "forward-auth": {
                            "enabled": True,
                            "trustProxyHeaders": True,
                            "trustedProxies": ["198.51.100.0/24"],
                        }
                    }
                },
            }),
            encoding="utf-8",
        )
        fa_srv = make_hub_server(str(self.root / "hub-fa"), "127.0.0.1", 0, plugins_config_path=fa_yaml)
        t_fa = threading.Thread(target=fa_srv.serve_forever, daemon=True)
        t_fa.start()
        try:
            cf = http.client.HTTPConnection("127.0.0.1", fa_srv.server_port, timeout=5.0)
            cf.request("GET", "/api/me", headers={"X-Auth-Request-User": "spoof", "X-Auth-Request-Groups": "admin"})
            rf = cf.getresponse()
            rf.read()
            self.assertEqual(rf.status, 401)
            cf.close()
        finally:
            fa_srv.shutdown()
            fa_srv.server_close()
            t_fa.join(timeout=2.0)

        # 3) HubService.proxy_node_request path traversal blocked BEFORE RBAC
        hstore = HubStore(str(self.root / "hub-svc"))
        try:
            hstore.upsert_node(
                node_id="n1",
                api_url="http://127.0.0.1:9",
                node_instance_id="inst-1",
                token="tok",
                description="",
                info={"node_instance_id": "inst-1"},
            )
            svc = HubService(hstore)
            session = {"username": "alice", "server_username": "alice", "server_uid": 1001, "role": "member"}
            for bad in ("/runs/../accounts/resolve", "/runs/%2e%2e/scheduler", "/unknown/path"):
                with self.assertRaises(HubError) as cm:
                    svc.proxy_node_request(session, "n1", "GET", bad, {}, {})
                self.assertIn(cm.exception.status, (400, 404))
        finally:
            hstore.close()

    def test_drain_guard_post_release_debounce_and_standby_probe_over_real_slurm_cli(self) -> None:
        sched = SlurmSchedulerPlugin(log_dir=self.log_dir.as_posix())
        guard = SingleGpuDrainGuard(sched, post_slurm_debounce_ticks=2)
        snodes = sched.list_nodes()
        # Tick 1: GPU 1 allocated by Slurm job 901
        r1 = guard.reconcile_node(
            "node-mixed-a",
            gpus=[
                {"index": 0, "uuid": "GPU-FAULT-0", "excluded": True, "util": 0, "memUsedMiB": 0, "processes": []},
                {"index": 1, "uuid": "GPU-4080S", "excluded": False, "util": 80, "memUsedMiB": 12000, "processes": [{"pid": 10, "user": "alice", "name": "python"}]},
            ],
            slurm_nodes=snodes,
            slurm_jobs=[{"jobId": "901", "name": "j", "user": "alice", "state": "running", "nodes": "node-mixed-a", "nodeList": ["node-mixed-a"], "allocatedGpuIndices": [1]}],
        )
        self.assertEqual(r1["actions"], [])

        # Tick 2: Slurm job just exited, stale process still visible -> 2-tick debounce MUST skip draining!
        r2 = guard.reconcile_node(
            "node-mixed-a",
            gpus=[
                {"index": 0, "uuid": "GPU-FAULT-0", "excluded": True, "util": 0, "memUsedMiB": 0, "processes": []},
                {"index": 1, "uuid": "GPU-4080S", "excluded": False, "util": 0, "memUsedMiB": 2000, "processes": [{"pid": 10, "user": "alice", "name": "python"}]},
            ],
            slurm_nodes=snodes,
            slurm_jobs=[],
        )
        self.assertEqual(r2["actions"], [])
        self.assertTrue(any(s.get("reason") == "post_slurm_release_debounce" for s in r2["skipped"]))

        # Tick 3: Still occupied on 2nd tick -> now drains Slurm index 1 via real scontrol shim!
        r3 = guard.reconcile_node(
            "node-mixed-a",
            gpus=[
                {"index": 0, "uuid": "GPU-FAULT-0", "excluded": True, "util": 0, "memUsedMiB": 0, "processes": []},
                {"index": 1, "uuid": "GPU-4080S", "excluded": False, "util": 0, "memUsedMiB": 2000, "processes": [{"pid": 10, "user": "alice", "name": "python"}]},
            ],
            slurm_nodes=snodes,
            slurm_jobs=[],
        )
        self.assertEqual(len(r3["actions"]), 1)
        self.assertEqual(r3["actions"][0]["action"], "drain")
        self.assertEqual(r3["actions"][0]["slurmIndex"], 1)

    def test_log_path_security_symlinks_bounded_seek_and_completed_remote_sacct(self) -> None:
        repo_pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        kernel = self.server._hub_kernel
        store = kernel.store
        sched = kernel.plugin_host.get_active_scheduler()
        self.assertIsNotNone(sched)

        def _try_symlink(src: Path, dst: Path, *, target_is_directory: bool = False) -> bool:
            try:
                os.symlink(src, dst, target_is_directory=target_is_directory)
                return True
            except OSError as exc:
                if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                    return False
                raise

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            # 1. Submitting outputPath outside allowed roots (e.g. plugins.yaml) MUST be rejected!
            for bad_out in ("/srv/rexp/hub/plugins.yaml", "/etc/passwd", "/home/rexp/.ssh/id_rsa"):
                conn.request(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body=json.dumps({"name": "bad-out", "command": "echo x", "outputPath": bad_out}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                body = json.loads(r.read())
                self.assertIn(r.status, (400, 403), f"Expected 400/403 for outputPath={bad_out!r}, got {r.status} {body}")

            # 2. Even if job_meta records a path outside allowed roots, `/logs` MUST reject (403) — no recorded_exact_paths bypass!
            store.save_job_meta("998", stdout=str(repo_pyproject), job_kind="command")
            conn.request("GET", "/api/plugins/jobs/998/logs")
            r_bypass = conn.getresponse()
            bypass_body = json.loads(r_bypass.read())
            self.assertEqual(r_bypass.status, 403, bypass_body)
            self.assertEqual(bypass_body["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")

            # 3. Symlink leaf file inside log_dir -> secret file MUST be rejected (403) via HTTP AND SlurmSchedulerPlugin.read_job_logs!
            secret_file = self.root / "top_secret_plugins.yaml"
            secret_file.write_text("TOP_SECRET_CREDENTIAL=1\n", encoding="utf-8")
            sym_log = self.log_dir / "rexp-slurm-999.out"
            if _try_symlink(secret_file, sym_log):
                store.save_job_meta("999", stdout=str(sym_log), job_kind="command")
                conn.request("GET", "/api/plugins/jobs/999/logs")
                r_sym = conn.getresponse()
                sym_body = json.loads(r_sym.read())
                self.assertEqual(r_sym.status, 403, sym_body)
                self.assertNotIn("TOP_SECRET_CREDENTIAL", json.dumps(sym_body))
                with self.assertRaises(PermissionError):
                    sched.read_job_logs("999")

            # 4. Symlinked subdirectory escaping allowed roots (log_dir/escape -> REPO_ROOT) MUST be rejected (403)!
            escape_dir = self.log_dir / "escape_dir"
            if _try_symlink(repo_pyproject.parent, escape_dir, target_is_directory=True):
                store.save_job_meta("997", stdout=str(escape_dir / "pyproject.toml"), job_kind="command")
                conn.request("GET", "/api/plugins/jobs/997/logs")
                r_esc = conn.getresponse()
                esc_body = json.loads(r_esc.read())
                self.assertEqual(r_esc.status, 403, esc_body)

            # 5. Legitimate regular log inside a symlinked allowed root dir (scratch_link -> real_scratch_dir) MUST read cleanly!
            real_scratch = self.root / "real_scratch_dir"
            real_scratch.mkdir(parents=True, exist_ok=True)
            (real_scratch / "rexp-slurm-501.out").write_text("line1\nSYMLINK_DIR_LOG_OK\n", encoding="utf-8")
            scratch_link = self.root / "tmp_scratch_link"
            if _try_symlink(real_scratch, scratch_link, target_is_directory=True):
                sched.extra_log_roots = [str(scratch_link)]
                store.save_job_meta("501", stdout=str(scratch_link / "rexp-slurm-501.out"), job_kind="command")
                conn.request("GET", "/api/plugins/jobs/501/logs?lines=10")
                r_ok = conn.getresponse()
                ok_body = json.loads(r_ok.read())
                self.assertEqual(r_ok.status, 200, ok_body)
                self.assertIn("SYMLINK_DIR_LOG_OK", ok_body["content"])

            # 6. Bounded seek reader on >600KB file drops truncated first line and returns exact last lines
            big_log = self.log_dir / "rexp-slurm-502.out"
            big_log.write_text("".join(f"row-{i:06d}-{'x' * 80}\n" for i in range(8000)), encoding="utf-8")
            store.save_job_meta("502", stdout=str(big_log), job_kind="command")
            conn.request("GET", "/api/plugins/jobs/502/logs?lines=5")
            r_big = conn.getresponse()
            big_body = json.loads(r_big.read())
            self.assertEqual(r_big.status, 200, big_body)
            self.assertTrue(big_body["truncated"])
            self.assertEqual(big_body["lines"], 5)
            self.assertIn("row-007999-", big_body["content"])

            # 7. P0-4: Completed remote job (`stored_meta.node = None`, `squeue` empty, `sacct` returns remote node + stdout)
            #    MUST query sacct, backfill job_meta.node, and attempt remote SSH tail FIRST (with symlink/readlink guard)!
            if not self.state_file.is_file():
                conn.request(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body=json.dumps({"name": "seed-state", "command": "echo seed"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                r_seed = conn.getresponse()
                r_seed.read()
                self.assertEqual(r_seed.status, 200)
            st_data = json.loads(self.state_file.read_text(encoding="utf-8"))
            st_data["history"].append({
                "job_id": 950,
                "name": "remote-done",
                "user": "tester",
                "partition": "zone-a",
                "state": {"current": ["COMPLETED"], "reason": "None"},
                "nodes": "remote-gpu-a",
                "required": {"CPUs": 2},
                "time": {"submission": int(time.time()) - 10, "start": int(time.time()) - 9, "end": int(time.time()) - 1, "elapsed": 8},
                "tres": {"allocated": [], "requested": []},
                "stdout": "/scratch/rexp-slurm-950.out",
                "comment": {"job": "rexp:command"},
                "exit_code": {"return_code": {"set": True, "number": 0}},
            })
            st_data["history"].append({
                "job_id": 951,
                "name": "remote-no-ssh",
                "user": "tester",
                "partition": "zone-a",
                "state": {"current": ["COMPLETED"], "reason": "None"},
                "nodes": "remote-no-ssh",
                "required": {"CPUs": 1},
                "time": {"submission": int(time.time()) - 10, "start": int(time.time()) - 9, "end": int(time.time()) - 1, "elapsed": 8},
                "tres": {"allocated": [], "requested": []},
                "stdout": "/scratch/rexp-slurm-951.out",
                "comment": {"job": "rexp:command"},
                "exit_code": {"return_code": {"set": True, "number": 0}},
            })
            self.state_file.write_text(json.dumps(st_data), encoding="utf-8")
            # Seed job_meta with stdout set and node=None (the exact bug scenario!)
            store.save_job_meta("950", stdout="/scratch/rexp-slurm-950.out", node=None, job_kind="command")
            store.upsert_node({
                "id": "remote-gpu-a",
                "provider": "static-ssh",
                "name": "remote-gpu-a",
                "slurmNode": "remote-gpu-a",
                "ssh": {"host": "198.51.100.20", "user": "tester", "port": 22},
            })

            # Real executable ssh shim process (ZERO monkeypatching of kernel.ssh_runner.exec!)
            ssh_log_file = self.root / "ssh_cmds.log"
            ssh_script = self.bin_dir / "ssh_shim.py"
            ssh_script.write_text(
                "import pathlib, sys\n"
                f"logf = pathlib.Path({str(ssh_log_file)!r})\n"
                "cmd = sys.argv[-1] if len(sys.argv) > 1 else ''\n"
                "full = ' '.join(sys.argv[1:])\n"
                "with logf.open('a', encoding='utf-8') as f: f.write(full + '\\n')\n"
                "if 'rexp-slurm-950.out' in full:\n"
                "    sys.stdout.write('REMOTE_SACCT_LOG_OK\\n')\n"
                "    sys.exit(0)\n"
                "if 'rexp-slurm-953-decoy-' in full:\n"
                "    sys.stderr.write('REXP_LOG_NOT_FOUND\\n')\n"
                "    sys.exit(42)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                ssh_bin_path = self.bin_dir / "bb_ssh.cmd"
                ssh_bin_path.write_text(f'@echo off\r\n"{sys.executable}" "{ssh_script}" %*\r\n', encoding="utf-8")
            else:
                ssh_bin_path = self.bin_dir / "bb_ssh"
                ssh_bin_path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{ssh_script}" "$@"\n', encoding="utf-8")
                ssh_bin_path.chmod(0o755)
            orig_ssh_binary = kernel.ssh_runner.binary
            kernel.ssh_runner.binary = str(ssh_bin_path)
            try:
                conn.request("GET", "/api/plugins/jobs/950/logs?lines=20")
                r_rem = conn.getresponse()
                rem_body = json.loads(r_rem.read())
                self.assertEqual(r_rem.status, 200, rem_body)
                self.assertEqual(rem_body["node"], "remote-gpu-a")
                self.assertEqual(rem_body["content"], "REMOTE_SACCT_LOG_OK")
                captured_cmds = ssh_log_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(captured_cmds), 1)
                self.assertIn("zlib.decompress", captured_cmds[0])
                self.assertNotIn('tail -- "$rp"', captured_cmds[0])
                # Verify job_meta.node was backfilled in SQLite!
                self.assertEqual((store.get_job_meta("950") or {}).get("node"), "remote-gpu-a")
            finally:
                kernel.ssh_runner.binary = orig_ssh_binary

            # Remote node without SSH config returns clear warning
            conn.request("GET", "/api/plugins/jobs/951/logs?lines=20")
            r_nossh = conn.getresponse()
            nossh_body = json.loads(r_nossh.read())
            self.assertEqual(r_nossh.status, 200, nossh_body)
            self.assertIn("no SSH access configured", nossh_body.get("warning") or "")

            # P1-3: squeue --json returning unexpanded standard_output with %j (no stdout_expanded) resolves & reads file!
            (self.log_dir / "rexp-slurm-952.out").write_text("lineA\nEXPANDED_PERCENT_J_OK\n", encoding="utf-8")
            st_data2 = json.loads(self.state_file.read_text(encoding="utf-8"))
            st_data2["jobs"].append({
                "job_id": 952,
                "name": "pct-j-job",
                "user_name": "tester",
                "partition": "zone-a",
                "job_state": ["RUNNING"],
                "state_reason": "None",
                "nodes": socket.gethostname(),
                "batch_host": socket.gethostname(),
                "cpus": {"set": True, "number": 1},
                "memory_per_node": {"set": True, "number": 256},
                "submit_time": {"set": True, "number": int(time.time())},
                "start_time": {"set": True, "number": int(time.time())},
                "standard_output": str(self.log_dir / "rexp-slurm-%j.out"),
                "comment": "rexp:command",
            })
            # P2-5: Remote /tmp failure MUST NOT fall back to local /tmp file!
            decoy_tmp_path = f"/tmp/rexp-slurm-953-decoy-{os.getpid()}.out"
            st_data2["history"].append({
                "job_id": 953,
                "name": "remote-tmp-no-fallback",
                "user": "tester",
                "partition": "zone-a",
                "state": {"current": ["COMPLETED"], "reason": "None"},
                "nodes": "remote-gpu-a",
                "required": {"CPUs": 1},
                "time": {"submission": int(time.time()) - 10, "start": int(time.time()) - 9, "end": int(time.time()) - 1, "elapsed": 8},
                "tres": {"allocated": [], "requested": []},
                "stdout": decoy_tmp_path,
                "comment": {"job": "rexp:command"},
                "exit_code": {"return_code": {"set": True, "number": 0}},
            })
            self.state_file.write_text(json.dumps(st_data2), encoding="utf-8")

            conn.request("GET", "/api/plugins/jobs/952/logs?lines=20")
            r_pctj = conn.getresponse()
            pctj_body = json.loads(r_pctj.read())
            self.assertEqual(r_pctj.status, 200, pctj_body)
            self.assertIn("EXPANDED_PERCENT_J_OK", pctj_body["content"])
            self.assertNotIn("%j", pctj_body["path"])

            created_decoy = False
            if os.name == "posix" and Path("/tmp").is_dir():
                Path(decoy_tmp_path).write_text("LOCAL_TMP_DECOY_MUST_NOT_LEAK\n", encoding="utf-8")
                created_decoy = True
            kernel.ssh_runner.binary = str(ssh_bin_path)
            try:
                conn.request("GET", "/api/plugins/jobs/953/logs?lines=20")
                r_tmpfb = conn.getresponse()
                tmpfb_body = json.loads(r_tmpfb.read())
                self.assertEqual(r_tmpfb.status, 200, tmpfb_body)
                self.assertNotIn("LOCAL_TMP_DECOY_MUST_NOT_LEAK", tmpfb_body.get("content") or "")
                self.assertIn("Remote log unavailable", tmpfb_body.get("warning") or "")
            finally:
                kernel.ssh_runner.binary = orig_ssh_binary
                if created_decoy:
                    try:
                        Path(decoy_tmp_path).unlink()
                    except OSError:
                        pass

            # 8. reconcile_drain_guard returns 503 when scancel binary is absent on PATH (ZERO monkeypatch!)
            scancel_file = self.bin_dir / ("scancel.cmd" if os.name == "nt" else "scancel")
            scancel_bak = self.bin_dir / ("scancel.disabled" if os.name == "nt" else "scancel.disabled")
            orig_path_env = os.environ.get("PATH", "")
            scancel_file.rename(scancel_bak)
            os.environ["PATH"] = str(self.bin_dir)
            try:
                conn.request("POST", "/api/plugins/jobs/drain-guard/reconcile", body=b"{}", headers={"Content-Type": "application/json"})
                r_503 = conn.getresponse()
                body_503 = json.loads(r_503.read())
                self.assertEqual(r_503.status, 503, body_503)
            finally:
                os.environ["PATH"] = orig_path_env
                scancel_bak.rename(scancel_file)
        finally:
            sched.extra_log_roots = []
            conn.close()

    def test_remote_log_tail_cmd_real_posix_sh_enforcement(self) -> None:
        """P0-1: Execute build_safe_remote_log_tail_cmd in a REAL POSIX sh process."""
        from rexp.hub.kernel.contracts import _SAFE_REMOTE_LOG_TAIL_PY

        # Structural security invariants checked unconditionally on every OS:
        # zero path-reopen TOCTOU (`tail -- "$rp"`), fd-based dir_fd + O_NOFOLLOW + fstat + st_uid + setpriv/-I -S.
        sample_cmd = build_safe_remote_log_tail_cmd("/tmp/rexp-slurm-1.out", 10, allowed_roots=["/tmp"], owner_uid=2100, require_owner_drop=True)
        self.assertNotIn("\n", sample_cmd)
        self.assertNotIn("tail -c", sample_cmd)
        self.assertIn("-I -S", sample_cmd)
        self.assertIn("/usr/bin/setpriv", sample_cmd)
        self.assertIn("O_NOFOLLOW", _SAFE_REMOTE_LOG_TAIL_PY)
        self.assertIn("dir_fd=", _SAFE_REMOTE_LOG_TAIL_PY)
        self.assertIn("os.fstat(", _SAFE_REMOTE_LOG_TAIL_PY)
        self.assertIn("int(st.st_uid) != int(expected_uid)", _SAFE_REMOTE_LOG_TAIL_PY)
        self.assertIn("setgroups", _SAFE_REMOTE_LOG_TAIL_PY)
        self.assertIn("setuid", _SAFE_REMOTE_LOG_TAIL_PY)

        sh_bin = shutil.which("sh")
        if not sh_bin:
            if os.name != "nt":
                self.fail("POSIX sh is required on non-Windows hosts")
            self.skipTest("POSIX sh unavailable on this Windows host")

        probe = subprocess.run(
            [
                sh_bin,
                "-c",
                'python3 -I -c "import os, sys; sys.exit(0 if hasattr(os, \'O_NOFOLLOW\') and os.open in getattr(os, \'supports_dir_fd\', set()) else 1)"',
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode != 0:
            if os.name != "nt":
                self.fail("POSIX python3 with O_NOFOLLOW + dir_fd is required on non-Windows hosts")
            self.skipTest("POSIX python3 with O_NOFOLLOW + dir_fd unavailable in Windows sh")

        def _to_posix(p: Path) -> str:
            if os.name != "nt":
                return str(p)
            r_cyg = subprocess.run([sh_bin, "-c", f'cygpath -u "$1"', "--", str(p)], capture_output=True, text=True, timeout=10)
            if r_cyg.returncode == 0 and r_cyg.stdout.strip().startswith("/"):
                return r_cyg.stdout.strip()
            s = p.as_posix()
            if len(s) >= 3 and s[1] == ":":
                return f"/{s[0].lower()}{s[2:]}"
            return s

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            victim_dir = base / "victim_home"
            victim_dir.mkdir(parents=True, exist_ok=True)
            (victim_dir / "secret.txt").write_text("TOP_SECRET_VICTIM_DATA\n", encoding="utf-8")

            fake_tmp = base / "fake_tmp"
            fake_tmp.mkdir(parents=True, exist_ok=True)
            dir_link = fake_tmp / "dir_link"

            real_scratch = base / "real_scratch"
            real_scratch.mkdir(parents=True, exist_ok=True)
            (real_scratch / "rexp-slurm-1.out").write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
            (real_scratch / "rexp-slurm-big.out").write_text("".join(f"row-{i:04d}-{'a' * 40}\n" for i in range(200)), encoding="utf-8")
            scratch_link = base / "scratch_link"
            leaf_link = real_scratch / "rexp-slurm-leaf.out"

            try:
                os.symlink(victim_dir, dir_link, target_is_directory=True)
                os.symlink(real_scratch, scratch_link, target_is_directory=True)
                os.symlink(real_scratch / "rexp-slurm-1.out", leaf_link)
            except OSError as exc:
                if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Unprivileged Windows host cannot create symlinks (WinError 1314)")
                raise

            tmp_posix = _to_posix(fake_tmp)
            scratch_link_posix = _to_posix(scratch_link)
            roots = [tmp_posix, scratch_link_posix]

            # (a) Directory symlink /fake_tmp/dir_link/secret.txt escaping allowed_roots MUST exit 44!
            cmd_escape = build_safe_remote_log_tail_cmd(f"{tmp_posix}/dir_link/secret.txt", 20, allowed_roots=roots)
            res_escape = subprocess.run([sh_bin, "-c", cmd_escape], capture_output=True, text=True, timeout=15)
            self.assertEqual(res_escape.returncode, 44, f"Expected exit 44 for dir_link escape, got {res_escape.returncode}: {res_escape.stderr}")
            self.assertIn("REXP_LOG_OUTSIDE_ROOTS", res_escape.stderr)
            self.assertNotIn("TOP_SECRET_VICTIM_DATA", res_escape.stdout)

            # (b) File inside symlinked allowed root /scratch_link/rexp-slurm-1.out MUST exit 0 and return exact tail!
            cmd_ok = build_safe_remote_log_tail_cmd(f"{scratch_link_posix}/rexp-slurm-1.out", 2, allowed_roots=roots)
            res_ok = subprocess.run([sh_bin, "-c", cmd_ok], capture_output=True, text=True, timeout=15)
            self.assertEqual(res_ok.returncode, 0, f"Expected exit 0 for symlinked allowed root, got {res_ok.returncode}: {res_ok.stderr}")
            self.assertEqual(res_ok.stdout.strip().splitlines(), ["line3", "line4"])

            # (c) Symlink leaf file inside allowed root MUST exit 44!
            cmd_leaf = build_safe_remote_log_tail_cmd(f"{scratch_link_posix}/rexp-slurm-leaf.out", 5, allowed_roots=roots)
            res_leaf = subprocess.run([sh_bin, "-c", cmd_leaf], capture_output=True, text=True, timeout=15)
            self.assertEqual(res_leaf.returncode, 44, res_leaf.stderr)
            self.assertIn("REXP_LOG_FORBIDDEN_SYMLINK", res_leaf.stderr)

            # (d) Missing file inside allowed root MUST exit 42!
            cmd_missing = build_safe_remote_log_tail_cmd(f"{scratch_link_posix}/rexp-slurm-missing.out", 5, allowed_roots=roots)
            res_missing = subprocess.run([sh_bin, "-c", cmd_missing], capture_output=True, text=True, timeout=15)
            self.assertEqual(res_missing.returncode, 42, res_missing.stderr)

            # (e) Byte-bounded tail respects max_bytes
            cmd_big = build_safe_remote_log_tail_cmd(f"{scratch_link_posix}/rexp-slurm-big.out", 500, allowed_roots=roots, max_bytes=128)
            res_big = subprocess.run([sh_bin, "-c", cmd_big], capture_output=True, text=True, timeout=15)
            self.assertEqual(res_big.returncode, 0, res_big.stderr)
            self.assertLessEqual(len(res_big.stdout.encode("utf-8")), 128)
            self.assertIn("row-0199-", res_big.stdout)

            # (f) Non-regular FIFO file inside allowed root MUST exit 44 without blocking/hanging!
            if hasattr(os, "mkfifo"):
                fifo_path = real_scratch / "rexp-slurm-fifo.out"
                os.mkfifo(fifo_path)
                cmd_fifo = build_safe_remote_log_tail_cmd(f"{scratch_link_posix}/rexp-slurm-fifo.out", 5, allowed_roots=roots)
                res_fifo = subprocess.run([sh_bin, "-c", cmd_fifo], capture_output=True, text=True, timeout=10)
                self.assertEqual(res_fifo.returncode, 44, res_fifo.stderr)
                self.assertIn("REXP_LOG_FORBIDDEN_TARGET", res_fifo.stderr)

            # (g) P1 non-root SSH fd st_uid check: mismatched owner_uid MUST exit 44 REXP_LOG_FORBIDDEN_OWNER!
            if hasattr(os, "geteuid"):
                my_uid = os.geteuid()
                other_uid = max(1000, my_uid + 9999)
                cmd_wrong_uid = build_safe_remote_log_tail_cmd(
                    f"{scratch_link_posix}/rexp-slurm-1.out",
                    5,
                    allowed_roots=roots,
                    owner_uid=other_uid,
                )
                res_wrong_uid = subprocess.run([sh_bin, "-c", cmd_wrong_uid], capture_output=True, text=True, timeout=10)
                self.assertEqual(res_wrong_uid.returncode, 44, res_wrong_uid.stderr)
                self.assertIn("REXP_LOG_FORBIDDEN_OWNER", res_wrong_uid.stderr)
                if my_uid >= 1000:
                    cmd_right_uid = build_safe_remote_log_tail_cmd(
                        f"{scratch_link_posix}/rexp-slurm-1.out",
                        2,
                        allowed_roots=roots,
                        owner_uid=my_uid,
                    )
                    res_right_uid = subprocess.run([sh_bin, "-c", cmd_right_uid], capture_output=True, text=True, timeout=10)
                    self.assertEqual(res_right_uid.returncode, 0, res_right_uid.stderr)
                    self.assertEqual(res_right_uid.stdout.strip().splitlines(), ["line3", "line4"])

    def test_ipv6_loopback_and_tls_when_available(self) -> None:
        # Test IPv6 [::1] binding if host supports IPv6 loopback
        try:
            s_test = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            s_test.bind(("::1", 0))
            s_test.close()
            has_ipv6 = True
        except OSError:
            has_ipv6 = False

        if has_ipv6:
            srv6 = make_hub_server(str(self.root / "hub-v6"), "::1", 0, plugins_config_path=self.plugins_yaml)
            t6 = threading.Thread(target=srv6.serve_forever, daemon=True)
            t6.start()
            try:
                c6 = http.client.HTTPConnection("::1", srv6.server_port, timeout=5.0)
                c6.request("GET", "/api/healthz")
                r6 = c6.getresponse()
                self.assertEqual(r6.status, 200)
                self.assertTrue(json.loads(r6.read())["ok"])
                c6.close()
            finally:
                srv6.shutdown()
                srv6.server_close()
                t6.join(timeout=2.0)

        # Test real TLS when `openssl` binary is available on host
        openssl = shutil.which("openssl")
        if openssl:
            cert_p = self.root / "cert.pem"
            key_p = self.root / "key.pem"
            proc = subprocess.run(
                [
                    openssl, "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-days", "1", "-nodes",
                    "-keyout", str(key_p), "-out", str(cert_p),
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1,DNS:localhost",
                ],
                capture_output=True, text=True, timeout=15, shell=False,
            )
            if proc.returncode == 0:
                tls_srv = make_hub_server(str(self.root / "hub-tls"), "127.0.0.1", 0, plugins_config_path=self.plugins_yaml)
                ctx_srv = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx_srv.load_cert_chain(str(cert_p), str(key_p))
                tls_srv.socket = ctx_srv.wrap_socket(tls_srv.socket, server_side=True, do_handshake_on_connect=False)
                t_tls = threading.Thread(target=tls_srv.serve_forever, daemon=True)
                t_tls.start()
                try:
                    ctx_cli = ssl.create_default_context(cafile=str(cert_p))
                    ct = http.client.HTTPSConnection("127.0.0.1", tls_srv.server_port, context=ctx_cli, timeout=5.0)
                    for _ in range(3):
                        ct.request("GET", "/api/healthz")
                        rt = ct.getresponse()
                        self.assertEqual(rt.status, 200)
                        self.assertTrue(json.loads(rt.read())["ok"])
                    ct.close()
                finally:
                    tls_srv.shutdown()
                    tls_srv.server_close()
                    t_tls.join(timeout=2.0)

    def test_http_job_staging_json_binary_head_download_submit_and_mcp(self) -> None:
        """Real end-to-end HTTP + MCP Slurm job staging: JSON & binary upload, HEAD, HMAC download, submit pin & token redaction."""
        import hashlib
        from rexp.hub.job_staging import build_deterministic_tar_gz
        from rexp.hub.plugins.modules.jobs import get_stage_store

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            # 1. JSON upload via POST /api/plugins/jobs/stage
            stage_payload = {
                "label": "bb-json-stage",
                "files": [
                    {"path": "train.py", "content": "print('HELLO_STAGED_HTTP')\n", "mode": "0755"},
                    {"path": "cfg/run.json", "content": '{"lr": 1e-4}\n'},
                ],
            }
            conn.request(
                "POST",
                "/api/plugins/jobs/stage",
                body=json.dumps(stage_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            r_st = conn.getresponse()
            st_doc = json.loads(r_st.read())
            self.assertEqual(r_st.status, 200, st_doc)
            self.assertTrue(st_doc["ok"])
            stage_id = st_doc["stageId"]
            self.assertEqual(len(stage_id), 64)
            self.assertEqual(st_doc["fileCount"], 2)

            # 2. Binary streaming upload via POST /api/plugins/jobs/stage (application/gzip)
            tgz_bytes, _ = build_deterministic_tar_gz(
                [{"path": "eval.py", "content": "print('BIN_STAGE_OK')\n"}]
            )
            bin_sha = hashlib.sha256(tgz_bytes).hexdigest()
            conn.request(
                "POST",
                "/api/plugins/jobs/stage",
                body=tgz_bytes,
                headers={
                    "Content-Type": "application/gzip",
                    "X-REXP-Stage-Label": "bb-bin-stage",
                    "X-REXP-Stage-Sha256": bin_sha,
                },
            )
            r_bin = conn.getresponse()
            bin_doc = json.loads(r_bin.read())
            self.assertEqual(r_bin.status, 200, bin_doc)
            self.assertEqual(bin_doc["stageId"], bin_sha)
            self.assertEqual(bin_doc["label"], "bb-bin-stage")

            # 3. HEAD /api/plugins/jobs/stages/:stageId -> 200 with X-REXP-Stage-Sha256; nonexistent -> 404
            conn.request("HEAD", f"/api/plugins/jobs/stages/{bin_sha}")
            r_hd = conn.getresponse()
            self.assertEqual(r_hd.read(), b"")
            self.assertEqual(r_hd.status, 200)
            self.assertEqual(r_hd.getheader("X-REXP-Stage-Sha256"), bin_sha)

            conn.request("HEAD", f"/api/plugins/jobs/stages/{'0' * 64}")
            r_hd_nf = conn.getresponse()
            r_hd_nf.read()
            self.assertEqual(r_hd_nf.status, 404)

            # 4. GET /api/plugins/jobs/stages/:stageId/download with scoped HMAC Bearer token (and tampered -> 401!)
            stage_store = get_stage_store(self.server._hub_kernel)
            valid_tok = stage_store.issue_download_token(bin_sha, ttl_s=3600)
            conn.request(
                "GET",
                f"/api/plugins/jobs/stages/{bin_sha}/download",
                headers={"Authorization": f"Bearer {valid_tok}"},
            )
            r_dl = conn.getresponse()
            dl_bytes = r_dl.read()
            self.assertEqual(r_dl.status, 200)
            self.assertEqual(r_dl.getheader("X-REXP-Stage-Sha256"), bin_sha)
            self.assertEqual(dl_bytes, tgz_bytes)

            tampered_tok = valid_tok[:-1] + ("0" if valid_tok[-1] != "0" else "1")
            conn.request(
                "GET",
                f"/api/plugins/jobs/stages/{bin_sha}/download",
                headers={"Authorization": f"Bearer {tampered_tok}"},
            )
            r_bad_tok = conn.getresponse()
            r_bad_tok.read()
            self.assertEqual(r_bad_tok.status, 401)

            # 5. Submit job with stageId -> pins stage, redacts REXP_STAGE_TOKEN from details & events!
            conn.request(
                "POST",
                "/api/plugins/jobs/submit",
                body=json.dumps(
                    {
                        "name": "staged-http-job",
                        "command": "python eval.py",
                        "stageId": bin_sha,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            r_sub = conn.getresponse()
            sub_doc = json.loads(r_sub.read())
            self.assertEqual(r_sub.status, 200, sub_doc)
            self.assertEqual(sub_doc["details"]["stageId"], bin_sha)
            sub_jid = sub_doc["jobId"]
            self.assertIn(sub_jid, stage_store.list_pinned_jobs(bin_sha))
            # Verify REXP_STAGE_TOKEN value NEVER leaks into details/argv/events (and stays out of user extraEnvKeys)
            self.assertNotIn("extraEnv", sub_doc["details"]["spec"])
            self.assertNotIn("REXP_STAGE_TOKEN", sub_doc["details"]["spec"]["extraEnvKeys"])
            self.assertTrue(
                any("REXP_STAGE_TOKEN" in str(a) for a in (sub_doc["details"].get("argv") or [])),
                sub_doc["details"].get("argv"),
            )
            self.assertNotIn(f"{bin_sha}.", json.dumps(sub_doc))
            self.assertNotIn(valid_tok.rsplit(".", 1)[1], json.dumps(sub_doc))
            for ev in self.server._hub_kernel.store.recent_events(limit=20):
                ev_json = json.dumps(ev)
                self.assertNotIn("extraEnv", ev.get("meta", {}).get("spec", {}))
                self.assertNotIn(f"{bin_sha}.", ev_json)

            # 6. MCP slurm_stage_files + slurm_submit_job(inlineFiles=...)
            conn.request(
                "POST",
                "/mcp",
                body=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 41,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_stage_files",
                            "arguments": {
                                "label": "mcp-stage",
                                "files": [{"path": "mcp_run.py", "content": "print('MCP_OK')\n"}],
                            },
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            r_ms = conn.getresponse()
            ms_doc = json.loads(r_ms.read())
            self.assertEqual(r_ms.status, 200, ms_doc)
            self.assertFalse(ms_doc["result"]["isError"], ms_doc)
            ms_payload = json.loads(ms_doc["result"]["content"][0]["text"])
            self.assertTrue(ms_payload["ok"])
            self.assertEqual(len(ms_payload["stageId"]), 64)

            conn.request(
                "POST",
                "/mcp",
                body=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 42,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_submit_job",
                            "arguments": {
                                "name": "mcp-inline-job",
                                "command": "python inline.py",
                                "inline_files": [{"path": "inline.py", "content": "print('INLINE_OK')\n"}],
                            },
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            r_mi = conn.getresponse()
            mi_doc = json.loads(r_mi.read())
            self.assertEqual(r_mi.status, 200, mi_doc)
            self.assertFalse(mi_doc["result"]["isError"], mi_doc)
            mi_payload = json.loads(mi_doc["result"]["content"][0]["text"])
            self.assertTrue(mi_payload["ok"])
            self.assertEqual(len(mi_payload["details"]["stageId"]), 64)

            # 7. P2-13: DELETE pinned stage returns 409 STAGE_IN_USE; cancelling job unpins it -> DELETE returns 200!
            conn.request("DELETE", f"/api/plugins/jobs/stages/{bin_sha}")
            r_del_pinned = conn.getresponse()
            del_pinned_doc = json.loads(r_del_pinned.read())
            self.assertEqual(r_del_pinned.status, 409, del_pinned_doc)
            self.assertEqual(del_pinned_doc["errorDetail"]["code"], "STAGE_IN_USE")

            conn.request("POST", f"/api/plugins/jobs/{sub_jid}/cancel", body=b"{}", headers={"Content-Type": "application/json"})
            r_cancel = conn.getresponse()
            r_cancel.read()
            self.assertEqual(r_cancel.status, 200)

            conn.request("DELETE", f"/api/plugins/jobs/stages/{bin_sha}")
            r_del = conn.getresponse()
            del_doc = json.loads(r_del.read())
            self.assertEqual(r_del.status, 200, del_doc)
            self.assertTrue(del_doc.get("ok") and del_doc.get("deleted"), del_doc)

            conn.request("HEAD", f"/api/plugins/jobs/stages/{bin_sha}")
            r_gone = conn.getresponse()
            r_gone.read()
            self.assertEqual(r_gone.status, 404)

            # 8. P0-1 & P2-14: Dedicated StageDownloadServer wired to HubHTTPServer rejects /api/*, /mcp, ?token=
            #    even under strategy=none & spoofed X-Forwarded-Groups: admin, and serves valid HMAC Bearer tokens!
            from rexp.hub.plugins.modules.jobs import ensure_stage_download_server

            stage_srv = ensure_stage_download_server(self.server._hub_kernel, force=True)
            self.assertIsNotNone(stage_srv)
            assert stage_srv is not None
            self.assertNotEqual(stage_srv.port, self.port)

            st_tok = stage_store.issue_download_token(stage_id, ttl_s=3600)
            for method, bad_path in (("GET", "/api/me"), ("GET", "/api/v1/hub/overview"), ("POST", "/mcp")):
                sc = http.client.HTTPConnection("127.0.0.1", stage_srv.port, timeout=5.0)
                try:
                    sc.request(
                        method,
                        bad_path,
                        body=b"{}" if method == "POST" else None,
                        headers={"X-Forwarded-User": "evil", "X-Forwarded-Groups": "admin"},
                    )
                    sr = sc.getresponse()
                    sr.read()
                    self.assertEqual(sr.status, 404, f"{method} {bad_path} on StageDownloadServer must be 404")
                finally:
                    sc.close()

            sc_q = http.client.HTTPConnection("127.0.0.1", stage_srv.port, timeout=5.0)
            try:
                sc_q.request("GET", f"/api/plugins/jobs/stages/{stage_id}/download?token={st_tok}")
                sr_q = sc_q.getresponse()
                sr_q.read()
                self.assertEqual(sr_q.status, 401)
            finally:
                sc_q.close()

            sc_ok = http.client.HTTPConnection("127.0.0.1", stage_srv.port, timeout=5.0)
            try:
                sc_ok.request(
                    "GET",
                    f"/api/plugins/jobs/stages/{stage_id}/download",
                    headers={"Authorization": f"Bearer {st_tok}"},
                )
                sr_ok = sc_ok.getresponse()
                dl_ok = sr_ok.read()
                self.assertEqual(sr_ok.status, 200)
                self.assertEqual(sr_ok.getheader("X-REXP-Stage-Sha256"), stage_id)
                self.assertEqual(hashlib.sha256(dl_ok).hexdigest(), stage_id)
            finally:
                sc_ok.close()

            # 9. P2-14: Main Hub HTTP server under forward-auth ignores ?token= query string (returns 401!)
            fa_yaml = self.root / "fa_stage.yaml"
            fa_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustProxyHeaders": True,
                                    "trustedProxies": ["127.0.0.1/32"],
                                    "sharedSecretHeader": "x-rexp-proxy-secret",
                                    "sharedSecret": "fa-secret",
                                    "writerGroups": ["writers"],
                                }
                            },
                            "modules": {
                                "jobs": {"enabled": True, "stageListenHost": "127.0.0.1", "stageListenPort": 0},
                                "cloud": {"enabled": True, "slurmCloud": {"enabled": True, "hubStageForwardPort": 16800}},
                            },
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            fa_srv = make_hub_server(str(self.root / "fa-hub"), "127.0.0.1", 0, plugins_config_path=fa_yaml)
            fa_thread = threading.Thread(target=fa_srv.serve_forever, daemon=True)
            fa_thread.start()
            try:
                # Auto-started dedicated StageDownloadServer because slurmCloud.enabled=True & hubStageForwardPort=16800!
                self.assertIsNotNone(fa_srv._stage_download_server)
                fa_store = get_stage_store(fa_srv._hub_kernel)
                fa_rec = fa_store.stage_files([{"path": "f.py", "content": "x=1\n"}], created_by="alice")
                fa_sid = fa_rec["stageId"]
                fa_tok = fa_store.issue_download_token(fa_sid, ttl_s=600)

                fc = http.client.HTTPConnection("127.0.0.1", fa_srv.server_port, timeout=5.0)
                try:
                    # Query-string ?token= MUST be rejected with 401!
                    fc.request("GET", f"/api/plugins/jobs/stages/{fa_sid}/download?token={fa_tok}")
                    fr_q = fc.getresponse()
                    fr_q.read()
                    self.assertEqual(fr_q.status, 401)

                    # Authorization: Bearer header succeeds with 200!
                    fc.request(
                        "GET",
                        f"/api/plugins/jobs/stages/{fa_sid}/download",
                        headers={"Authorization": f"Bearer {fa_tok}"},
                    )
                    fr_ok = fc.getresponse()
                    fr_ok.read()
                    self.assertEqual(fr_ok.status, 200)
                finally:
                    fc.close()
            finally:
                fa_srv.shutdown()
                fa_srv.server_close()
                fa_thread.join(timeout=3.0)
        finally:
            conn.close()

    def test_mcp_own_pending_cancel_strict_states_toctou_and_stdio_bound_user(self) -> None:
        """P0-2 & P1-2 black-box regression: SUSPENDED/CONFIGURING/TOCTOU blocked, stdio submitAsUser=False + bound user own-PENDING cancel succeeds."""
        import asyncio
        from mcp.server.fastmcp.exceptions import ToolError
        from rexp.hub.mcp import build_hub_mcp

        fa_yaml = self.root / "fa_cancel_guard.yaml"
        fa_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "auth": {"strategy": "forward-auth"},
                    "plugins": {
                        "auth": {
                            "forward-auth": {
                                "enabled": True,
                                "trustProxyHeaders": True,
                                "trustedProxies": ["127.0.0.1/32"],
                                "adminGroups": ["admins"],
                                "writerGroups": ["researchers"],
                            }
                        },
                        "schedulers": {
                            "slurm": {
                                "enabled": True,
                                "submitAsUser": False,
                            }
                        },
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        fa_srv = make_hub_server(
            str(self.root / "fa-cancel-hub"),
            "127.0.0.1",
            0,
            plugins_config_path=fa_yaml,
            sqlite_path=":memory:",
        )
        fa_port = fa_srv.server_port
        fa_thread = threading.Thread(target=fa_srv.serve_forever, daemon=True)
        fa_thread.start()
        try:
            alice_h = {"X-Auth-Request-User": "alice", "X-Auth-Request-Groups": "researchers"}
            bob_h = {"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "researchers"}
            admin_h = {"X-Auth-Request-User": "labadmin", "X-Auth-Request-Groups": "admins"}

            # Bind alice -> linux_alice on the Hub store so bound-user ownership is exercised
            fa_srv._hub_kernel.hub_store.upsert_user_node_binding("alice", "node-mixed-a", "linux_alice")

            now = int(time.time())
            state = json.loads(self.state_file.read_text(encoding="utf-8")) if self.state_file.is_file() else {
                "next_id": 950,
                "nodes": [
                    {
                        "name": "node-mixed-a",
                        "hostname": "node-mixed-a",
                        "state": ["IDLE"],
                        "partitions": ["zone-a"],
                        "features": ["fp16", "zone-a"],
                        "active_features": ["fp16", "zone-a"],
                        "cpus": 32,
                        "real_memory": 128000,
                        "gres": "gpu:rtx4080s:1(S:0)",
                        "gres_used": "gpu:rtx4080s:0(IDX:N/A)",
                        "drained_tres": [],
                        "boot_time": {"set": True, "infinite": False, "number": now - 3600},
                        "slurmd_start_time": {"set": True, "infinite": False, "number": now - 3500},
                        "version": "26.11.1",
                    }
                ],
                "jobs": [],
                "history": [],
            }

            def _mk_job(jid: int, user_name: str, states: list[str], *, toctou: bool = False) -> dict:
                rec = {
                    "job_id": jid,
                    "name": f"job-{jid}",
                    "user_name": user_name,
                    "partition": "zone-a",
                    "job_state": states,
                    "state_reason": "Resources" if states == ["PENDING"] else "None",
                    "nodes": "node-mixed-a",
                    "batch_host": "node-mixed-a",
                    "cpus": {"set": True, "number": 1},
                    "memory_per_node": {"set": True, "number": 1024},
                    "submit_time": {"set": True, "number": now},
                    "start_time": {"set": True, "number": 0 if states == ["PENDING"] else now},
                    "standard_output": str(self.log_dir / f"job-{jid}.out"),
                    "command": "sleep 60",
                    "comment": "",
                    "current_working_directory": str(self.log_dir),
                }
                if toctou:
                    rec["flip_to_running_on_scancel"] = True
                return rec

            from rexp.hub.plugins.schedulers.slurm import resolve_local_os_user

            hub_os_user = str(resolve_local_os_user() or "alice")

            # Seed 6 jobs under submitAsUser=False:
            # 951: alice's SUSPENDED job -> MUST block without confirm=True (never invoke scancel)
            # 952: alice's CONFIGURING job -> MUST block without confirm=True (never invoke scancel)
            # 953: alice's PENDING job that flips to RUNNING right before scancel (TOCTOU!) -> invokes scancel --state=PENDING, fails 409/CONFIRMATION_REQUIRED, stays RUNNING
            # 954: alice's PENDING job running under Hub OS service user (submitAsUser=False, job_meta.user=alice) -> stdio own-PENDING cancel succeeds
            # 955: alice's PENDING job running under bound Linux user linux_alice (job_meta.user=alice) -> stdio own-PENDING cancel succeeds
            # 956: service-account PENDING job with NO job_meta -> fails closed even for alice!
            state["jobs"] = [
                _mk_job(951, hub_os_user, ["SUSPENDED"]),
                _mk_job(952, hub_os_user, ["CONFIGURING"]),
                _mk_job(953, hub_os_user, ["PENDING"], toctou=True),
                _mk_job(954, hub_os_user, ["PENDING"]),
                _mk_job(955, "linux_alice", ["PENDING"]),
                _mk_job(956, hub_os_user, ["PENDING"]),
            ]
            state["scancel_calls"] = []
            self.state_file.write_text(json.dumps(state), encoding="utf-8")
            for alice_jid in ("951", "952", "953", "954", "955"):
                fa_srv._hub_kernel.store.save_job_meta(alice_jid, user="alice", node="node-mixed-a")

            def _mcp_call(name: str, arguments: dict, headers: dict, req_id: int) -> dict:
                c = http.client.HTTPConnection("127.0.0.1", fa_port, timeout=10.0)
                try:
                    c.request(
                        "POST",
                        "/mcp",
                        body=json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "method": "tools/call",
                                "params": {"name": name, "arguments": arguments},
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json", **headers},
                    )
                    r = c.getresponse()
                    raw = r.read()
                    self.assertEqual(r.status, 200, raw)
                    return json.loads(raw)
                finally:
                    c.close()

            # 1. SUSPENDED (951) and CONFIGURING (952) MUST be rejected without confirm=True
            for jid in ("951", "952"):
                doc = _mcp_call("slurm_cancel_job", {"job_id": jid, "confirm": False}, alice_h, req_id=1)
                self.assertTrue(doc["result"]["isError"], f"Job {jid} must require confirm=True: {doc}")
                self.assertIn("CONFIRMATION_REQUIRED", doc["result"]["content"][0]["text"])
            st_after_sc = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.assertEqual(st_after_sc.get("scancel_calls"), [], "scancel must not run for SUSPENDED/CONFIGURING")
            alive_ids = {str(j["job_id"]) for j in st_after_sc["jobs"]}
            self.assertTrue({"951", "952"}.issubset(alive_ids))

            # 2. TOCTOU (953): job is PENDING during check, flips to RUNNING at scancel --state=PENDING -> MUST fail 409/CONFIRMATION_REQUIRED and remain RUNNING!
            doc_toctou = _mcp_call("slurm_cancel_job", {"job_id": "953", "confirm": False}, alice_h, req_id=2)
            self.assertTrue(doc_toctou["result"]["isError"], f"TOCTOU job 953 must fail closed: {doc_toctou}")
            self.assertIn("CONFIRMATION_REQUIRED", doc_toctou["result"]["content"][0]["text"])
            st_after_toctou = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.assertTrue(
                any("--state=PENDING" in call and "953" in call for call in st_after_toctou.get("scancel_calls", [])),
                f"Expected atomic scancel --state=PENDING 953 call: {st_after_toctou.get('scancel_calls')}",
            )
            j953 = next((j for j in st_after_toctou["jobs"] if str(j["job_id"]) == "953"), None)
            self.assertIsNotNone(j953, "TOCTOU job 953 must NOT have been killed after flipping to RUNNING")
            assert j953 is not None
            self.assertEqual(j953["job_state"], ["RUNNING"])

            # 3. Bob (403 FORBIDDEN) and Admin (409 CONFIRMATION_REQUIRED) CANNOT cancel Alice's own PENDING jobs (954, 955) without confirm=True
            for expected_code, other_h in (("FORBIDDEN", bob_h), ("CONFIRMATION_REQUIRED", admin_h)):
                for jid in ("954", "955"):
                    doc_other = _mcp_call("slurm_cancel_job", {"job_id": jid, "confirm": False}, other_h, req_id=3)
                    self.assertTrue(doc_other["result"]["isError"], doc_other)
                    self.assertIn(expected_code, doc_other["result"]["content"][0]["text"])

            # 4. Stdio MCP (SSOT server-side check): Alice CAN cancel BOTH 954 (submitAsUser=False -> Hub OS user, job_meta.user=alice)
            #    AND 955 (bound Linux user linux_alice) without confirm=True, while STILL blocked on 951/952/953 and unowned 956!
            stdio_alice = build_hub_mcp(
                base_url=f"http://127.0.0.1:{fa_port}",
                include_legacy=False,
                extra_headers=alice_h,
            )
            for blocked_jid in ("951", "952", "953"):
                with self.assertRaises(ToolError) as ctx_err:
                    asyncio.run(stdio_alice.call_tool("slurm_cancel_job", {"job_id": blocked_jid, "confirm": False}))
                self.assertIn("CONFIRMATION_REQUIRED", str(ctx_err.exception))
            with self.assertRaises(ToolError):
                asyncio.run(stdio_alice.call_tool("slurm_cancel_job", {"job_id": "956", "confirm": False}))

            for own_pending_jid in ("954", "955"):
                res_stdio = asyncio.run(
                    stdio_alice.call_tool("slurm_cancel_job", {"job_id": own_pending_jid, "confirm": False})
                )
                payload = (
                    res_stdio[1]
                    if isinstance(res_stdio, tuple) and len(res_stdio) == 2 and isinstance(res_stdio[1], dict)
                    else json.loads((res_stdio[0] if isinstance(res_stdio, tuple) else res_stdio)[0].text)
                )
                self.assertTrue(payload.get("ok"), f"Stdio cancel of own PENDING job {own_pending_jid} failed: {payload}")

            st_final = json.loads(self.state_file.read_text(encoding="utf-8"))
            final_ids = {str(j["job_id"]) for j in st_final["jobs"]}
            self.assertNotIn("954", final_ids)
            self.assertNotIn("955", final_ids)
            self.assertTrue({"951", "952", "953", "956"}.issubset(final_ids))
        finally:
            fa_srv.shutdown()
            fa_srv.server_close()
            fa_thread.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
