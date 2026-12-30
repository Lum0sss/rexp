"""Real Black-Box HTTP/1.1, Streamable MCP, DrainGuard Exemption & Security Tests for GPU Borrowing."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import yaml

from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard
from rexp.hub.plugins.schedulers.slurm import SlurmSchedulerPlugin
from rexp.preempt.daemon import PreemptDaemon
from rexp.preempt.models import BorrowJobState, GpuPreemptState, PreemptConfig

_SLURM_SHIM_CODE = r"""
import json, os, pathlib, sys, time

STATE_FILE = pathlib.Path(os.environ["REXP_PREEMPT_BB_SLURM_STATE"])

def load():
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    now = int(time.time())
    return {
        "nodes": [
            {
                "name": "node-borrow-a",
                "hostname": "node-borrow-a",
                "state": ["IDLE"],
                "partitions": ["zone-a"],
                "features": ["fp16", "zone-a"],
                "active_features": ["fp16", "zone-a"],
                "cpus": 32,
                "real_memory": 128000,
                "gres": "gpu:v100:2(S:0)",
                "gres_used": "gpu:v100:0(IDX:N/A)",
                "drained_tres": [],
                "boot_time": {"set": True, "infinite": False, "number": now - 1000},
                "slurmd_start_time": {"set": True, "infinite": False, "number": now - 900},
                "version": "26.11.1",
            }
        ],
        "jobs": [],
    }

def save(st):
    STATE_FILE.write_text(json.dumps(st), encoding="utf-8")

cmd = sys.argv[1]
args = sys.argv[2:]
st = load()

if cmd == "scontrol":
    if args[:2] == ["show", "node"] and "--json" in args:
        print(json.dumps({"nodes": st["nodes"], "errors": []}))
        sys.exit(0)
    if args[:1] == ["update"]:
        kv = dict(a.split("=", 1) for a in args[1:] if "=" in a)
        node = next(n for n in st["nodes"] if n["name"] == kv.get("NodeName"))
        if kv.get("State") == "DRAIN_TRES":
            idx = int(kv.get("TresIndex", "0"))
            node["drained_tres"] = [d for d in node["drained_tres"] if int(d["index"]) != idx]
            node["drained_tres"].append({
                "tres_name": "gres/gpu:v100",
                "index": idx,
                "reason": kv.get("Reason", "external_process:unknown"),
                "uuid": f"GPU-BORR-{idx}",
            })
        elif kv.get("State") == "RESUME_TRES":
            idx = int(kv.get("TresIndex", "0"))
            node["drained_tres"] = [d for d in node["drained_tres"] if int(d["index"]) != idx]
        save(st)
        sys.exit(0)
if cmd == "squeue" and "--json" in args:
    print(json.dumps({"jobs": st["jobs"], "errors": []}))
    sys.exit(0)
if cmd == "sinfo":
    print("zone-a")
    sys.exit(0)
sys.exit(0)
"""


def _write_slurm_shims(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim_py = bin_dir / "slurm_shim.py"
    shim_py.write_text(_SLURM_SHIM_CODE, encoding="utf-8")
    for name in ("scontrol", "squeue", "sinfo", "sbatch", "scancel", "sacct"):
        if sys.platform == "win32":
            p = bin_dir / f"{name}.cmd"
            p.write_text(f'@echo off\r\n"{sys.executable}" "{shim_py}" {name} %*\r\n', encoding="utf-8")
        else:
            p = bin_dir / name
            p.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{shim_py}" {name} "$@"\n', encoding="utf-8")
            os.chmod(p, 0o755)


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        hdrs = {"Host": f"127.0.0.1:{port}"}
        if headers:
            hdrs.update(headers)
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data_raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        parsed = json.loads(data_raw.decode("utf-8")) if data_raw else {}
        return resp.status, resp_hdrs, parsed
    finally:
        conn.close()


class TestBlackboxPreemptionHubAndMcp(unittest.TestCase):
    def test_mock_hub_rest_snapshot_and_streamable_mcp_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = make_hub_server(
                str(Path(tmp) / "hub"),
                "127.0.0.1",
                0,
                mock_mode=True,
                monitoring_mode="always",
                sqlite_path=":memory:",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # 1. GET /api/preemption/status returns exact contract + seeded mock state
                st, _, body = _http_json(port, "GET", "/api/preemption/status")
                self.assertEqual(st, 200)
                self.assertTrue(body["ok"])
                data = body["data"]
                self.assertTrue(data["enabled"])
                self.assertGreaterEqual(len(data["nodes"]), 2)
                flagship = next(n for n in data["nodes"] if n["nodeId"] == "node-flagship")
                self.assertEqual(flagship["gpus"][0]["state"], GpuPreemptState.BORROWED_FROM_OWNER.value)
                self.assertEqual(flagship["gpus"][0]["borrowerJobId"], "brw-mock-001")
                self.assertTrue(any(j["state"] == BorrowJobState.FROZEN.value for j in data["borrowJobs"]))
                self.assertTrue(any(e["event"] == "RECLAIM" for e in data["recentEvents"]))

                # 2. MonitorSnapshot carries additive `preemption` overlay on GPU 0
                st, _, snap = _http_json(port, "GET", "/api/plugins/monitor/snapshot")
                self.assertEqual(st, 200)
                snap_flagship = next(n for n in snap["nodes"] if n["id"] == "node-flagship")
                self.assertIn("preemption", snap_flagship["gpus"][0])
                self.assertEqual(snap_flagship["gpus"][0]["preemption"]["state"], "BORROWED_FROM_OWNER")

                # 3. POST /api/preemption/borrow -> logs -> reclaim -> cancel
                st, _, sub = _http_json(
                    port,
                    "POST",
                    "/api/preemption/borrow",
                    body={
                        "name": "bb-borrow-test",
                        "command": "python run_eval.py",
                        "node": "node-flagship",
                        "gpuIndex": 3,
                    },
                )
                self.assertEqual(st, 200)
                bid = sub["data"]["borrowId"]
                self.assertEqual(sub["data"]["state"], "RUNNING")

                st, _, logs = _http_json(port, "GET", f"/api/preemption/borrow/{bid}/logs?lines=50")
                self.assertEqual(st, 200)
                self.assertIn("bb-borrow-test", logs["data"]["content"])

                st, _, rec = _http_json(
                    port,
                    "POST",
                    "/api/preemption/reclaim",
                    body={"node": "node-flagship", "gpuIndex": 3, "reason": "bb_reclaim"},
                )
                self.assertEqual(st, 200)
                self.assertTrue(rec["data"]["reclaimed"])

                st, _, can = _http_json(port, "POST", f"/api/preemption/borrow/{bid}/cancel", body={})
                self.assertEqual(st, 200)
                self.assertEqual(can["data"]["state"], "CANCELLED")
                self.assertTrue(can["data"]["suspendBeforeKill"])

                # 4. Streamable HTTP MCP: initialize, tools/list, preemption_status, submit, cancel guard + confirm
                st, hdrs, init = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "bb", "version": "1"}},
                    },
                )
                self.assertEqual(st, 200)
                sid = hdrs["mcp-session-id"]
                m_hdrs = {"Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-03-26"}

                st, _, tl = _http_json(
                    port, "POST", "/mcp", body={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=m_hdrs
                )
                self.assertEqual(st, 200)
                names = {tool["name"] for tool in tl["result"]["tools"]}
                self.assertTrue({"preemption_status", "preemption_submit_borrow", "preemption_cancel_borrow"} <= names)

                st, _, p_stat = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "preemption_status", "arguments": {}}},
                    headers=m_hdrs,
                )
                self.assertEqual(st, 200)
                self.assertFalse(p_stat["result"]["isError"])
                p_stat_obj = json.loads(p_stat["result"]["content"][0]["text"])
                self.assertTrue(p_stat_obj["data"]["enabled"])

                st, _, p_sub = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "preemption_submit_borrow",
                            "arguments": {"name": "mcp-borrow", "command": "echo hi", "node": "node-flagship", "gpu_index": 3},
                        },
                    },
                    headers=m_hdrs,
                )
                self.assertEqual(st, 200)
                self.assertFalse(p_sub["result"]["isError"])
                mcp_bid = json.loads(p_sub["result"]["content"][0]["text"])["data"]["borrowId"]

                # Cancel without confirm=true MUST fail
                st, _, p_can_no = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "preemption_cancel_borrow", "arguments": {"borrow_id": mcp_bid}},
                    },
                    headers=m_hdrs,
                )
                self.assertEqual(st, 200)
                self.assertTrue(p_can_no["result"]["isError"])
                self.assertIn("CONFIRMATION_REQUIRED", p_can_no["result"]["content"][0]["text"])

                # Cancel with confirm=true succeeds
                st, _, p_can_yes = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "preemption_cancel_borrow", "arguments": {"borrow_id": mcp_bid, "confirm": True}},
                    },
                    headers=m_hdrs,
                )
                self.assertEqual(st, 200)
                self.assertFalse(p_can_yes["result"]["isError"])

                # /api/ai/skill?format=json includes preemption section
                st, _, skill = _http_json(port, "GET", "/api/ai/skill?format=json")
                self.assertEqual(st, 200)
                self.assertIn("preemption_submit_borrow", skill["markdown"])
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)

    def test_forward_auth_role_enforcement_on_preemption_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugins_yaml = Path(tmp) / "plugins.yaml"
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustProxyHeaders": True,
                                    "trustedProxies": ["127.0.0.1"],
                                    "adminGroups": ["admin"],
                                    "writerGroups": ["researcher"],
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            srv = make_hub_server(
                str(Path(tmp) / "hub-fa"),
                "127.0.0.1",
                0,
                mock_mode=True,
                plugins_config_path=plugins_yaml,
                sqlite_path=":memory:",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                viewer_h = {"X-Auth-Request-User": "alice", "X-Auth-Request-Groups": "viewer"}
                writer_h = {"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "researcher"}
                admin_h = {"X-Auth-Request-User": "root", "X-Auth-Request-Groups": "admin"}

                # Unauthenticated -> 401
                st, _, _ = _http_json(port, "GET", "/api/preemption/status")
                self.assertEqual(st, 401)

                # Viewer can read status, but CANNOT read another user's borrow logs (P1-9 -> 403),
                # and is forbidden on submit/cancel/reclaim
                st, _, _ = _http_json(port, "GET", "/api/preemption/status", headers=viewer_h)
                self.assertEqual(st, 200)
                st, _, _ = _http_json(port, "GET", "/api/preemption/borrow/brw-mock-001/logs", headers=viewer_h)
                self.assertEqual(st, 403)
                # Writer (bob) also CANNOT read another user's borrow logs (brw-mock-001 belongs to researcher -> 403)
                st, _, _ = _http_json(port, "GET", "/api/preemption/borrow/brw-mock-001/logs", headers=writer_h)
                self.assertEqual(st, 403)
                # Admin CAN read any borrow job's logs -> 200
                st, _, adm_logs = _http_json(port, "GET", "/api/preemption/borrow/brw-mock-001/logs", headers=admin_h)
                self.assertEqual(st, 200, adm_logs)
                st, _, _ = _http_json(
                    port,
                    "POST",
                    "/api/preemption/borrow",
                    body={"name": "denied", "command": "echo x"},
                    headers=viewer_h,
                )
                self.assertEqual(st, 403)
                st, _, _ = _http_json(
                    port, "POST", "/api/preemption/borrow/brw-mock-001/cancel", body={}, headers=viewer_h
                )
                self.assertEqual(st, 403)
                st, _, _ = _http_json(
                    port,
                    "POST",
                    "/api/preemption/reclaim",
                    body={"node": "node-flagship", "gpuIndex": 0},
                    headers=viewer_h,
                )
                self.assertEqual(st, 403)

                # Writer can submit, read OWN logs, & cancel; forbidden on admin-only reclaim
                st, _, sub = _http_json(
                    port,
                    "POST",
                    "/api/preemption/borrow",
                    body={"name": "writer-job", "command": "echo ok", "node": "node-flagship", "gpuIndex": 3},
                    headers=writer_h,
                )
                self.assertEqual(st, 200)
                # Verify AuthContext.user_id attribution (NOT fallback "rexp"!)
                self.assertEqual(sub["data"]["job"]["user"], "bob")
                bid = sub["data"]["borrowId"]

                # Owner bob CAN read own borrow job logs -> 200; non-owner viewer alice -> 403; admin -> 200
                st_own_logs, _, own_logs = _http_json(
                    port, "GET", f"/api/preemption/borrow/{bid}/logs", headers=writer_h
                )
                self.assertEqual(st_own_logs, 200, own_logs)
                st_other_logs, _, _ = _http_json(
                    port, "GET", f"/api/preemption/borrow/{bid}/logs", headers=viewer_h
                )
                self.assertEqual(st_other_logs, 403)
                st_adm_own_logs, _, _ = _http_json(
                    port, "GET", f"/api/preemption/borrow/{bid}/logs", headers=admin_h
                )
                self.assertEqual(st_adm_own_logs, 200)

                # GET /api/plugins exposes running preemption_hooks
                st_pl, _, pl = _http_json(port, "GET", "/api/plugins", headers=viewer_h)
                self.assertEqual(st_pl, 200)
                self.assertIn("preemption_hooks", pl)
                self.assertTrue(any(p["status"] == "running" for p in pl["preemption_hooks"]))
                st, _, _ = _http_json(
                    port,
                    "POST",
                    "/api/preemption/reclaim",
                    body={"node": "node-flagship", "gpuIndex": 3},
                    headers=writer_h,
                )
                self.assertEqual(st, 403)

                # Admin succeeds on reclaim; writer can cancel
                st, _, _ = _http_json(
                    port,
                    "POST",
                    "/api/preemption/reclaim",
                    body={"node": "node-flagship", "gpuIndex": 3},
                    headers=admin_h,
                )
                self.assertEqual(st, 200)
                st, _, _ = _http_json(port, "POST", f"/api/preemption/borrow/{bid}/cancel", body={}, headers=writer_h)
                self.assertEqual(st, 200)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)

    def test_drain_guard_exempts_borrower_pids_but_drains_wild_processes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            bin_dir = tmp / "bin"
            _write_slurm_shims(bin_dir)
            state_file = tmp / "slurm_state.json"

            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{old_path}"
            os.environ["REXP_PREEMPT_BB_SLURM_STATE"] = str(state_file)
            try:
                sched = SlurmSchedulerPlugin(log_dir=str(tmp / "logs"))
                store = TelemetryStore(sqlite_path=":memory:")
                try:
                    store.upsert_node(
                        {
                            "id": "node-borrow-a",
                            "provider": "static-ssh",
                            "slurmNode": "node-borrow-a",
                            "os": "linux",
                        }
                    )
                    now_ms = int(time.time() * 1000)
                    store.set_channel_status("node-borrow-a", "gpu", {"state": "connected", "error": "", "at": now_ms})
                    store.update_gpus(
                        "node-borrow-a",
                        [
                            {
                                "index": 0,
                                "uuid": "GPU-BORR-0",
                                "name": "Tesla V100",
                                "util": 88,
                                "memUsedMiB": 12000,
                                "memTotalMiB": 32768,
                            },
                            {
                                "index": 1,
                                "uuid": "GPU-BORR-1",
                                "name": "Tesla V100",
                                "util": 75,
                                "memUsedMiB": 8000,
                                "memTotalMiB": 32768,
                            },
                        ],
                        now_ms=now_ms,
                    )
                    # 1. Fail-closed without pmon (pmon_available=False, no smPct/memPct):
                    # GPU 0 (managed borrower PID 42424) stays exempt; GPU 1 (wild PID 99999) MUST fail-closed & drain!
                    store.update_processes(
                        "node-borrow-a",
                        [
                            {"gpuUuid": "GPU-BORR-0", "pid": 42424, "name": "python", "usedMemoryMiB": 12000, "user": "borrower"},
                            {"gpuUuid": "GPU-BORR-1", "pid": 99999, "name": "vllm", "usedMemoryMiB": 8000, "user": "wilduser"},
                        ],
                        now_ms=now_ms,
                        pmon_available=False,
                    )

                    guard = SingleGpuDrainGuard(sched)
                    res_no_pmon = guard.reconcile_all(
                        store,
                        require_fresh=True,
                        max_stale_ms=30_000,
                        now_ms=now_ms + 1000,
                        exempt_pids_by_node={"node-borrow-a": {42424}},
                    )
                    self.assertTrue(res_no_pmon["ok"])
                    node_res_np = res_no_pmon["results"][0]
                    drained_np = [a["slurmIndex"] for a in node_res_np["actions"] if a["action"] == "drain"]
                    self.assertNotIn(0, drained_np)
                    self.assertEqual(node_res_np["gpuOwners"]["0"]["source"], "preempt_borrower")
                    self.assertIn(1, drained_np)

                    # 2. Resume GPU 1, then verify active pmon (smPct=75, memPct=40, pmon_available=True) ALSO drains GPU 1
                    # while keeping borrower GPU 0 exempt!
                    sched.resume_gpu("node-borrow-a", 1)
                    store.update_processes(
                        "node-borrow-a",
                        [
                            {"gpuUuid": "GPU-BORR-0", "pid": 42424, "name": "python", "usedMemoryMiB": 12000, "user": "borrower", "smPct": 88.0, "memPct": 50.0},
                            {"gpuUuid": "GPU-BORR-1", "pid": 99999, "name": "vllm", "usedMemoryMiB": 8000, "user": "wilduser", "smPct": 75.0, "memPct": 40.0},
                        ],
                        now_ms=now_ms + 2000,
                        pmon_available=True,
                    )
                    res = guard.reconcile_all(
                        store,
                        require_fresh=True,
                        max_stale_ms=30_000,
                        now_ms=now_ms + 2500,
                        exempt_pids_by_node={"node-borrow-a": {42424}},
                    )
                    self.assertTrue(res["ok"])
                    node_res = res["results"][0]
                    drained_indices = [a["slurmIndex"] for a in node_res["actions"] if a["action"] == "drain"]
                    # GPU 0 (managed borrower PID 42424) MUST NOT be drained!
                    self.assertNotIn(0, drained_indices)
                    self.assertEqual(node_res["gpuOwners"]["0"]["source"], "preempt_borrower")
                    # GPU 1 (wild PID 99999) MUST be drained!
                    self.assertIn(1, drained_indices)
                finally:
                    store.close()
            finally:
                os.environ["PATH"] = old_path

    @unittest.skipUnless(sys.platform == "linux", "Real Unix-socket rexp-preemptd Hub E2E runs on Linux")
    def test_real_hub_with_real_preemptd_and_symlink_log_escape_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            meminfo = tmp / "meminfo"
            meminfo.write_text("MemTotal: 131072000 kB\nMemAvailable: 98304000 kB\n", encoding="utf-8")
            import shutil as _shutil
            from rexp.preempt.gate_build import compile_gate_library
            if _shutil.which("gcc"):
                dummy_gate = compile_gate_library(tmp / "librexp_gpu_gate.so")
            else:
                dummy_gate = tmp / "dummy_gate.so"
                dummy_gate.write_bytes(b"")
            fake_probe = tmp / "fake_gpu_probe.sh"
            fake_probe.write_text(
                "#!/usr/bin/env sh\n"
                "case \"$*\" in\n"
                "  *--query-gpu*) echo '0, 0, 0, 32768, GPU-CI-0' ;;\n"
                "  *--query-compute-apps*) : ;;\n"
                "esac\n"
                "exit 0\n",
                encoding="utf-8",
            )
            os.chmod(fake_probe, 0o755)
            cfg = PreemptConfig(
                node_id="local-ci",
                slurm_node="local-ci",
                enabled_gpus=[0],
                poll_interval_s=0.2,
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "preempt.db"),
                borrow_log_dir=str(tmp / "borrow_logs"),
                use_systemd_scope=False,
                meminfo_path=str(meminfo),
                cuda_checkpoint_bin="/bin/true",
                gate_lib_path=str(dummy_gate),
                gpu_probe_bin=str(fake_probe),
            )
            daemon = PreemptDaemon(cfg)
            daemon.start()

            hub_cfg = {
                "plugins": {
                    "providers": {
                        "static-ssh": {
                            "enabled": True,
                            "hosts": [
                                {
                                    "id": "local-ci",
                                    "name": "Local CI Preempt Node",
                                    "local": True,
                                    "slurmNode": "local-ci",
                                    "os": "linux",
                                    "preemption": {
                                        "enabled": True,
                                        "local": True,
                                        "controlSocket": str(cfg.control_socket_path),
                                    },
                                }
                            ],
                        },
                        "slurm-nodes": {"enabled": False},
                    }
                }
            }
            srv = make_hub_server(
                str(tmp / "hub-real"),
                "127.0.0.1",
                0,
                kernel_config=hub_cfg,
                sqlite_path=":memory:",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                st, _, status = _http_json(port, "GET", "/api/preemption/status")
                self.assertEqual(st, 200)
                self.assertTrue(status["data"]["enabled"])
                self.assertEqual(status["data"]["nodes"][0]["nodeId"], "local-ci")

                # Submit real shell job via Hub REST -> real rexp-preemptd -> real log output
                st, _, sub = _http_json(
                    port,
                    "POST",
                    "/api/preemption/borrow",
                    body={
                        "name": "real-daemon-job",
                        "command": "echo REAL_PREEMPT_HELLO; sleep 0.2",
                        "node": "local-ci",
                        "gpuIndex": 0,
                    },
                )
                self.assertEqual(st, 200)
                bid = sub["data"]["borrowId"]

                # Bounded poll loop (no fragile fixed sleep!)
                logs = {}
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st, _, logs = _http_json(port, "GET", f"/api/preemption/borrow/{bid}/logs?lines=50")
                    self.assertEqual(st, 200)
                    if "REAL_PREEMPT_HELLO" in (logs.get("data") or {}).get("content", ""):
                        break
                    time.sleep(0.05)
                self.assertIn("REAL_PREEMPT_HELLO", (logs.get("data") or {}).get("content", ""))

                # Security: symlink escape inside borrow_log_dir pointing to /etc/passwd MUST be rejected (403)!
                secret_file = tmp / "outside_secret.txt"
                secret_file.write_text("TOP_SECRET_DATA\n", encoding="utf-8")
                evil_link = Path(cfg.borrow_log_dir) / "evil_escape.log"
                os.symlink(str(secret_file), str(evil_link))

                st, _, evil_sub = _http_json(
                    port,
                    "POST",
                    "/api/preemption/borrow",
                    body={
                        "name": "evil-log-job",
                        "command": "echo nope",
                        "node": "local-ci",
                        "logPath": str(evil_link),
                    },
                )
                self.assertEqual(st, 403, f"Expected 403 blocking symlink logPath, got {st} {evil_sub}")

                # Also verify direct read tampering (replace existing job's log with symlink) returns 403
                job_log = Path(sub["data"]["logPath"])
                job_log.unlink()
                os.symlink(str(secret_file), str(job_log))
                st, _, evil_read = _http_json(port, "GET", f"/api/preemption/borrow/{bid}/logs?lines=50")
                self.assertEqual(st, 403, f"Expected 403 on symlink leaf log read, got {st} {evil_read}")
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)
                daemon.stop()

    def test_stdio_hub_mcp_30_tool_parity_and_hub_client_unified_roundtrip(self) -> None:
        """Milestone 4 regression: stdio build_hub_mcp() achieves exact 30-tool 1:1 parity with HTTP /mcp & asgi.py, and HubClient covers all unified endpoints."""
        import asyncio
        from contextvars import ContextVar
        from rexp.hub.asgi import build_kernel_fastmcp
        from rexp.hub.client import HubClient, HubClientError
        from rexp.hub.mcp import build_hub_mcp
        from rexp.hub.plugins.modules.ai_mcp import MCP_TOOL_SPECS

        with tempfile.TemporaryDirectory() as tmp:
            srv = make_hub_server(
                str(Path(tmp) / "hub-mcp-parity"),
                "127.0.0.1",
                0,
                mock_mode=True,
                monitoring_mode="always",
                sqlite_path=":memory:",
            )
            port = srv.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                expected_30 = {spec["name"] for spec in MCP_TOOL_SPECS}
                self.assertEqual(len(expected_30), 32)
                self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "read"), 15)
                self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "write"), 11)
                self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "admin"), 6)
                for m4_tool in (
                    "slurm_wait_jobs",
                    "slurm_update_job",
                    "slurm_reserve_node",
                    "slurm_container_images",
                    "slurm_import_container_image",
                ):
                    self.assertIn(m4_tool, expected_30)

                # 1. Exact 30-tool parity across ai_mcp.py (MCP_TOOL_SPECS), asgi.py (FastMCP), and stdio mcp.py
                #    including tool names, descriptions, exact inputSchema property keys, and ToolAnnotations!
                from mcp.server.fastmcp.exceptions import ToolError

                stdio_unified = build_hub_mcp(base_url=base_url, include_legacy=False)
                stdio_tools = asyncio.run(stdio_unified.list_tools())
                stdio_by_name = {tool.name: tool for tool in stdio_tools}
                stdio_names = set(stdio_by_name.keys())
                self.assertEqual(stdio_names, expected_30)

                asgi_fastmcp = build_kernel_fastmcp(
                    srv._hub_kernel,
                    auth_context_var=ContextVar("test_auth_ctx", default=None),
                )
                asgi_tools = asyncio.run(asgi_fastmcp.list_tools())
                asgi_by_name = {tool.name: tool for tool in asgi_tools}
                asgi_names = set(asgi_by_name.keys())
                self.assertEqual(stdio_names, asgi_names)

                # Assert EXACT inputSchema property-key, description, and ToolAnnotations equality across HTTP /mcp, ASGI FastMCP, and Stdio MCP for ALL 30 tools!
                st_tl, _, http_tl = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={"jsonrpc": "2.0", "id": 101, "method": "tools/list"},
                )
                self.assertEqual(st_tl, 200, http_tl)
                http_by_name = {t["name"]: t for t in http_tl["result"]["tools"]}
                self.assertEqual(set(http_by_name.keys()), expected_30)

                specs_by_name = {spec["name"]: spec for spec in MCP_TOOL_SPECS}
                for tname in sorted(expected_30):
                    spec = specs_by_name[tname]
                    exp_ann = spec.get("annotations") or {}

                    stdio_obj = stdio_by_name[tname]
                    asgi_obj = asgi_by_name[tname]
                    http_obj = http_by_name[tname]

                    self.assertEqual(stdio_obj.description, spec["description"], f"Stdio description mismatch for {tname}")
                    self.assertEqual(asgi_obj.description, spec["description"], f"ASGI description mismatch for {tname}")
                    self.assertEqual(http_obj["description"], spec["description"], f"HTTP description mismatch for {tname}")

                    self.assertIsNotNone(stdio_obj.annotations, f"Missing ToolAnnotations for stdio tool {tname}")
                    self.assertIsNotNone(asgi_obj.annotations, f"Missing ToolAnnotations for ASGI tool {tname}")
                    for ann_key in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
                        self.assertEqual(
                            getattr(stdio_obj.annotations, ann_key),
                            exp_ann.get(ann_key),
                            f"Annotation {ann_key} mismatch for stdio tool {tname}",
                        )
                        self.assertEqual(
                            getattr(asgi_obj.annotations, ann_key),
                            exp_ann.get(ann_key),
                            f"Annotation {ann_key} mismatch for ASGI tool {tname}",
                        )
                        self.assertEqual(
                            (http_obj.get("annotations") or {}).get(ann_key),
                            exp_ann.get(ann_key),
                            f"Annotation {ann_key} mismatch for HTTP tool {tname}",
                        )

                    http_props = set((http_obj["inputSchema"].get("properties") or {}).keys())
                    asgi_props = set((asgi_obj.inputSchema.get("properties") or {}).keys())
                    stdio_props = set((stdio_obj.inputSchema.get("properties") or {}).keys())
                    self.assertEqual(http_props, asgi_props, f"HTTP vs ASGI properties mismatch for {tname}")
                    self.assertEqual(http_props, stdio_props, f"HTTP vs Stdio properties mismatch for {tname}")
                    self.assertEqual(
                        asgi_obj.inputSchema,
                        http_obj["inputSchema"],
                        f"HTTP vs ASGI full inputSchema drift for {tname}",
                    )
                    self.assertEqual(
                        stdio_obj.inputSchema,
                        http_obj["inputSchema"],
                        f"HTTP vs Stdio full inputSchema drift for {tname}",
                    )

                # Verify slurm_capabilities include_env description reflects real envProfile fields
                caps_inc_desc = http_by_name["slurm_capabilities"]["inputSchema"]["properties"]["include_env"]["description"]
                for env_field in ("recommendedPython", "pythonCandidates", "venvs", "modelDirs", "models", "notes", "source"):
                    self.assertIn(env_field, caps_inc_desc)
                self.assertNotIn("container runtime", caps_inc_desc)

                # Verify Stdio MCP validates schema constraints locally before calling Hub
                for bad_tool, bad_args in (
                    ("slurm_reserve_node", {"node": "node-flagship", "project": ""}),
                    ("slurm_reserve_node", {"node": "node-flagship"}),
                    ("slurm_reserve_node", {"node": "node-flagship", "project": "p1", "release": True}),
                    ("slurm_reserve_node", {"node": "node-flagship", "note": "n1", "release": True}),
                    ("slurm_wait_jobs", {"job_ids": ["101"], "timeout_seconds": 999.0}),
                    ("slurm_wait_jobs", {"job_ids": ["101"], "poll_interval_seconds": 0.1}),
                    ("slurm_wait_jobs", {"job_ids": ["101"], "mode": "invalid"}),
                    ("slurm_wait_jobs", {"job_ids": []}),
                    ("slurm_history", {"limit": 0}),
                    ("slurm_job_logs", {"job_id": "101", "stream": "both"}),
                ):
                    with self.assertRaises(ToolError, msg=f"Stdio {bad_tool}({bad_args}) should fail validation"):
                        asyncio.run(stdio_unified.call_tool(bad_tool, bad_args))

                # Verify Milestone 4 canonical properties across all 3 transports (single-casing schema; aliases stay wire-only)
                for props_src in (
                    set((http_by_name["slurm_submit_job"]["inputSchema"].get("properties") or {}).keys()),
                    set((asgi_by_name["slurm_submit_job"].inputSchema.get("properties") or {}).keys()),
                    set((stdio_by_name["slurm_submit_job"].inputSchema.get("properties") or {}).keys()),
                ):
                    for expected_key in (
                        "candidate_nodes",
                        "project",
                        "stage_id",
                        "stage_target_dir",
                        "gpu_count",
                        "gpu_type",
                        "container_image",
                    ):
                        self.assertIn(expected_key, props_src)
                    for alias_only_key in (
                        "candidateNodes",
                        "stageId",
                        "stageTargetDir",
                        "gpuCount",
                        "gpuType",
                        "containerImage",
                    ):
                        self.assertNotIn(alias_only_key, props_src)
                for props_src in (
                    set((http_by_name["slurm_capabilities"]["inputSchema"].get("properties") or {}).keys()),
                    set((asgi_by_name["slurm_capabilities"].inputSchema.get("properties") or {}).keys()),
                    set((stdio_by_name["slurm_capabilities"].inputSchema.get("properties") or {}).keys()),
                ):
                    self.assertIn("include_env", props_src)
                    self.assertNotIn("includeEnv", props_src)

                # Verify HTTP /mcp slurm_submit_job accepts snake_case inline_files/stage_id and rejects legacy camelCase stageId!
                st_http_inline, _, http_inline_doc = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 102,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_submit_job",
                            "arguments": {
                                "name": "http-snake-stage-job",
                                "command": "python run.py",
                                "inline_files": [{"path": "run.py", "content": "print('ok')\n"}],
                            },
                        },
                    },
                )
                self.assertEqual(st_http_inline, 200, http_inline_doc)
                self.assertFalse(http_inline_doc["result"]["isError"], http_inline_doc)

                st_http_bad_unknown, _, http_bad_unknown_doc = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 103,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_submit_job",
                            "arguments": {
                                "name": "http-bad-unknown",
                                "command": "python run.py",
                                "nonExistentParam": "abc",
                            },
                        },
                    },
                )
                self.assertEqual(st_http_bad_unknown, 200, http_bad_unknown_doc)
                self.assertIn("error", http_bad_unknown_doc)
                self.assertEqual(http_bad_unknown_doc["error"]["code"], -32602)

                stdio_all = build_hub_mcp(base_url=base_url, include_legacy=True)
                all_names = {tool.name for tool in asyncio.run(stdio_all.list_tools())}
                self.assertTrue(expected_30.issubset(all_names))
                self.assertGreater(len(all_names), 32)

                def _call_stdio(tool_name: str, args: dict) -> dict:
                    res = asyncio.run(stdio_unified.call_tool(tool_name, args))
                    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
                        return res[1]
                    blocks = res[0] if isinstance(res, tuple) else res
                    return json.loads(blocks[0].text)

                # Verify slurm_submit_job accepts command=None for interactive jobs (matching HTTP/ASGI)
                inter_res = _call_stdio("slurm_submit_job", {"name": "stdio-inter", "job_kind": "interactive"})
                self.assertTrue(inter_res.get("ok") or inter_res.get("jobId"))

                # Verify 27th tool slurm_stage_files + slurm_submit_job with stage_id round-trip via stdio MCP
                staged_res = _call_stdio(
                    "slurm_stage_files",
                    {
                        "files": [{"path": "train.py", "content": "print('mcp-staged')\n"}],
                        "label": "stdio-stage-test",
                    },
                )
                self.assertTrue(staged_res.get("ok"))
                self.assertTrue(staged_res.get("stageId"))
                staged_sub = _call_stdio(
                    "slurm_submit_job",
                    {
                        "name": "stdio-staged-job",
                        "command": "python train.py",
                        "stage_id": staged_res["stageId"],
                    },
                )
                self.assertTrue(staged_sub.get("ok") or staged_sub.get("jobId"))

                # 2. Preemption round-trip via HubClient & stdio MCP (testing StrictBool confirm via real call_tool()!)
                cli = HubClient(base_url=base_url, token="")
                p_st = _call_stdio("preemption_status", {})
                self.assertTrue(p_st["data"]["enabled"])
                self.assertEqual(cli.preemption_status()["data"]["enabled"], True)

                sub_res = _call_stdio(
                    "preemption_submit_borrow",
                    {"name": "stdio-borrow", "command": "echo ok", "node": "node-flagship", "gpu_index": 3},
                )
                bid = sub_res["data"]["borrowId"]
                for bad_confirm in (False, "true", "false", 1):
                    with self.assertRaises(ToolError):
                        asyncio.run(
                            stdio_unified.call_tool(
                                "preemption_cancel_borrow",
                                {"borrow_id": bid, "confirm": bad_confirm},
                            )
                        )
                can_res = _call_stdio("preemption_cancel_borrow", {"borrow_id": bid, "node": "node-flagship", "confirm": True})
                self.assertEqual(can_res["data"]["state"], "CANCELLED")

                # 3. SCNet HPC + efile round-trip via HubClient & stdio MCP
                q_res = _call_stdio("scnet_hpc_queues", {})
                self.assertTrue(q_res.get("configured"))
                self.assertTrue(len(q_res.get("queues") or []) > 0)
                self.assertIn("clusters", q_res)
                cid = q_res["clusterId"]

                jobs_res = _call_stdio("scnet_hpc_jobs", {"clusterId": cid, "limit": 10})
                self.assertTrue(jobs_res.get("configured"))
                self.assertIn("jobs", jobs_res)

                ls_res = _call_stdio("scnet_efile_ls", {"clusterId": cid})
                self.assertTrue(ls_res.get("configured"))
                self.assertIn("entries", ls_res)

                hpc_sub = _call_stdio(
                    "scnet_hpc_submit",
                    {
                        "clusterId": cid,
                        "queue": q_res["queues"][0]["name"],
                        "cmd": "echo hello_dcu",
                        "workDir": "/public/home/rexp_demo",
                        "jobName": "stdio-hpc-test",
                        "ppn": 16,
                        "dcu": 1,
                    },
                )
                self.assertTrue(hpc_sub.get("ok"))
                hpc_jid = str(hpc_sub["jobId"])

                for bad_confirm in (False, "true", "false", 1):
                    with self.assertRaises(ToolError):
                        asyncio.run(
                            stdio_unified.call_tool(
                                "scnet_hpc_cancel",
                                {"clusterId": cid, "jobId": hpc_jid, "confirm": bad_confirm},
                            )
                        )
                with self.assertRaises(HubClientError) as err_no_conf:
                    cli.scnet_hpc_cancel(cid, hpc_jid, confirm=False)
                self.assertEqual(err_no_conf.exception.status, 400)
                hpc_can = _call_stdio("scnet_hpc_cancel", {"clusterId": cid, "jobId": hpc_jid, "confirm": True})
                self.assertTrue(hpc_can.get("ok"))

                # 4. Cloud-to-Slurm attachments, attach & confirm-gated detach via HubClient & stdio MCP
                atts0 = cli.cloud_slurm_attachments()
                self.assertTrue(atts0.get("enabled"))
                insts = cli.cloud_instances()["instances"]
                running_inst = next(i for i in insts if str(i.get("status") or "").lower() == "running")
                c_prov = running_inst["provider"]
                c_id = running_inst["id"]

                att_res = _call_stdio(
                    "cloud_slurm_attach",
                    {"provider": c_prov, "instance_id": c_id, "node_name": "cloud-stdio-1"},
                )
                self.assertTrue(att_res.get("ok"))
                atts1 = cli.cloud_slurm_attachments()
                self.assertTrue(any(a["instanceId"] == c_id for a in atts1["attachments"]))

                for bad_confirm in (False, "true", "false", 1):
                    with self.assertRaises(ToolError):
                        asyncio.run(
                            stdio_unified.call_tool(
                                "cloud_slurm_detach",
                                {"provider": c_prov, "instance_id": c_id, "confirm": bad_confirm},
                            )
                        )
                with self.assertRaises(HubClientError) as err_det_no_conf:
                    cli.cloud_slurm_detach(c_prov, c_id, confirm=False)
                self.assertEqual(err_det_no_conf.exception.status, 400)

                det_res = _call_stdio(
                    "cloud_slurm_detach",
                    {"provider": c_prov, "instance_id": c_id, "confirm": True},
                )
                self.assertTrue(det_res.get("ok"))

                # 5. Milestone 4 new MCP tools & extensions live round-trip via stdio MCP & HubClient
                rsv_set = _call_stdio(
                    "slurm_reserve_node",
                    {"node": "node-flagship", "project": "proj-m4-mcp", "note": "mcp parity test"},
                )
                self.assertTrue(rsv_set.get("ok"), rsv_set)
                self.assertEqual(rsv_set["reservation"]["project"], "proj-m4-mcp")
                rsv_list = cli.slurm_list_reservations()
                self.assertTrue(
                    any(r.get("node") == "node-flagship" and r.get("project") == "proj-m4-mcp" for r in (rsv_list.get("reservations") or []))
                )

                # Safe slurm_reserve_node semantics across HTTP /mcp, ASGI FastMCP, and Stdio MCP:
                # missing/blank project (with release=False) and release=True with project/note MUST be rejected
                # and MUST NEVER silently delete the active reservation!
                for bad_rsv_args in (
                    {"node": "node-flagship"},
                    {"node": "node-flagship", "release": False},
                    {"node": "node-flagship", "project": "proj-m4-mcp", "release": True},
                    {"node": "node-flagship", "note": "contradictory", "release": True},
                ):
                    st_br, _, doc_br = _http_json(
                        port,
                        "POST",
                        "/mcp",
                        body={
                            "jsonrpc": "2.0",
                            "id": 210,
                            "method": "tools/call",
                            "params": {"name": "slurm_reserve_node", "arguments": bad_rsv_args},
                        },
                    )
                    self.assertEqual(st_br, 200, doc_br)
                    self.assertTrue(doc_br["result"]["isError"], f"HTTP slurm_reserve_node({bad_rsv_args}) must fail")
                    self.assertIn("INVALID_PARAMS", doc_br["result"]["content"][0]["text"])
                    with self.assertRaises(ToolError):
                        asyncio.run(stdio_unified.call_tool("slurm_reserve_node", bad_rsv_args))

                # Empty/whitespace project rejected via JSON-RPC -32602 on HTTP /mcp and ToolError on Stdio
                for empty_proj in ("", "   "):
                    st_ep, _, doc_ep = _http_json(
                        port,
                        "POST",
                        "/mcp",
                        body={
                            "jsonrpc": "2.0",
                            "id": 211,
                            "method": "tools/call",
                            "params": {
                                "name": "slurm_reserve_node",
                                "arguments": {"node": "node-flagship", "project": empty_proj},
                            },
                        },
                    )
                    self.assertEqual(st_ep, 200, doc_ep)
                    self.assertIn("error", doc_ep, f"Expected JSON-RPC -32602 for project={empty_proj!r}")
                    self.assertEqual(doc_ep["error"]["code"], -32602)
                    with self.assertRaises(ToolError):
                        asyncio.run(
                            stdio_unified.call_tool(
                                "slurm_reserve_node",
                                {"node": "node-flagship", "project": empty_proj},
                            )
                        )

                # Confirm existing reservation survived all rejected calls untouched
                rsv_still = cli.slurm_list_reservations()
                self.assertTrue(
                    any(r.get("node") == "node-flagship" and r.get("project") == "proj-m4-mcp" for r in (rsv_still.get("reservations") or [])),
                    f"Active reservation must survive rejected calls: {rsv_still!r}",
                )

                caps_env = _call_stdio("slurm_capabilities", {"include_env": True})
                self.assertTrue(caps_env.get("available"))
                flagship_cap = next(
                    (n for n in (caps_env.get("nodes") or []) if n.get("name") == "node-flagship"),
                    None,
                )
                self.assertIsNotNone(flagship_cap)
                self.assertEqual(flagship_cap.get("reservedProject"), "proj-m4-mcp")
                self.assertIn("envProfile", flagship_cap)

                cand_sub = _call_stdio(
                    "slurm_submit_job",
                    {
                        "name": "m4-cand-pending",
                        "command": "python train.py",
                        "candidate_nodes": ["node-mixed-a"],
                        "gpu_count": 1,
                        "project": "proj-m4-mcp",
                    },
                )
                self.assertTrue(cand_sub.get("ok") or cand_sub.get("jobId"), cand_sub)
                cand_jid = str(cand_sub["jobId"])

                upd_res = _call_stdio(
                    "slurm_update_job",
                    {"job_id": cand_jid, "time_limit": "05:00:00"},
                )
                self.assertTrue(upd_res.get("ok"), upd_res)
                self.assertEqual(upd_res.get("jobId"), cand_jid)

                # Cancel own PENDING job without confirm=True, then slurm_wait_jobs returns immediately!
                can_cand = _call_stdio("slurm_cancel_job", {"job_id": cand_jid, "confirm": False})
                self.assertTrue(can_cand.get("ok"), can_cand)

                wait_res = _call_stdio(
                    "slurm_wait_jobs",
                    {"job_ids": [cand_jid], "timeout_seconds": 5.0, "poll_interval_seconds": 0.5, "mode": "all"},
                )
                self.assertTrue(wait_res.get("ok"), wait_res)
                self.assertFalse(wait_res.get("timedOut"))
                self.assertEqual(wait_res.get("remaining"), [])

                rsv_rel = _call_stdio(
                    "slurm_reserve_node",
                    {"node": "node-flagship", "release": True},
                )
                self.assertTrue(rsv_rel.get("ok"), rsv_rel)
                self.assertTrue(rsv_rel.get("released"))
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)

    def test_mcp_slurm_cancel_own_pending_without_confirm_and_safety_guard(self) -> None:
        """Feature #2a: own PENDING jobs cancel directly without confirm=True; RUNNING, unknown, or others' PENDING jobs still require confirm=True."""
        import asyncio
        import yaml
        from mcp.server.fastmcp.exceptions import ToolError
        from rexp.hub.mcp import build_hub_mcp

        def _mcp_call(port: int, name: str, arguments: dict, *, headers: dict | None = None, req_id: int = 1) -> tuple[int, dict]:
            st, _, doc = _http_json(
                port,
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                },
                headers=headers,
            )
            return st, doc

        # Part 1: Open local-admin mode (`strategy == "none"`) across HTTP /mcp and stdio mcp.py
        with tempfile.TemporaryDirectory() as tmp:
            srv = make_hub_server(
                str(Path(tmp) / "hub-pending-none"),
                "127.0.0.1",
                0,
                mock_mode=True,
                monitoring_mode="always",
                sqlite_path=":memory:",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # (a) Submit a job that queues as PENDING (node-mixed-a has 0 free GPUs in MockSlurm)
                st, sub_pend = _mcp_call(
                    port,
                    "slurm_submit_job",
                    {
                        "name": "own-pending-http",
                        "command": "python train.py",
                        "nodelist": ["node-mixed-a"],
                        "gpu_count": 1,
                    },
                    req_id=1,
                )
                self.assertEqual(st, 200, sub_pend)
                self.assertFalse(sub_pend["result"]["isError"], sub_pend)
                pend_payload = json.loads(sub_pend["result"]["content"][0]["text"])
                self.assertEqual(pend_payload.get("state"), "queued")
                own_pending_id = str(pend_payload["jobId"])

                # Own PENDING job cancels via MCP without confirm=True!
                st, can_own_pend = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": own_pending_id, "confirm": False},
                    req_id=2,
                )
                self.assertEqual(st, 200, can_own_pend)
                self.assertFalse(can_own_pend["result"]["isError"], can_own_pend)
                self.assertTrue(json.loads(can_own_pend["result"]["content"][0]["text"]).get("ok"))

                # (b) Submit own RUNNING job (CPU job starts immediately) -> confirm=False MUST still fail!
                st, sub_run = _mcp_call(
                    port,
                    "slurm_submit_job",
                    {"name": "own-running-http", "command": "sleep 60", "gpu_count": 0},
                    req_id=3,
                )
                self.assertEqual(st, 200, sub_run)
                run_payload = json.loads(sub_run["result"]["content"][0]["text"])
                self.assertEqual(run_payload.get("state"), "running")
                own_running_id = str(run_payload["jobId"])

                st, can_own_run = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": own_running_id, "confirm": False},
                    req_id=4,
                )
                self.assertEqual(st, 200, can_own_run)
                self.assertTrue(can_own_run["result"]["isError"])
                self.assertIn("CONFIRMATION_REQUIRED", can_own_run["result"]["content"][0]["text"])

                # (c) Pre-seeded RUNNING job 101, other user's PENDING job 103 (carol), and unknown job 99999 -> ALL require confirm=True!
                for protected_id in ("101", "103", "99999"):
                    st, can_prot = _mcp_call(
                        port,
                        "slurm_cancel_job",
                        {"job_id": protected_id, "confirm": False},
                        req_id=5,
                    )
                    self.assertEqual(st, 200, can_prot)
                    self.assertTrue(can_prot["result"]["isError"], f"Expected CONFIRMATION_REQUIRED for job {protected_id}")
                    self.assertIn("CONFIRMATION_REQUIRED", can_prot["result"]["content"][0]["text"])

                # (d) Stdio MCP also allows cancelling own PENDING job without confirm=True and blocks others' PENDING / RUNNING
                stdio_mcp = build_hub_mcp(base_url=f"http://127.0.0.1:{port}", include_legacy=False)
                st, sub_pend2 = _mcp_call(
                    port,
                    "slurm_submit_job",
                    {
                        "name": "own-pending-stdio",
                        "command": "python train.py",
                        "nodelist": ["node-mixed-a"],
                        "gpu_count": 1,
                    },
                    req_id=6,
                )
                pend2_id = str(json.loads(sub_pend2["result"]["content"][0]["text"])["jobId"])
                stdio_can = asyncio.run(stdio_mcp.call_tool("slurm_cancel_job", {"job_id": pend2_id, "confirm": False}))
                stdio_out = stdio_can[1] if isinstance(stdio_can, tuple) and len(stdio_can) == 2 and isinstance(stdio_can[1], dict) else json.loads((stdio_can[0] if isinstance(stdio_can, tuple) else stdio_can)[0].text)
                self.assertTrue(stdio_out.get("ok"), stdio_out)
                for blocked_id in ("101", "103"):
                    with self.assertRaises(ToolError):
                        asyncio.run(stdio_mcp.call_tool("slurm_cancel_job", {"job_id": blocked_id, "confirm": False}))
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)

        # Part 2: Forward-Auth multi-user mode (alice owns PENDING job; bob & admin CANNOT cancel it without confirm=True)
        with tempfile.TemporaryDirectory() as tmp:
            plugins_yaml = Path(tmp) / "plugins-fa.yaml"
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustProxyHeaders": True,
                                    "trustedProxies": ["127.0.0.1"],
                                    "adminGroups": ["admin"],
                                    "writerGroups": ["researcher"],
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            srv = make_hub_server(
                str(Path(tmp) / "hub-pending-fa"),
                "127.0.0.1",
                0,
                mock_mode=True,
                plugins_config_path=plugins_yaml,
                sqlite_path=":memory:",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                alice_h = {"X-Auth-Request-User": "alice", "X-Auth-Request-Groups": "researcher"}
                bob_h = {"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "researcher"}
                admin_h = {"X-Auth-Request-User": "labadmin", "X-Auth-Request-Groups": "admin"}

                # Alice submits a PENDING job
                st, sub_a = _mcp_call(
                    port,
                    "slurm_submit_job",
                    {
                        "name": "alice-pending",
                        "command": "python run.py",
                        "nodelist": ["node-mixed-a"],
                        "gpu_count": 1,
                    },
                    headers=alice_h,
                    req_id=10,
                )
                self.assertEqual(st, 200, sub_a)
                self.assertFalse(sub_a["result"]["isError"], sub_a)
                alice_pend_id = str(json.loads(sub_a["result"]["content"][0]["text"])["jobId"])

                # Bob (non-owner researcher) is FORBIDDEN (403); Admin CANNOT cancel Alice's PENDING job without confirm=True (409 CONFIRMATION_REQUIRED)
                st, res_bob = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": alice_pend_id, "confirm": False},
                    headers=bob_h,
                    req_id=11,
                )
                self.assertEqual(st, 200, res_bob)
                self.assertTrue(res_bob["result"]["isError"], "bob must be denied cancelling alice's PENDING job")
                self.assertIn("FORBIDDEN", res_bob["result"]["content"][0]["text"])

                st, res_admin = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": alice_pend_id, "confirm": False},
                    headers=admin_h,
                    req_id=11,
                )
                self.assertEqual(st, 200, res_admin)
                self.assertTrue(res_admin["result"]["isError"], "admin must require confirm=True for alice's PENDING job")
                self.assertIn("CONFIRMATION_REQUIRED", res_admin["result"]["content"][0]["text"])

                # Alice CANNOT cancel carol's PENDING job 103 (403 FORBIDDEN)
                st, res_carol = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": "103", "confirm": False},
                    headers=alice_h,
                    req_id=12,
                )
                self.assertEqual(st, 200, res_carol)
                self.assertTrue(res_carol["result"]["isError"])
                self.assertIn("FORBIDDEN", res_carol["result"]["content"][0]["text"])

                # Alice CAN cancel her own PENDING job without confirm=True!
                st, res_self = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": alice_pend_id, "confirm": False},
                    headers=alice_h,
                    req_id=13,
                )
                self.assertEqual(st, 200, res_self)
                self.assertFalse(res_self["result"]["isError"], res_self)
                self.assertTrue(json.loads(res_self["result"]["content"][0]["text"]).get("ok"))

                # Alice submits her own RUNNING job -> confirm=False MUST fail with CONFIRMATION_REQUIRED, confirm=True succeeds
                st, sub_run_a = _mcp_call(
                    port,
                    "slurm_submit_job",
                    {"name": "alice-running", "command": "sleep 60", "gpu_count": 0},
                    headers=alice_h,
                    req_id=14,
                )
                alice_run_id = str(json.loads(sub_run_a["result"]["content"][0]["text"])["jobId"])
                st, run_no = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": alice_run_id, "confirm": False},
                    headers=alice_h,
                    req_id=15,
                )
                self.assertTrue(run_no["result"]["isError"])
                self.assertIn("CONFIRMATION_REQUIRED", run_no["result"]["content"][0]["text"])
                st, run_yes = _mcp_call(
                    port,
                    "slurm_cancel_job",
                    {"job_id": alice_run_id, "confirm": True},
                    headers=alice_h,
                    req_id=16,
                )
                self.assertFalse(run_yes["result"]["isError"], run_yes)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)

        # Part 3: Verify ASGI FastMCP `/mcp` also cancels own PENDING without confirm=True and blocks others' PENDING / RUNNING
        try:
            from fastapi.testclient import TestClient
            from rexp.hub.asgi import create_hub_asgi_app
        except ImportError:
            return

        app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
        mcp_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        with TestClient(app) as client:
            r_sub = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "asgi-own-pending",
                            "command": "python train.py",
                            "nodelist": ["node-mixed-a"],
                            "gpu_count": 1,
                        },
                    },
                },
                headers=mcp_headers,
            )
            self.assertEqual(r_sub.status_code, 200, r_sub.text)
            asgi_pend_id = str(json.loads(r_sub.json()["result"]["content"][0]["text"])["jobId"])

            r_ok = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 22,
                    "method": "tools/call",
                    "params": {"name": "slurm_cancel_job", "arguments": {"job_id": asgi_pend_id, "confirm": False}},
                },
                headers=mcp_headers,
            )
            self.assertEqual(r_ok.status_code, 200, r_ok.text)
            self.assertFalse(r_ok.json()["result"]["isError"], r_ok.json())

            r_block = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 23,
                    "method": "tools/call",
                    "params": {"name": "slurm_cancel_job", "arguments": {"job_id": "103", "confirm": False}},
                },
                headers=mcp_headers,
            )
            self.assertEqual(r_block.status_code, 200, r_block.text)
            self.assertTrue(r_block.json()["result"]["isError"], r_block.json())
            self.assertIn("CONFIRMATION_REQUIRED", r_block.json()["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
