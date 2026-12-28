"""100% Real Gray-Box Tests: Trigger ONLY via external HTTP/MCP/SSE; assert directly on SQLite, YAML, OS PIDs & Slurm state."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import yaml

from rexp.hub.http_api import make_hub_server


_SLURM_SHIM_CODE = r"""
import json, os, pathlib, subprocess, sys, time

STATE_FILE = pathlib.Path(os.environ["REXP_TEST_SLURM_STATE"])
LOG_DIR = pathlib.Path(os.environ["REXP_TEST_LOG_DIR"])
LOG_DIR.mkdir(parents=True, exist_ok=True)

def load_state():
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    now = int(time.time())
    return {
        "next_id": 700,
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
                    {"tres_name": "gres/gpu:v100_faulty", "index": 0, "reason": "hardware_fault:dead_v100", "uuid": "GPU-MIXED-FAULT-0"}
                ],
                "boot_time": {"set": True, "infinite": False, "number": now - 3600},
                "slurmd_start_time": {"set": True, "infinite": False, "number": now - 3500},
                "version": "26.11.1",
            }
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
        print(json.dumps({"meta": {"slurm": {"release": "26.11.1", "cluster": "graybox"}, "plugin": {"data_parser": "data_parser/v0.0.46"}}, "nodes": st["nodes"], "errors": []}))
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
    pathlib.Path(out_path).write_text(f"graybox job {jid} output: {wrap}\n", encoding="utf-8")
    now = int(time.time())
    st["history"].append({
        "job_id": jid, "name": name, "user": "tester", "partition": "zone-a",
        "state": {"current": ["COMPLETED"], "reason": "None"},
        "nodes": "node-mixed-a", "required": {"CPUs": 1},
        "time": {"submission": now, "start": now, "end": now + 1, "elapsed": 1},
        "tres": {"allocated": [], "requested": []}, "stdout": out_path,
        "comment": {"job": comment}, "exit_code": {"return_code": {"set": True, "number": 0}},
        "submit_line": " ".join(["sbatch", *args]),
        "env_secret_received": os.environ.get("HF_TOKEN") == "sk-graybox-secret-999",
        "env_comma_received": os.environ.get("NCCL_IB_HCA") == "mlx5_0,mlx5_1",
        "hub_autodl_token_leaked": "AUTODL_WEB_TOKEN" in os.environ,
    })
    save_state(st)
    print(str(jid))
    sys.exit(0)

if cmd == "scancel":
    for jid in args:
        st["jobs"] = [j for j in st["jobs"] if str(j["job_id"]) != str(jid)]
    save_state(st)
    sys.exit(0)
"""


def _install_slurm_wrappers(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "_slurm_shim.py"
    shim.write_text(_SLURM_SHIM_CODE, encoding="utf-8")
    for name in ("scontrol", "squeue", "sbatch", "scancel", "sacct"):
        if os.name == "nt":
            wrapper = bin_dir / f"{name}.cmd"
            wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{shim}" {name} %*\r\n', encoding="ascii")
        else:
            wrapper = bin_dir / name
            wrapper.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{shim}" {name} "$@"\n', encoding="utf-8")
            wrapper.chmod(0o755)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, timeout=5, shell=False,
        )
        return str(pid) in (res.stdout or "")
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _http_json(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        hdrs = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        return resp.status, data
    finally:
        conn.close()


class TestGrayBoxStateAndOS(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.bin_dir = self.root / "bin"
        self.log_dir = self.root / "slurm_logs"
        self.log_dir.mkdir()
        self.state_file = self.root / "slurm_state.json"
        _install_slurm_wrappers(self.bin_dir)

        self._orig_env = {
            "PATH": os.environ.get("PATH", ""),
            "REXP_TEST_SLURM_STATE": os.environ.get("REXP_TEST_SLURM_STATE"),
            "REXP_TEST_LOG_DIR": os.environ.get("REXP_TEST_LOG_DIR"),
            "REXP_SLURM_LOG_DIR": os.environ.get("REXP_SLURM_LOG_DIR"),
        }
        os.environ["PATH"] = str(self.bin_dir) + os.pathsep + self._orig_env["PATH"]
        os.environ["REXP_TEST_SLURM_STATE"] = str(self.state_file)
        os.environ["REXP_TEST_LOG_DIR"] = str(self.log_dir)
        os.environ["REXP_SLURM_LOG_DIR"] = str(self.log_dir)

        self.plugins_yaml = self.root / "plugins.yaml"
        self.plugins_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "monitoring": {"mode": "on-demand", "standbyGraceSeconds": 0.4},
                    "plugins": {
                        "schedulers": {"slurm": {"enabled": True, "logDir": self.log_dir.as_posix()}},
                        "providers": {
                            "static-ssh": {
                                "enabled": True,
                                "hosts": [
                                    {
                                        "id": "node-mixed-a",
                                        "name": "node-mixed-a",
                                        "slurmNode": "node-mixed-a",
                                        "alias": "mixed-a-ssh",
                                        "keyFile": "/home/tester/.ssh/id_ed25519",
                                        "configFile": "/home/tester/.ssh/config",
                                        "os": "linux",
                                        "accelerator": "nvidia",
                                        "excludedGpus": [0],
                                        "excludedGpuReasons": {"0": "hardware_fault"},
                                    },
                                    {
                                        "id": "local-os-node",
                                        "name": "Local OS Collector",
                                        "local": True,
                                        "os": "windows" if os.name == "nt" else "linux",
                                        "accelerator": "none",
                                        "noGpu": True,
                                    },
                                ],
                            }
                        },
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        self.hub_dir = self.root / "hub"
        self.telemetry_db = self.hub_dir / "telemetry.db"
        self.server = make_hub_server(
            str(self.hub_dir),
            "127.0.0.1",
            0,
            plugins_config_path=self.plugins_yaml,
            monitoring_mode="on-demand",
            standby_grace_s=0.4,
            sse_coalesce_ms=80,
            sse_heartbeat_ms=500,
        )
        self.port = self.server.server_port
        self._srv_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._srv_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._srv_thread.join(timeout=3.0)
        os.environ["PATH"] = self._orig_env["PATH"]
        for k in ("REXP_TEST_SLURM_STATE", "REXP_TEST_LOG_DIR", "REXP_SLURM_LOG_DIR"):
            if self._orig_env[k] is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = self._orig_env[k]
        self._td.cleanup()

    def test_1_submit_secret_redaction_and_job_meta_sqlite(self) -> None:
        secret = "sk-graybox-secret-999"
        # Connect an SSE listener concurrently to verify secret never leaks over SSE frames either
        sse_frames: list[bytes] = []
        sse_stop = threading.Event()

        def _read_sse() -> None:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4.0)
            r = None
            try:
                c.request("GET", "/api/stream")
                r = c.getresponse()
                while not sse_stop.is_set():
                    line = r.fp.readline()
                    if not line:
                        break
                    sse_frames.append(line)
                    if len(sse_frames) > 40:
                        break
            except Exception:
                pass
            finally:
                if r is not None:
                    try:
                        r.close()
                    except Exception:
                        pass
                c.close()

        t_sse = threading.Thread(target=_read_sse, daemon=True)
        t_sse.start()
        time.sleep(0.2)

        orig_autodl_tok = os.environ.get("AUTODL_WEB_TOKEN")
        os.environ["AUTODL_WEB_TOKEN"] = "hub-secret-must-not-leak"
        try:
            st, res = _http_json(
                self.port,
                "POST",
                "/api/plugins/jobs/submit",
                {
                    "name": "secret-check",
                    "command": "echo safe-output",
                    "extraEnv": {"HF_TOKEN": secret, "WANDB_MODE": "offline", "NCCL_IB_HCA": "mlx5_0,mlx5_1"},
                },
            )
        finally:
            if orig_autodl_tok is None:
                os.environ.pop("AUTODL_WEB_TOKEN", None)
            else:
                os.environ["AUTODL_WEB_TOKEN"] = orig_autodl_tok
        self.assertEqual(st, 200, res)
        # P1-1: Secret MUST NEVER appear in HTTP submit response, argv, submit_line, SQLite, or SSE!
        self.assertNotIn(secret, json.dumps(res), "Secret leaked in HTTP submit response!")
        details = res.get("details") or {}
        self.assertIn("--export=ALL,HF_TOKEN,NCCL_IB_HCA,WANDB_MODE", details.get("argv") or [])
        self.assertNotIn("extraEnv", details.get("spec") or {})
        self.assertEqual((details.get("spec") or {}).get("extraEnvKeys"), ["HF_TOKEN", "NCCL_IB_HCA", "WANDB_MODE"])
        job_id = str(res["jobId"])
        time.sleep(0.3)
        sse_stop.set()
        t_sse.join(timeout=2.0)

        # Verify sbatch subprocess received explicit extraEnv via OS env, NOT argv/submit_line,
        # AND Hub process secret AUTODL_WEB_TOKEN was stripped before launching sbatch!
        slurm_disk_text = self.state_file.read_text(encoding="utf-8")
        self.assertNotIn(secret, slurm_disk_text, "Secret leaked into sbatch argv/submit_line!")
        self.assertNotIn("hub-secret-must-not-leak", slurm_disk_text, "Hub secret leaked into sbatch state!")
        slurm_disk = json.loads(slurm_disk_text)
        self.assertTrue(slurm_disk["history"][-1].get("env_secret_received"))
        self.assertTrue(slurm_disk["history"][-1].get("env_comma_received"))
        self.assertFalse(slurm_disk["history"][-1].get("hub_autodl_token_leaked"))

        # Direct SQLite gray-box inspection
        conn = sqlite3.connect(str(self.telemetry_db))
        try:
            row = conn.execute("SELECT stdout, job_kind FROM job_meta WHERE job_id = ?", (job_id,)).fetchone()
            self.assertIsNotNone(row, "job_meta row must be persisted on disk")
            assert row is not None
            self.assertIn(f"rexp-slurm-{job_id}.out", row[0])
            self.assertEqual(row[1], "command")

            for table in ("events", "job_meta", "plugin_kv"):
                dump = json.dumps(conn.execute(f"SELECT * FROM {table}").fetchall())
                self.assertNotIn(secret, dump, f"Secret leaked into SQLite table {table}!")
        finally:
            conn.close()

        joined_sse = b"".join(sse_frames).decode("utf-8", errors="replace")
        self.assertNotIn(secret, joined_sse, "Secret leaked into SSE frames!")

    def test_2_nodes_admin_persistence_unmanaged_fields_0600_and_reload(self) -> None:
        # Update host `node-mixed-a` through external HTTP API (omitting keyFile/configFile)
        st, saved = _http_json(
            self.port,
            "POST",
            "/api/plugins/nodes-admin/hosts",
            {
                "id": "node-mixed-a",
                "name": "mixed-a-updated",
                "alias": "mixed-a-ssh",
                "slurmNode": "node-mixed-a",
                "excludedGpus": [0],
                "excludedGpuReasons": {"0": "hardware_fault"},
            },
        )
        self.assertEqual(st, 200, saved)
        self.assertTrue(saved.get("persisted"))

        # Update excluded GPUs through external exclude-gpu endpoint
        st2, excl = _http_json(
            self.port,
            "POST",
            "/api/plugins/nodes-admin/nodes/node-mixed-a/exclude-gpu",
            {"excludedGpus": [0], "reasons": {"0": "v100_nvml_dead"}},
        )
        self.assertEqual(st2, 200, excl)

        # Trigger external reload
        st3, rel = _http_json(self.port, "POST", "/api/plugins/reload", {})
        self.assertEqual(st3, 200, rel)

        # Gray-box inspection of on-disk YAML file & permissions
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.plugins_yaml.stat().st_mode), 0o600)
        on_disk = yaml.safe_load(self.plugins_yaml.read_text(encoding="utf-8"))
        self.assertFalse(on_disk["plugins"]["providers"]["mock"]["enabled"])
        hosts = on_disk["plugins"]["providers"]["static-ssh"]["hosts"]
        mixed_disk = next(h for h in hosts if h["id"] == "node-mixed-a")
        self.assertEqual(mixed_disk["keyFile"], "/home/tester/.ssh/id_ed25519")
        self.assertEqual(mixed_disk["configFile"], "/home/tester/.ssh/config")
        self.assertEqual(mixed_disk["excludedGpus"], [0])
        self.assertEqual(mixed_disk["excludedGpuReasons"]["0"], "v100_nvml_dead")

    def test_3_sse_connect_spawns_os_collector_and_standby_reaps_all_pids(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        resp = None
        try:
            conn.request("GET", "/api/stream")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            # Wait until the persistent local OS collector child PID (powershell/sh) is alive in OS
            local_pids: list[int] = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.server._hub_kernel.ssh_runner._lock:
                    local_pids = [
                        m.proc.pid
                        for m in self.server._hub_kernel.ssh_runner._active_procs
                        if not m.reaped
                        and m.proc.poll() is None
                        and "ssh" not in str((m.proc.args[0] if isinstance(m.proc.args, list) else m.proc.args)).lower()
                    ]
                if local_pids:
                    break
                time.sleep(0.1)
            self.assertTrue(local_pids, "Expected live local OS collector child process when SSE viewer connected")
            self.assertTrue(any(_is_pid_alive(pid) for pid in local_pids))
        finally:
            if resp is not None:
                resp.close()
            conn.close()

        # Wait past 0.4s standby grace and verify EVERY collector child PID truly exited!
        deadline2 = time.monotonic() + 6.0
        while time.monotonic() < deadline2:
            if (
                self.server._hub_kernel.sse_hub.client_count == 0
                and self.server._hub_kernel.ssh_runner.active_process_count == 0
                and not any(_is_pid_alive(pid) for pid in local_pids)
            ):
                break
            time.sleep(0.15)
        self.assertEqual(self.server._hub_kernel.sse_hub.client_count, 0)
        self.assertEqual(self.server._hub_kernel.ssh_runner.active_process_count, 0)
        for pid in local_pids:
            self.assertFalse(_is_pid_alive(pid), f"Orphan OS collector PID {pid} survived standby!")

    def test_4_drain_guard_reconcile_protects_fault_0_drains_high_vram_idle_util_1(self) -> None:
        # Seed fresh GPU & process telemetry for node-mixed-a:
        # 1) Light occupancy (2000 MiB / 32760 MiB => 30760 MiB >= 16384 MiB free, 0% util) -> tolerated (no drain).
        # 2) Heavy occupancy (20000 MiB / 32760 MiB => 12760 MiB < 16384 MiB free, 0% util) -> drained!
        now_ms = int(time.time() * 1000)
        store = self.server._hub_kernel.store
        store.set_channel_status("node-mixed-a", "gpu", {"state": "connected", "error": "", "at": now_ms})
        store.update_gpus(
            "node-mixed-a",
            [
                {"index": 1, "uuid": "GPU-MIXED-4080S", "name": "RTX 4080 SUPER", "util": 0, "memUsedMiB": 2000, "memTotalMiB": 32760},
            ],
            now_ms=now_ms,
        )
        store.update_processes("node-mixed-a", [], now_ms=now_ms, pmon_available=True)

        st_light, res_light = _http_json(self.port, "POST", "/api/plugins/jobs/drain-guard/reconcile", {})
        self.assertEqual(st_light, 200, res_light)
        self.assertEqual(res_light["data"]["actionCount"], 0)

        # Now raise VRAM occupancy past the free-VRAM availability threshold (20000 MiB used at 0% util -> drain!)
        store.update_gpus(
            "node-mixed-a",
            [
                {"index": 1, "uuid": "GPU-MIXED-4080S", "name": "RTX 4080 SUPER", "util": 0, "memUsedMiB": 20000, "memTotalMiB": 32760},
            ],
            now_ms=now_ms,
        )
        store.update_processes("node-mixed-a", [], now_ms=now_ms, pmon_available=True)

        st, res = _http_json(self.port, "POST", "/api/plugins/jobs/drain-guard/reconcile", {})
        self.assertEqual(st, 200, res)

        # Direct gray-box inspection of internal Slurm state JSON on disk
        slurm_state = json.loads(self.state_file.read_text(encoding="utf-8"))
        mixed_slurm = next(n for n in slurm_state["nodes"] if n["name"] == "node-mixed-a")
        drained_by_idx = {int(d["index"]): d["reason"] for d in mixed_slurm["drained_tres"]}
        self.assertEqual(drained_by_idx.get(0), "hardware_fault:dead_v100")  # idx 0 UNTOUCHED
        self.assertIn(1, drained_by_idx, f"Slurm idx 1 should be drained (OR semantics on 20000MiB/0%util): {drained_by_idx}")
        self.assertTrue(drained_by_idx[1].startswith("external_process:"))

        # Rollup + SQLite integrity check
        store.persist_rollup(now_ms=now_ms)
        conn = sqlite3.connect(str(self.telemetry_db))
        try:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertGreaterEqual(conn.execute("SELECT COUNT(*) FROM rollup_1m").fetchone()[0], 1)
        finally:
            conn.close()

    def test_5_concurrent_sse_reload_and_me_burst_no_deadlock_and_sqlite_integrity(self) -> None:
        base_threads = threading.active_count()
        errors: list[str] = []

        def _sse_worker() -> None:
            for _ in range(4):
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4.0)
                r = None
                try:
                    c.request("GET", "/api/stream")
                    r = c.getresponse()
                    if r.status != 200:
                        errors.append(f"sse:{r.status}")
                    r.fp.readline()
                except Exception as exc:
                    errors.append(f"sse_exc:{exc}")
                finally:
                    if r is not None:
                        try:
                            r.close()
                        except Exception:
                            pass
                    c.close()

        def _api_worker() -> None:
            for _ in range(10):
                try:
                    st, _ = _http_json(self.port, "GET", "/api/me")
                    if st != 200:
                        errors.append(f"me:{st}")
                except Exception as exc:
                    errors.append(f"me_exc:{exc}")

        def _reload_worker() -> None:
            for _ in range(3):
                try:
                    st, _ = _http_json(self.port, "POST", "/api/plugins/reload", {})
                    if st != 200:
                        errors.append(f"reload:{st}")
                except Exception as exc:
                    errors.append(f"reload_exc:{exc}")

        workers = [
            threading.Thread(target=_sse_worker),
            threading.Thread(target=_sse_worker),
            threading.Thread(target=_api_worker),
            threading.Thread(target=_reload_worker),
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15.0)
            self.assertFalse(w.is_alive(), "Deadlock under concurrent SSE + reload + /api/me burst!")
        self.assertEqual(errors, [])

        time.sleep(0.8)
        self.assertLess(threading.active_count(), base_threads + 20)
        conn = sqlite3.connect(str(self.telemetry_db))
        try:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
