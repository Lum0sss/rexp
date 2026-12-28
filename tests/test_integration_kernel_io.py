"""100% Real Integration Tests for Kernel I/O: SQLite, OS Subprocesses, YAML, SSE, OnDemand & PluginHost."""
from __future__ import annotations

import errno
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

from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.host import OnDemandController, PluginHost, Router
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.sse import SseHub, format_sse_frame
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.auth import ForwardAuthPlugin, NoneAuthPlugin


class TestRealSqliteTelemetryStore(unittest.TestCase):
    def test_concurrent_sqlite_rollup_job_meta_pruning_and_shielded_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "telemetry.db"
            bus = EventBus()
            store = TelemetryStore(sqlite_path=db_path, event_bus=bus, retention_days=1, stall_threshold_ms=500)
            try:
                store.upsert_node({
                    "id": "node-mixed-a",
                    "provider": "static-ssh",
                    "name": "node-mixed-a",
                    "slurmNode": "node-mixed-a",
                    "features": ["zone-a", "custom-base"],
                    "excludedGpus": [0],
                    "excludedGpuReasons": {"0": "hardware_fault"},
                })
                now_ms = int(time.time() * 1000)
                # Update ONLY GPU 1 (GPU 0 absent) -> store MUST synthesize shielded GPU 0 placeholder.
                # Use 20480 MiB / 32760 MiB (12280 MiB < 16384 MiB free) at 0% util so it triggers stalled detection.
                store.update_gpus("node-mixed-a", [
                    {"index": 1, "uuid": "GPU-4080S", "name": "RTX 4080 SUPER", "util": 0, "memUsedMiB": 20480, "memTotalMiB": 32760, "tempC": 55, "powerW": 80},
                ], now_ms=now_ms - 1000)
                store.update_processes("node-mixed-a", [
                    {"gpuUuid": "", "pid": 999, "name": "ghost", "user": "nobody", "usedMiB": 100},  # empty UUID MUST be skipped
                    {"gpuUuid": "GPU-4080S", "pid": 1234, "name": "python", "user": "alice", "usedMiB": 20480},
                ], now_ms=now_ms)
                store.update_slurm_node_state("node-mixed-a", features=["bf16", "fp8"], gpus_total=2, drained_gpus=[
                    {"index": 1, "uuid": "GPU-OTHER-UUID", "reason": "external_process:wrong"}  # mismatched UUID MUST NOT attach!
                ])

                snap = store.build_snapshot(now_ms=now_ms)
                node = snap["nodes"][0]
                self.assertEqual([g["index"] for g in node["gpus"]], [0, 1])
                self.assertTrue(node["gpus"][0]["excluded"])
                self.assertEqual(node["gpus"][0]["excludedReason"], "hardware_fault")
                self.assertFalse(node["gpus"][1]["drained"])  # mismatched UUID rejected!
                self.assertEqual(node["gpus"][1]["slurmIndex"], 1)  # slurm_total_gpus=2 -> identity {1: 1}!
                self.assertTrue(node["gpus"][1]["stalled"])
                self.assertEqual(node["gpuUpdatedAt"], now_ms - 1000)
                self.assertEqual(node["processesUpdatedAt"], now_ms)
                self.assertEqual(snap["summary"]["excludedGpus"], 1)
                self.assertEqual(snap["summary"]["totalGpus"], 1)

                # Deep copy isolation: mutating snapshot MUST NOT mutate store internals
                node["gpus"][1]["processes"].append({"pid": 7777})
                snap2 = store.build_snapshot(now_ms=now_ms)
                self.assertEqual(len(snap2["nodes"][0]["gpus"][1]["processes"]), 1)

                # Replaceable slurmFeatures while preserving immutable baseFeatures
                store.update_slurm_node_state("node-mixed-a", features=["bf16"])
                self.assertEqual(store.get_node("node-mixed-a")["features"], ["zone-a", "custom-base", "bf16"])

                # set_node_excluded_gpus prunes stale reasons
                updated = store.set_node_excluded_gpus("node-mixed-a", [], {})
                assert updated is not None
                self.assertEqual(updated["excludedGpuReasons"], {})

                # Job metadata & report persistence under concurrent threads
                errors: list[Exception] = []
                def _writer(tid: int) -> None:
                    try:
                        for i in range(15):
                            jid = f"{tid}{i:02d}"
                            store.save_job_meta(jid, stdout=f"/scratch/rexp-slurm-{jid}.out", node="node-mixed-a", job_kind="command")
                            store.save_job_report(jid, {"progress": float(i), "metrics": {"loss": 1.0 / (i + 1)}})
                            store.record_event(message=f"ev-{jid}", source="test")
                    except Exception as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=_writer, args=(t,)) for t in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])
                self.assertGreaterEqual(store.persist_rollup(now_ms=now_ms), 1)
                meta = store.get_job_meta("105")
                self.assertIsNotNone(meta)
                assert meta is not None
                self.assertEqual(meta["stdout"], "/scratch/rexp-slurm-105.out")
            finally:
                store.close()

            # Verify on-disk SQLite integrity directly
            conn = sqlite3.connect(str(db_path))
            try:
                chk = conn.execute("PRAGMA integrity_check").fetchone()[0]
                self.assertEqual(chk, "ok")
            finally:
                conn.close()


class TestRealSshRunnerSubprocesses(unittest.TestCase):
    def test_exec_timeout_kills_grandchild_and_decodes_output(self) -> None:
        runner = SshRunner()
        py = f'"{sys.executable}"'
        # Spawn a child that prints READY, spawns a sleeping grandchild, and sleeps
        script = (
            "import subprocess, sys, time; "
            "print('PARTIAL_OK', flush=True); "
            f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "time.sleep(30)"
        )
        t0 = time.monotonic()
        res = runner.exec({"local": True}, f'{py} -c "{script}"', timeout_s=0.6)
        elapsed = time.monotonic() - t0
        self.assertFalse(res["ok"])
        self.assertEqual(res["returncode"], -1)
        self.assertIn("timed out", res["stderr"].lower())
        # Must return promptly without hanging 30s on grandchild!
        self.assertLess(elapsed, 4.5)
        self.assertEqual(runner.active_process_count, 0)

    def test_stream_lines_stderr_flood_stop_streams_preserves_exec(self) -> None:
        runner = SshRunner(reconnect_base_s=0.2, reconnect_max_s=0.5)
        lines: list[str] = []
        got_first = threading.Event()

        def _on_line(ln: str) -> None:
            lines.append(ln)
            got_first.set()

        py = f'"{sys.executable}"'
        stream_script = (
            "import sys, time\n"
            "for i in range(100):\n"
            "    print(f'LINE_{i}', flush=True)\n"
            "    print(f'ERR_{i}', file=sys.stderr, flush=True)\n"
            "    time.sleep(0.05)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "emit.py"
            sp.write_text(stream_script, encoding="utf-8")
            handle = runner.stream({"local": True}, f'{py} "{sp}"', on_line=_on_line)
            try:
                self.assertTrue(got_first.wait(timeout=5.0), "Expected real stream output line")
                # Start an independent one-shot exec while calling stop_streams()
                exec_res_box: list[dict] = []
                def _run_exec() -> None:
                    exec_res_box.append(runner.exec({"local": True}, f'{py} -c "import time; time.sleep(0.4); print(\'EXEC_DONE\')"', timeout_s=5.0))
                t_exec = threading.Thread(target=_run_exec)
                t_exec.start()
                time.sleep(0.1)
                runner.stop_streams()
                t_exec.join(timeout=5.0)
                self.assertEqual(len(exec_res_box), 1)
                self.assertTrue(exec_res_box[0]["ok"], f"stop_streams() should NOT kill in-flight exec: {exec_res_box[0]}")
                self.assertIn("EXEC_DONE", exec_res_box[0]["stdout"])
            finally:
                handle.stop()
                runner.stop_all()
        self.assertEqual(runner.active_process_count, 0)

    def test_exec_reaps_child_and_closes_pipes_on_non_timeout_oserror(self) -> None:
        runner = SshRunner()
        py = f'"{sys.executable}"'

        # 1. Real early-exiting child with large stdin_data leaves zero active procs
        res_early = runner.exec(
            {"local": True},
            f'{py} -c "import sys; sys.exit(0)"',
            timeout_s=5.0,
            stdin_data="X" * (256 * 1024),
        )
        self.assertTrue(res_early["ok"], res_early)
        self.assertEqual(runner.active_process_count, 0)

        # 2. Real sleeping OS child whose communicate() raises BrokenPipeError MUST be killed,
        #    reaped promptly (NOT left alive for 30s), have all pipes closed, and clear _active_procs!
        import rexp.hub.kernel.ssh_runner as ssh_runner_mod

        spawned: list[subprocess.Popen] = []
        real_popen = subprocess.Popen

        class _BrokenPipeFaultPopen(real_popen):  # type: ignore[misc,valid-type]
            def __init__(self, args, *rest, **kwargs):
                super().__init__(args, *rest, **kwargs)
                self._inject_epipe = isinstance(args, (list, tuple)) and any(
                    "time.sleep(30)" in str(a) for a in args
                )
                if self._inject_epipe:
                    spawned.append(self)

            def communicate(self, input=None, timeout=None):  # noqa: A002
                if self._inject_epipe:
                    raise BrokenPipeError(errno.EPIPE, "Broken pipe during stdin write")
                return super().communicate(input=input, timeout=timeout)

        orig_popen = ssh_runner_mod.subprocess.Popen
        ssh_runner_mod.subprocess.Popen = _BrokenPipeFaultPopen  # type: ignore[assignment]
        try:
            t0 = time.monotonic()
            res_err = runner.exec(
                {"local": True},
                f'{py} -c "import time; time.sleep(30)"',
                timeout_s=10.0,
                stdin_data="payload",
            )
            elapsed = time.monotonic() - t0
        finally:
            ssh_runner_mod.subprocess.Popen = orig_popen  # type: ignore[assignment]

        self.assertFalse(res_err["ok"])
        self.assertEqual(res_err["returncode"], -1)
        self.assertIn("broken pipe", res_err["stderr"].lower())
        self.assertLess(elapsed, 4.5, "Child process was not terminated promptly on BrokenPipeError")
        self.assertEqual(runner.active_process_count, 0)
        self.assertEqual(len(spawned), 1)
        proc = spawned[0]
        self.assertIsNotNone(proc.poll(), "Child process MUST be reaped after non-timeout OSError")
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                self.assertTrue(stream.closed, "Subprocess pipe FD leaked after non-timeout OSError")


class TestRealRegistrySseAndHost(unittest.TestCase):
    def test_registry_merge_order_atomic_0600_save_never_persists_mock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "plugins.yaml"
            cfg_path.write_text(
                yaml.safe_dump({
                    "schemaVersion": 1,
                    "plugins": {
                        "providers": {"static-ssh": {"enabled": True, "hosts": [{"id": "h1", "local": True}]}},
                        "modules": {"jobs": None},  # null YAML entry coerced safely
                    },
                }),
                encoding="utf-8",
            )
            reg = PluginRegistry(
                config_path=cfg_path,
                inline_overrides={"monitoring": {"mode": "always"}},
                cli_overrides={"plugins": {"providers": {"mock": {"enabled": True}, "static-ssh": {"enabled": False}}}},
            )
            self.assertTrue(reg.is_enabled("providers", "mock"))
            self.assertFalse(reg.is_enabled("providers", "static-ssh"))
            # set_plugin_config + persist MUST NOT persist ephemeral --mock or disable static-ssh on disk!
            reg.set_plugin_config("providers", "static-ssh", {"hosts": [{"id": "h2", "local": True}]}, persist=True)
            on_disk = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertFalse(on_disk["plugins"]["providers"]["mock"]["enabled"])
            self.assertTrue(on_disk["plugins"]["providers"]["static-ssh"]["enabled"])
            self.assertEqual(on_disk["plugins"]["providers"]["static-ssh"]["hosts"][0]["id"], "h2")
            if os.name == "posix":
                mode = stat.S_IMODE(cfg_path.stat().st_mode)
                self.assertEqual(mode, 0o600)

            # Corrupt file on disk -> reload keeps valid in-memory state, refuses save()
            cfg_path.write_text("schemaVersion: 999\n", encoding="utf-8")
            st = reg.reload()
            self.assertFalse(st["valid"])
            with self.assertRaises(RuntimeError):
                reg.save()

    def test_sse_hub_concurrent_deadlock_stress_and_nan_sanitization(self) -> None:
        frame = format_sse_frame("snapshot", {"val": float("nan"), "inf": float("inf"), "ok": 1})
        self.assertIn(b'"val":null', frame)
        self.assertIn(b'"inf":null', frame)

        bus = EventBus()
        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
        runner = SshRunner()
        with tempfile.TemporaryDirectory() as td:
            reg = PluginRegistry(config_path=Path(td) / "nonexistent.yaml")
            reg._explicit_path = False
            reg.load()
            host = PluginHost(registry=reg, event_bus=bus, store=store, ssh_runner=runner, monitoring_mode="on-demand", standby_grace_s=0.05)
            host.register_auth(NoneAuthPlugin())
            host.start_all()
            sse = SseHub(event_bus=bus, store=store, plugin_host=host, coalesce_ms=50, heartbeat_ms=200)
            try:
                errs: list[Exception] = []
                def _churn() -> None:
                    try:
                        for _ in range(15):
                            c = sse.subscribe()
                            alive, first = c.get_frame(timeout=1.0)
                            self.assertTrue(alive and first is not None and b"event: snapshot" in first)
                            alive2, second = c.get_frame(timeout=1.0)
                            self.assertTrue(alive2 and second is not None and b"event: plugins" in second)
                            sse.unsubscribe(c)
                    except Exception as exc:
                        errs.append(exc)

                workers = [threading.Thread(target=_churn) for _ in range(6)]
                for w in workers:
                    w.start()
                for w in workers:
                    w.join(timeout=10.0)
                    self.assertFalse(w.is_alive(), "Deadlock detected in SseHub viewer sync!")
                self.assertEqual(errs, [])
            finally:
                sse.close()
                host.stop_all()
                store.close()

    def test_ondemand_timer_gen_race_and_nonblocking_auth_during_slow_reload(self) -> None:
        events: list[str] = []
        ctrl = OnDemandController(
            mode="on-demand",
            standby_grace_s=0.25,
            on_wake=lambda: events.append("wake"),
            on_standby=lambda: events.append("standby"),
        )
        ctrl.set_viewer_count(1)
        ctrl.set_viewer_count(0)  # arms timer gen 1
        time.sleep(0.03)
        ctrl.set_viewer_count(1)  # cancels timer gen 1
        time.sleep(0.32)          # old timer gen 1 MUST NOT fire standby!
        self.assertTrue(ctrl.monitoring_active)
        self.assertEqual(events, ["wake"])
        ctrl.cancel_timers()

        # Non-blocking authenticate during slow provider reload + dynamic module gating
        class _SlowProvider:
            id = "slow-prov"
            name = "Slow Provider"
            version = "1.0"
            description = "Slow I/O provider"
            capabilities = {}
            def start(self, ctx) -> None:
                pass
            def refresh(self, ctx) -> None:
                time.sleep(0.4)
            def stop(self) -> None:
                pass

        class _ToggleModule:
            id = "toggle-mod"
            name = "Toggle Module"
            version = "1.0"
            description = "Dynamic route module"
            def register_routes(self, router, ctx) -> None:
                router.get("/api/plugins/toggle/ping", lambda _req: {"ok": True})

        bus = EventBus()
        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
        runner = SshRunner()
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "plugins.yaml"
            pfile.write_text("schemaVersion: 1\nplugins:\n  modules:\n    toggle-mod:\n      enabled: true\n", encoding="utf-8")
            reg = PluginRegistry(config_path=pfile)
            host = PluginHost(registry=reg, event_bus=bus, store=store, ssh_runner=runner)
            host.register_auth(NoneAuthPlugin())
            host.register_provider(_SlowProvider(), enabled=True)
            host.register_module(_ToggleModule())
            router = Router()
            host.mount_module_routes(router)
            host.start_all()
            try:
                t_rel = threading.Thread(target=host.reload_provider, args=("slow-prov",))
                t_rel.start()
                time.sleep(0.05)
                t0 = time.monotonic()
                auth_ctx = host.authenticate({}, remote_addr="127.0.0.1")
                auth_ms = (time.monotonic() - t0) * 1000.0
                self.assertIsNotNone(auth_ctx)
                self.assertLess(auth_ms, 120.0, f"authenticate() was blocked by slow provider reload ({auth_ms:.1f}ms)")
                t_rel.join(timeout=5.0)

                # Dynamic module disable & re-enable via reload_manifest
                self.assertTrue(router.dispatch("GET", "/api/plugins/toggle/ping")[0])
                pfile.write_text("schemaVersion: 1\nplugins:\n  modules:\n    toggle-mod:\n      enabled: false\n", encoding="utf-8")
                host.reload_manifest()
                self.assertFalse(router.dispatch("GET", "/api/plugins/toggle/ping")[0])
                pfile.write_text("schemaVersion: 1\nplugins:\n  modules:\n    toggle-mod:\n      enabled: true\n", encoding="utf-8")
                host.reload_manifest()
                self.assertTrue(router.dispatch("GET", "/api/plugins/toggle/ping")[0])

                # PluginHost.set_enabled("auth", ..., False) immediately re-resolves active auth and fails closed!
                fa = ForwardAuthPlugin(
                    trust_proxy_headers=True,
                    trusted_proxies=("127.0.0.1",),
                    admin_groups=("admins",),
                )
                host.register_auth(fa, enabled=True)
                pfile.write_text(
                    "schemaVersion: 1\nauth:\n  strategy: forward-auth\nplugins:\n  auth:\n    forward-auth:\n      enabled: true\n",
                    encoding="utf-8",
                )
                host.reload_manifest()
                hdrs_ok = {"x-auth-request-user": "alice", "x-auth-request-groups": "admins"}
                self.assertFalse(host.is_auth_fail_closed)
                self.assertIsNotNone(host.authenticate(hdrs_ok, remote_addr="127.0.0.1"))

                host.set_enabled("auth", "forward-auth", False)
                self.assertTrue(host.is_auth_fail_closed)
                self.assertIsNone(host.authenticate(hdrs_ok, remote_addr="127.0.0.1"))

                host.set_enabled("auth", "forward-auth", True)
                self.assertFalse(host.is_auth_fail_closed)
                self.assertIsNotNone(host.authenticate(hdrs_ok, remote_addr="127.0.0.1"))
            finally:
                host.stop_all()
                store.close()


class TestRealRexpExecSubprocess(unittest.TestCase):
    def test_rexp_exec_end_to_end_real_subprocess(self) -> None:
        import json
        import subprocess
        from rexp.core.paths import Paths
        from rexp.core.state_store import StateStore

        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "platform_root"
            env_base = {
                **os.environ,
                "PLATFORM_ROOT": str(root),
                "REXP_HOME": str(Path(td) / "rexp_home"),
            }
            env_base.pop("SLURM_JOB_GPUS", None)
            env_base.pop("CUDA_VISIBLE_DEVICES", None)

            r_init = subprocess.run(
                [sys.executable, "-m", "rexp", "init", "--root", str(root), "--yes", "--skip-default-env"],
                cwd=repo_root,
                env=env_base,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(r_init.returncode, 0, r_init.stdout + r_init.stderr)

            r_proj = subprocess.run(
                [sys.executable, "-m", "rexp", "project", "create", "execdemo", "--version", "v1"],
                cwd=repo_root,
                env=env_base,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(r_proj.returncode, 0, r_proj.stdout + r_proj.stderr)

            cfg_path = root / "research" / "execdemo" / "v1" / "configs" / "fast.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "experiment": {
                            "name": "exec_smoke",
                            "description": "rexp exec real subprocess test",
                            "type": "demo",
                            "domain": ["demo"],
                            "target": {"node": "auto"},
                            "resources": {"gpu_count": 0, "cpu_cores": 1, "ram_gb": 1, "estimated_minutes": 2},
                            "generation": {"total_samples": 5, "sleep_seconds": 0.01},
                            "total_samples": 5,
                            "checkpoint": {"enabled": True, "interval_samples": 2},
                            "evaluation": ["summarize"],
                            "analysis": [],
                        }
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

            exec_cmd = [
                sys.executable,
                "-m",
                "rexp",
                "exec",
                "execdemo",
                "v1",
                "--config",
                str(cfg_path),
                "--root",
                str(root),
            ]

            # Case 1: SLURM_JOB_GPUS="3" + CUDA_VISIBLE_DEVICES="0" -> physical index [3], uuids None
            env_slurm = {**env_base, "SLURM_JOB_GPUS": "3", "CUDA_VISIBLE_DEVICES": "0"}
            r_exec_1 = subprocess.run(
                exec_cmd,
                cwd=repo_root,
                env=env_slurm,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(r_exec_1.returncode, 0, f"rexp exec (SLURM_JOB_GPUS) failed:\nSTDOUT:\n{r_exec_1.stdout}\nSTDERR:\n{r_exec_1.stderr}")

            # Case 2: CUDA_VISIBLE_DEVICES="GPU-test-0" (no SLURM_JOB_GPUS) -> allocated_gpu_ids None, allocated_device_uuids ["GPU-test-0"]
            env_uuid = {**env_base, "CUDA_VISIBLE_DEVICES": "GPU-test-0"}
            r_exec_2 = subprocess.run(
                exec_cmd,
                cwd=repo_root,
                env=env_uuid,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(r_exec_2.returncode, 0, f"rexp exec (UUID) failed:\nSTDOUT:\n{r_exec_2.stdout}\nSTDERR:\n{r_exec_2.stderr}")

            store = StateStore(Paths(root))
            try:
                runs = store.list_runs(project="execdemo", version="v1")
                self.assertEqual(len(runs), 2)
                by_order = sorted(runs, key=lambda r: int(r.get("queue_order") or 0))
                run_slurm, run_uuid = by_order[0], by_order[1]

                self.assertEqual(run_slurm["status"], "COMPLETED")
                self.assertTrue(run_slurm.get("python_executable"), f"python_executable missing: {run_slurm}")
                self.assertEqual(json.loads(run_slurm["allocated_gpu_ids"]), [3])
                self.assertIsNone(run_slurm.get("allocated_device_uuids"))

                self.assertEqual(run_uuid["status"], "COMPLETED")
                self.assertTrue(run_uuid.get("python_executable"), f"python_executable missing: {run_uuid}")
                self.assertIsNone(run_uuid.get("allocated_gpu_ids"))
                self.assertEqual(json.loads(run_uuid["allocated_device_uuids"]), ["GPU-test-0"])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
