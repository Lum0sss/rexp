"""CLI smoke tests."""

from __future__ import annotations

import json
import os
import re
import unittest
from unittest import mock

from rexp.cli.main import _gpu_summary
from tests.helpers import PlatformTestCase

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text or "")


def _clean_cli_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("FORCE_COLOR", None)
    env.pop("CLICOLOR_FORCE", None)
    env["NO_COLOR"] = "1"
    env["CLICOLOR"] = "0"
    env["TERM"] = "dumb"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if extra:
        env.update(extra)
    return env


class TestCLI(PlatformTestCase):
    def test_a3_summary_distinguishes_one_physical_card_from_two_logical_devices(self):
        text = _gpu_summary({"accelerator_backend": "npu", "gpu_count": 2,
                             "gpu_devices": [{"index": i, "name": "Ascend910", "card_id": 1, "chip_id": i} for i in (0, 1)]})
        self.assertIn("1 physical card(s)", text)
        self.assertIn("2 logical devices", text)

    def test_run_tables_and_details_follow_node_backend_without_changing_json(self):
        self.create_project()
        run_id = self.submit()
        from rexp.core.config import load_nodes_config
        from rexp.core.paths import Paths
        store = self.store()
        try:
            node_id = load_nodes_config(Paths(self.root)).node_id
            for backend, label in (("npu", "NPU"), ("cuda", "GPU")):
                store.upsert_node(node_id=node_id, accelerator_backend=backend)
                store.update_run(run_id, allocated_gpu_ids="[0]")
                output = self.run_cli("runs").stdout
                self.assertIn(label, output)
                self.assertNotIn("GPU" if label == "NPU" else "NPU", output)
                detail = self.run_cli("run", "show", run_id).stdout
                self.assertIn(f"allocated_{label.lower()}_ids:", detail)
                payload = json.loads(self.run_cli("run", "show", run_id, "--json").stdout)
                self.assertIn("allocated_gpu_ids", payload)
        finally:
            store.close()

    def test_module_entrypoint_uses_rexp_in_help_and_hints(self):
        help_text = self.run_cli("--help").stdout
        self.assertIn("rexp", help_text)
        self.assertNotIn("lab.py", help_text)
        self.create_project()
        self.submit()
        self.assertIn("queued runs need `rexp start`", self.run_cli("queue").stdout)
        self.assertNotIn("`lab ", self.run_cli("run", "--help").stdout)

    def test_version_and_doctor(self):
        r = self.run_cli("version")
        self.assertIn("REXP", r.stdout)
        r = self.run_cli("doctor")
        self.assertIn("Platform root", r.stdout)
        self.assertIn("Platform runtime", r.stdout)
        self.assertIn("Host hardware", r.stdout)
        self.assertIn("Experiment environments", r.stdout)
        self.assertNotIn("Git", r.stdout)

    def test_local_mcp_command_matches_documentation(self):
        self.assertEqual(self.run_cli("mcp", "--help").returncode, 0)
        legacy = self.run_cli("server-mcp", "--help", check=False)
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("No such command", legacy.stdout + legacy.stderr)

    def test_node_info_only_shows_hardware(self):
        r = self.run_cli("node", "info")
        self.assertIn("Host hardware", r.stdout)
        self.assertIn("gpu_name", r.stdout)
        self.assertNotIn("│ torch", r.stdout)
        self.assertNotIn("│ cuda", r.stdout)
        self.assertNotIn("│ python", r.stdout)

    def test_status_queue_runs_run_show(self):
        self.create_project()
        run_id = self.submit()
        self.run_cli("queue")
        r = self.run_cli("runs")
        self.assertIn(run_id, r.stdout)
        r = self.run_cli("run", "show", run_id)
        self.assertIn("status: PENDING", r.stdout)
        self.assertIn("evaluation: waiting for execution to complete", r.stdout)
        r = self.run_cli("status")
        self.assertIn("PENDING", r.stdout)
        self.assertIn("Automatic evaluation: on", r.stdout)
        self.assertIn("Runs by status: PENDING=1", r.stdout)
        self.assertNotIn(run_id, r.stdout)

    def test_gpu_summary_counts_devices_without_repeating_model_names(self):
        same_model = {
            "gpu_name": "NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 2080 Ti",
            "gpu_count": 2,
            "gpu_devices": [
                {"index": 0, "name": "NVIDIA GeForce RTX 2080 Ti"},
                {"index": 1, "name": "NVIDIA GeForce RTX 2080 Ti"},
            ],
        }
        self.assertEqual(_gpu_summary(same_model), "2 × NVIDIA GeForce RTX 2080 Ti")
        mixed = {"gpu_count": 3, "gpu_devices": [
            {"name": "GPU A"}, {"name": "GPU B"}, {"name": "GPU A"},
        ]}
        self.assertEqual(_gpu_summary(mixed), "3 GPUs (GPU A ×2, GPU B ×1)")
        self.assertEqual(_gpu_summary({"gpu_count": 0}), "none")

    def test_run_metadata_is_saved_and_progress_shows_planned_samples(self):
        self.create_project()
        config = self.write_config(
            **{"experiment.description": "测试缓存何时进入睡眠，并比较第 8、16 层的信号。",
               "experiment.total_samples": 128},
        )
        run_id = self.submit(config_path=config)
        store = self.store()
        stored = store.get_run(run_id)
        self.assertEqual(stored["description"], "测试缓存何时进入睡眠，并比较第 8、16 层的信号。")
        self.assertEqual(stored["total_samples"], 128)
        store.update_run(run_id, progress=8, allocated_gpu_ids="[0]")
        store.close()
        detail = self.run_cli("run", "show", run_id).stdout
        self.assertIn("description: 测试缓存何时进入睡眠", detail)
        self.assertIn("total_samples: 128", detail)
        self.assertIn("remaining_samples: 120", detail)
        self.assertIn("allocated_gpu_ids: [0]", detail)
        with mock.patch.dict(os.environ, {"COLUMNS": "180"}):
            listing = self.run_cli("runs").stdout
        self.assertIn("8.0/128", listing)
        self.assertIn("测试缓存何时进入睡眠", listing)
        self.assertIn("[0]", listing)
        self.assertNotIn("project/version", listing)
        self.assertNotIn("experiment", listing)
        rows = json.loads(self.run_cli("runs", "--json").stdout)["runs"]
        self.assertEqual(rows[0]["description"], "测试缓存何时进入睡眠，并比较第 8、16 层的信号。")
        self.assertEqual(rows[0]["total_samples"], 128)
        self.assertEqual(rows[0]["allocated_gpu_ids"], [0])

    def test_new_submission_requires_description_and_sample_total(self):
        self.create_project()
        missing_description = self.write_config(name="no-description", **{"experiment.description": "  "})
        response = self.run_cli("submit", "p1", "v1", "--config", str(missing_description), check=False)
        self.assertNotEqual(response.returncode, 0)
        self.assertIn("experiment.description is required", response.stdout)
        missing_total = self.write_config(name="no-total", **{"experiment.total_samples": None})
        response = self.run_cli("submit", "p1", "v1", "--config", str(missing_total), check=False)
        self.assertNotEqual(response.returncode, 0)
        self.assertIn("experiment.total_samples is", response.stdout)
        store = self.store()
        self.assertEqual(store.list_runs(), [])
        store.close()

    def test_run_times_use_configured_timezone_without_rewriting_storage(self):
        self.create_project()
        run_id = self.submit()
        store = self.store()
        store.update_run(
            run_id,
            submitted_at="2026-10-09T08:33:21+00:00",
            started_at="2026-10-09T08:33:22+00:00",
            finished_at="2026-10-09T08:33:33+00:00",
            progress=64.0,
        )
        self.assertEqual(store.get_run(run_id)["submitted_at"], "2026-10-09T08:33:21+00:00")
        store.close()
        detail = self.run_cli("run", "show", run_id).stdout
        self.assertIn("submitted_at: 2026-10-09 16:33:21", detail)
        self.assertIn("started_at: 2026-10-09 16:33:22", detail)
        self.assertIn("finished_at: 2026-10-09 16:33:33", detail)
        self.assertIn("progress: 64.0", detail)
        rows = json.loads(self.run_cli("runs", "--project", "p1", "--json").stdout)["runs"]
        self.assertEqual(rows[0]["submitted_at"], "2026-10-09T08:33:21+00:00")
        self.assertEqual(rows[0]["submitted_display"], "2026-10-09 16:33:21")
        with mock.patch.dict(os.environ, {"COLUMNS": "80"}):
            narrow = self.run_cli("runs", "--project", "p1").stdout
        self.assertIn(run_id, narrow)
        self.assertIn("progress", narrow)
        self.assertIn("64.0/40", narrow)
        self.assertIn("2026-10-09 16:33:21", narrow)
        self.assertIn("submitted", narrow)
        self.assertNotIn("project/version", narrow)
        self.assertNotIn("experiment", narrow)
        self.assertIn("┌", narrow)
        self.assertIn("├", narrow)
        self.assertIn("└", narrow)
        self.assertTrue(all(len(line) <= 80 for line in narrow.splitlines()))

    def test_narrow_runs_show_distinct_descriptions_and_gpu_ids(self):
        self.create_project()
        first = self.submit()
        long_description = "比较后段第 31 层的缓存休眠信号，并测试不同唤醒条件下的全部样本表现。"
        config = self.write_config(name="second", **{"experiment.description": long_description})
        self.run_cli("submit", "p1", "v1", "--config", str(config))
        store = self.store()
        run_ids = [row["run_id"] for row in store.list_runs(project="p1", version="v1")]
        second = next(run_id for run_id in run_ids if run_id != first)
        store.update_run(first, description="比较中段第 8 层的缓存休眠信号。", progress=64.0,
                         allocated_gpu_ids="[0]")
        store.update_run(second, submitted_at="2026-10-09T08:33:21+00:00")
        store.close()
        with mock.patch.dict(os.environ, {"COLUMNS": "80"}):
            narrow = self.run_cli("runs", "--project", "p1").stdout
        self.assertIn(first, narrow)
        self.assertIn(second, narrow)
        self.assertIn("64.0", narrow)
        self.assertIn("—", narrow)
        self.assertIn("比较中段第 8 层", narrow)
        self.assertIn("比较后段第 31 层", narrow)
        self.assertIn("…", narrow)
        self.assertIn("[0]", narrow)
        self.assertNotIn("p1/v1", narrow)
        self.assertLess(len(narrow.splitlines()), 8)
        self.assertIn("│" + first, narrow)
        self.assertIn("│" + second, narrow)
        records = json.loads(self.run_cli("runs", "--json").stdout)["runs"]
        self.assertEqual(next(row for row in records if row["run_id"] == second)["description"], long_description)
        with mock.patch.dict(os.environ, {"COLUMNS": "160"}):
            wide = self.run_cli("runs", "--project", "p1").stdout
        self.assertIn("…", wide)
        self.assertTrue(all(len(line) < 110 for line in wide.splitlines()))

    def test_historical_run_shows_missing_metadata(self):
        self.create_project()
        run_id = self.submit()
        store = self.store()
        store.update_run(run_id, description=None, total_samples=None, progress=32)
        store.close()
        listing = self.run_cli("runs").stdout
        self.assertIn("32.0/—", listing)
        self.assertIn("│—", listing)
        detail = self.run_cli("run", "show", run_id).stdout
        self.assertIn("description: —", detail)
        self.assertIn("total_samples: —", detail)
        self.assertIn("allocated_gpu_ids: —", detail)

    def test_status_uses_live_hardware_and_flags_dead_scheduler(self):
        self.create_project()
        self.submit()
        store = self.store()
        node_id = store.list_nodes()[0]["node_id"]
        store.upsert_node(node_id=node_id, gpu_name="STALE_GPU", gpu_count=99)
        store.set_platform_status("IDLE", scheduler_pid=99999999)
        store.close()
        status = self.run_cli("status").stdout
        self.assertIn("Platform: OFF", status)
        self.assertIn("recorded IDLE state is stale", status)
        self.assertNotIn("STALE_GPU", status)
        self.assertIn("queued runs need `rexp start`", status)
        queue = self.run_cli("queue").stdout
        self.assertIn("queued runs need `rexp start`", queue)

    def test_node_gpu_limit_is_visible_in_platform_facts(self):
        self.assertIn("unlimited", self.run_cli("node", "gpu-limit").stdout)
        self.assertIn("1", self.run_cli("node", "gpu-limit", "--max-per-run", "1").stdout)
        facts = json.loads(self.run_cli("platform", "info", "--json").stdout)
        self.assertEqual(facts["node_policy"]["max_gpus_per_run"], 1)
        self.assertIn("unlimited", self.run_cli("node", "gpu-limit", "--unlimited").stdout)

    def test_project_create_only_has_nested_entry(self):
        self.assertEqual(self.run_cli("project", "create", "--help").returncode, 0)
        legacy = self.run_cli("project-create", "--help", check=False)
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("No such command", legacy.stdout + legacy.stderr)

    def test_run_flat_aliases_are_not_exposed(self):
        for command in ("run-show", "resume", "cancel", "retry", "eval", "analyze"):
            with self.subTest(command=command):
                result = self.run_cli(command, "--help", check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("No such command", result.stdout + result.stderr)

    def test_analyze_without_default_lists_available_scripts(self):
        self.create_project()
        config = self.write_config(**{"experiment.analysis": []})
        run_id = self.submit(config_path=config)
        result = self.run_cli("run", "analyze", run_id, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no default analysis", result.stdout)
        self.assertIn("analyze", result.stdout)
        self.assertIn("--script", result.stdout)

    def test_hub_cli_help_and_serve_asgi_option(self):
        """P1 regression: `rexp hub` removes outdated help text and `rexp hub serve --asgi` runs real FastAPI/FastMCP ASGI server."""
        import http.client
        from pathlib import Path
        import socket
        import subprocess
        import sys
        import tempfile
        import time

        hub_help = _strip_ansi(self.run_cli("hub", "--help").stdout)
        self.assertNotIn("headless HTTP API", hub_help)
        self.assertIn("Unified Central Hub", hub_help)

        serve_help = _strip_ansi(self.run_cli("hub", "serve", "--help").stdout)
        self.assertIn("--asgi", serve_help)
        self.assertIn("--server", serve_help)

        bad_srv = self.run_cli("hub", "serve", "--server", "bogus", check=False)
        self.assertNotEqual(bad_srv.returncode, 0)
        conflict_srv = self.run_cli("hub", "serve", "--asgi", "--server", "stdlib", check=False)
        self.assertNotEqual(conflict_srv.returncode, 0)

        # Pick a free ephemeral localhost TCP port and launch real `rexp hub serve --asgi --mock`
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        with tempfile.TemporaryDirectory() as tmp_hub:
            sub_env = _clean_cli_env({"REXP_HOME": str(Path(self._tmp.name) / "user-config")})
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "rexp",
                    "hub",
                    "serve",
                    "--asgi",
                    "--mock",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--dir",
                    tmp_hub,
                ],
                env=sub_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                ready = False
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline and proc.poll() is None:
                    try:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
                        c.request("GET", "/api/healthz")
                        r = c.getresponse()
                        r.read()
                        c.close()
                        if r.status == 200:
                            ready = True
                            break
                    except OSError:
                        time.sleep(0.2)
                self.assertTrue(
                    ready,
                    f"rexp hub serve --asgi failed to start (rc={proc.poll()}): "
                    f"{proc.stderr.read() if proc.poll() is not None and proc.stderr else ''}",
                )

                # Verify official FastMCP Streamable HTTP /mcp serves all 30 tools
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    c.request(
                        "POST",
                        "/mcp",
                        body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "application/json, text/event-stream",
                        },
                    )
                    r = c.getresponse()
                    payload = json.loads(r.read().decode("utf-8"))
                    # Verify official FastMCP Streamable HTTP /mcp serves all 32 tools
                    self.assertEqual(r.status, 200)
                    self.assertEqual(len(payload["result"]["tools"]), 32)
                finally:
                    c.close()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass

    def test_rexp_exec_sigusr1_writes_pause_request_and_checkpoints(self):
        """P1 regression: `rexp exec` traps SIGUSR1 (Slurm B:USR1@120), writes logs/pause.request, checkpoints cleanly, and finalizes DB."""
        import signal
        import subprocess
        import sys
        import time
        from pathlib import Path
        from rexp.core.paths import Paths
        from rexp.core.process import is_process_alive
        from rexp.core.storage import latest_checkpoint

        marker_file = Path(self.root) / "exec_started.marker"
        exp_code = (
            "import pathlib, time\n"
            "class Experiment:\n"
            "    def __init__(self, config, ctx):\n"
            "        self.config = config\n"
            "    def setup(self, ctx):\n"
            "        pass\n"
            "    def run(self, ctx):\n"
            f"        pathlib.Path({str(marker_file)!r}).write_text('started', encoding='utf-8')\n"
            "        for step in range(1, 200):\n"
            "            ctx.checkpoint(float(step), {'step': step})\n"
            "            time.sleep(0.05)\n"
            "    def resume(self, ctx, ckpt):\n"
            "        self.run(ctx)\n"
        )
        self.create_project()
        exp_file = Paths(self.root).project_dir("p1", "v1") / "experiment" / "experiment.py"

        if not hasattr(signal, "SIGUSR1"):
            # On Windows (no SIGUSR1), verify normal foreground `rexp exec` completion & DB finalization
            short_code = exp_code.replace("range(1, 200)", "range(1, 3)").replace("time.sleep(0.05)", "time.sleep(0.01)")
            exp_file.write_text(short_code, encoding="utf-8")
            cfg = self.write_config(
                name="exec-win-smoke",
                **{"experiment.total_samples": 2, "experiment.evaluation": [], "experiment.analysis": []},
            )
            r = self.run_cli("exec", "p1", "v1", "--config", str(cfg), "--root", str(self.root))
            self.assertEqual(r.returncode, 0)
            st = self.store()
            try:
                runs = st.list_runs()
                self.assertEqual(len(runs), 1)
                self.assertEqual(runs[0]["status"], "COMPLETED")
            finally:
                st.close()
            return

        exp_file.write_text(exp_code, encoding="utf-8")
        cfg = self.write_config(
            name="exec-sigusr1-test",
            **{"experiment.total_samples": 200, "experiment.evaluation": [], "experiment.analysis": []},
        )

        env = _clean_cli_env(
            {
                "PLATFORM_ROOT": str(self.root),
                "REXP_HOME": str(Path(self._tmp.name) / "user-config"),
            }
        )
        proc = subprocess.Popen(
            [sys.executable, "-m", "rexp", "exec", "p1", "v1", "--config", str(cfg), "--root", str(self.root)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not marker_file.is_file() and proc.poll() is None:
                time.sleep(0.05)
            self.assertTrue(
                marker_file.is_file(),
                f"Experiment did not start (rc={proc.poll()}): {proc.stderr.read() if proc.poll() is not None and proc.stderr else ''}",
            )

            # Send Slurm B:USR1@120 warning signal to `rexp exec`
            os.kill(proc.pid, signal.SIGUSR1)
            rc = proc.wait(timeout=15.0)
            self.assertEqual(rc, 0, f"rexp exec should exit 0 after clean SIGUSR1 checkpoint pause: {proc.stderr.read() if proc.stderr else ''}")

            st = self.store()
            try:
                runs = st.list_runs()
                self.assertEqual(len(runs), 1)
                run = runs[0]
            finally:
                st.close()

            self.assertEqual(run["status"], "PAUSED")
            run_dir = Paths(self.root).run_dir_for(run)
            self.assertTrue((run_dir / "logs" / "pause.request").is_file())
            ckpt = latest_checkpoint(run_dir)
            self.assertIsNotNone(ckpt)
            self.assertGreaterEqual(float(ckpt["progress"]), 1.0)
            if run.get("pid"):
                self.assertFalse(is_process_alive(int(run["pid"])), "Runner process must not be orphaned after SIGUSR1!")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

    @unittest.skipUnless(os.name == "posix", "POSIX SIGTERM process-group test")
    def test_rexp_exec_sigterm_graceful_checkpoint_and_escalated_cancel(self):
        """P1-3 regression: `rexp exec` on SIGTERM (a) allows graceful cooperative checkpoint exit with zero orphan runner, and (b) escalates to kill non-checkpointing runner/children and marks DB CANCELLED."""
        import signal
        import subprocess
        import sys
        import time
        from pathlib import Path
        from rexp.core.paths import Paths
        from rexp.core.process import is_process_alive
        from rexp.core.storage import latest_checkpoint

        self.create_project()
        exp_file = Paths(self.root).project_dir("p1", "v1") / "experiment" / "experiment.py"
        env = _clean_cli_env(
            {
                "PLATFORM_ROOT": str(self.root),
                "REXP_HOME": str(Path(self._tmp.name) / "user-config"),
            }
        )

        # (a) Graceful checkpoint exit on SIGTERM
        graceful_marker = Path(self.root) / "sigterm_graceful.marker"
        exp_file.write_text(
            "import pathlib, time\n"
            "class Experiment:\n"
            "    def __init__(self, config, ctx):\n"
            "        self.config = config\n"
            "    def setup(self, ctx):\n"
            "        pass\n"
            "    def run(self, ctx):\n"
            f"        pathlib.Path({str(graceful_marker)!r}).write_text('started', encoding='utf-8')\n"
            "        for step in range(1, 200):\n"
            "            ctx.checkpoint(float(step), {'step': step})\n"
            "            time.sleep(0.05)\n"
            "    def resume(self, ctx, ckpt):\n"
            "        self.run(ctx)\n",
            encoding="utf-8",
        )
        cfg_a = self.write_config(
            name="exec-sigterm-graceful",
            **{"experiment.total_samples": 200, "experiment.evaluation": [], "experiment.analysis": []},
        )
        proc_a = subprocess.Popen(
            [sys.executable, "-m", "rexp", "exec", "p1", "v1", "--config", str(cfg_a), "--root", str(self.root)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not graceful_marker.is_file() and proc_a.poll() is None:
                time.sleep(0.05)
            self.assertTrue(graceful_marker.is_file(), "Graceful SIGTERM experiment did not start")
            os.kill(proc_a.pid, signal.SIGTERM)
            rc_a = proc_a.wait(timeout=15.0)
            self.assertEqual(rc_a, 0, f"Expected clean cooperative exit 0 on SIGTERM: {proc_a.stderr.read() if proc_a.stderr else ''}")

            st = self.store()
            try:
                runs = st.list_runs()
                run_a = runs[0]
            finally:
                st.close()
            self.assertEqual(run_a["status"], "PAUSED")
            run_a_dir = Paths(self.root).run_dir_for(run_a)
            self.assertTrue((run_a_dir / "logs" / "pause.request").is_file())
            self.assertIsNotNone(latest_checkpoint(run_a_dir))
            if run_a.get("pid"):
                self.assertFalse(is_process_alive(int(run_a["pid"])), "Runner must not be orphaned after graceful SIGTERM")
        finally:
            if proc_a.poll() is None:
                proc_a.kill()
                proc_a.wait(timeout=3.0)
            for pipe in (proc_a.stdout, proc_a.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

        # (b) Escalated SIGTERM cancel on non-checkpointing blocking experiment + child process
        block_marker = Path(self.root) / "sigterm_block.marker"
        child_pid_file = Path(self.root) / "sigterm_child.pid"
        exp_file.write_text(
            "import pathlib, subprocess, sys, time\n"
            "class Experiment:\n"
            "    def __init__(self, config, ctx):\n"
            "        self.config = config\n"
            "    def setup(self, ctx):\n"
            "        pass\n"
            "    def run(self, ctx):\n"
            "        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"        pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
            f"        pathlib.Path({str(block_marker)!r}).write_text('started', encoding='utf-8')\n"
            "        time.sleep(60)\n",
            encoding="utf-8",
        )
        cfg_b = self.write_config(
            name="exec-sigterm-escalate",
            **{"experiment.total_samples": 10, "experiment.evaluation": [], "experiment.analysis": []},
        )
        proc_b = subprocess.Popen(
            [sys.executable, "-m", "rexp", "exec", "p1", "v1", "--config", str(cfg_b), "--root", str(self.root)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        child_pid = 0
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not (block_marker.is_file() and child_pid_file.is_file()) and proc_b.poll() is None:
                time.sleep(0.05)
            self.assertTrue(block_marker.is_file() and child_pid_file.is_file(), "Blocking SIGTERM experiment did not start")
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            self.assertTrue(is_process_alive(child_pid))

            os.kill(proc_b.pid, signal.SIGTERM)
            rc_b = proc_b.wait(timeout=20.0)
            self.assertNotEqual(rc_b, 0, "Expected non-zero exit when runner is terminated by escalated SIGTERM")

            st = self.store()
            try:
                runs = st.list_runs()
                run_b = next(r for r in runs if r["run_id"] != run_a["run_id"])
            finally:
                st.close()
            self.assertEqual(run_b["status"], "CANCELLED")
            run_b_dir = Paths(self.root).run_dir_for(run_b)
            self.assertTrue((run_b_dir / "logs" / "pause.request").is_file())

            reap_deadline = time.monotonic() + 5.0
            while time.monotonic() < reap_deadline and (is_process_alive(child_pid) or (run_b.get("pid") and is_process_alive(int(run_b["pid"])))):
                time.sleep(0.05)
            if run_b.get("pid"):
                self.assertFalse(is_process_alive(int(run_b["pid"])), "Runner process must not be orphaned after escalated SIGTERM")
            self.assertFalse(is_process_alive(child_pid), "Child process must not be orphaned after escalated SIGTERM")
        finally:
            if proc_b.poll() is None:
                proc_b.kill()
                proc_b.wait(timeout=3.0)
            if child_pid > 0 and is_process_alive(child_pid):
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except OSError:
                    pass
            for pipe in (proc_b.stdout, proc_b.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

    def test_hub_slurm_stage_and_submit_cli_help_and_roundtrip(self):
        """Verify `rexp hub slurm stage|stages|submit` CLI help and live HTTP staging + submit round-trip."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import tempfile
        import threading
        from pathlib import Path
        from rexp.hub.job_staging import JobStageStore

        # 1. Verify CLI help text for all 3 subcommands
        res_root = self.run_cli("hub", "slurm", "--help")
        self.assertEqual(res_root.returncode, 0, res_root.stderr)
        root_out = _strip_ansi(res_root.stdout)
        for sub in ("stage", "stages", "submit"):
            self.assertIn(sub, root_out)

        res_stage_help = self.run_cli("hub", "slurm", "stage", "--help")
        self.assertEqual(res_stage_help.returncode, 0, res_stage_help.stderr)
        stage_help = _strip_ansi(res_stage_help.stdout)
        for flag in ("--label", "--ttl", "--exclude", "--no-gitignore", "--hub-url", "--json"):
            self.assertIn(flag, stage_help)

        res_submit_help = self.run_cli("hub", "slurm", "submit", "--help")
        self.assertEqual(res_submit_help.returncode, 0, res_submit_help.stderr)
        submit_help = _strip_ansi(res_submit_help.stdout)
        for flag in (
            "--name",
            "--command",
            "--partition",
            "--nodelist",
            "--gpu-type",
            "--gpu-count",
            "--cpus",
            "--mem-mb",
            "--time-limit",
            "--workdir",
            "--stage-id",
            "--stage-dir",
            "--stage-target-dir",
            "--no-gitignore",
            "--hub-url",
            "--json",
        ):
            self.assertIn(flag, submit_help)

        # 2. Live HTTP round-trip via real subprocess CLI + real JobStageStore
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = JobStageStore(tmp_path / "stages")
            proj = tmp_path / "exp_code"
            proj.mkdir()
            (proj / ".gitignore").write_text("*.log\n", encoding="utf-8")
            (proj / "train.py").write_text("print('staged-cli')\n", encoding="utf-8")
            (proj / "debug.log").write_text("skip\n", encoding="utf-8")

            state = {"uploads": 0, "submitted": []}

            class _CliStagingHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args) -> None:  # noqa: A002
                    return

                def _send(self, code: int, payload: dict) -> None:
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def do_GET(self) -> None:
                    if self.path == "/api/plugins/jobs/stages":
                        self._send(200, {"ok": True, "stages": store.list_stages()})
                        return
                    if self.path.startswith("/api/plugins/jobs/stages/"):
                        sid = self.path.rsplit("/", 1)[-1]
                        st = store.get_stage(sid)
                        if st is None:
                            self._send(404, {"error": "not found"})
                            return
                        self._send(200, {"ok": True, "exists": True, "stage": st})
                        return
                    self._send(404, {"error": "not found"})

                def do_POST(self) -> None:
                    clen = int(self.headers.get("Content-Length") or "0")
                    body = self.rfile.read(clen) if clen > 0 else b""
                    if self.path == "/api/plugins/jobs/stage":
                        state["uploads"] += 1
                        rec = store.stage_archive_bytes(
                            body,
                            created_by="cli-user",
                            label=self.headers.get("X-REXP-Stage-Label") or "",
                            expected_sha256=self.headers.get("X-REXP-Stage-Sha256") or "",
                        )
                        self._send(200, {"ok": True, **rec})
                        return
                    if self.path == "/api/plugins/jobs/submit":
                        payload = json.loads(body.decode("utf-8"))
                        state["submitted"].append(payload)
                        self._send(200, {"ok": True, "jobId": "9001", "status": "PENDING", "stageId": payload.get("stageId")})
                        return
                    self._send(404, {"error": "not found"})

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _CliStagingHandler)
            hub_url = f"http://127.0.0.1:{srv.server_address[1]}"
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Stage directory -> uploads once
                r1 = self.run_cli("hub", "slurm", "stage", str(proj), "--label", "cli-test", "--hub-url", hub_url, "--json")
                self.assertEqual(r1.returncode, 0, r1.stderr)
                p1 = json.loads(r1.stdout)
                self.assertFalse(p1["deduplicated"])
                self.assertEqual(state["uploads"], 1)
                self.assertEqual([f["path"] for f in p1["files"]], [".gitignore", "train.py"])

                # Re-stage identical directory -> 0-byte dedup skip (uploads stays 1!)
                r2 = self.run_cli("hub", "slurm", "stage", str(proj), "--hub-url", hub_url, "--json")
                self.assertEqual(r2.returncode, 0, r2.stderr)
                p2 = json.loads(r2.stdout)
                self.assertTrue(p2["deduplicated"])
                self.assertEqual(p2["stageId"], p1["stageId"])
                self.assertEqual(state["uploads"], 1)

                # List active stages
                r_list = self.run_cli("hub", "slurm", "stages", "--hub-url", hub_url, "--json")
                self.assertEqual(r_list.returncode, 0, r_list.stderr)
                listed = json.loads(r_list.stdout)
                self.assertEqual(len(listed["stages"]), 1)

                # Submit with --stage-dir (hits dedup cache -> uploads still 1!)
                r_sub = self.run_cli(
                    "hub",
                    "slurm",
                    "submit",
                    "--name",
                    "cli-staged-job",
                    "--command",
                    "python train.py",
                    "--partition",
                    "gpu",
                    "--nodelist",
                    "node-a,node-b",
                    "--gpu-count",
                    "2",
                    "--stage-dir",
                    str(proj),
                    "--stage-target-dir",
                    "/root/autodl-tmp/cli-work",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_sub.returncode, 0, r_sub.stderr)
                sub_out = json.loads(r_sub.stdout)
                self.assertEqual(sub_out["jobId"], "9001")
                self.assertEqual(state["uploads"], 1)
                self.assertEqual(state["submitted"][-1]["stageId"], p1["stageId"])
                self.assertEqual(state["submitted"][-1]["stageTargetDir"], "/root/autodl-tmp/cli-work")
                self.assertEqual(state["submitted"][-1]["nodelist"], ["node-a", "node-b"])

                # Combining --stage-id and --stage-dir fails cleanly
                r_bad = self.run_cli(
                    "hub",
                    "slurm",
                    "submit",
                    "--name",
                    "bad-both",
                    "--stage-id",
                    p1["stageId"],
                    "--stage-dir",
                    str(proj),
                    "--hub-url",
                    hub_url,
                    check=False,
                )
                self.assertNotEqual(r_bad.returncode, 0)
                self.assertIn("not both", r_bad.stderr)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)
                store.close()

    def test_hub_slurm_m4_cli_update_wait_reserve_and_submit_flags(self) -> None:
        from pathlib import Path
        import tempfile
        import threading
        from rexp.hub.client import HubClient
        from rexp.hub.http_api import make_hub_server

        with tempfile.TemporaryDirectory() as tmp:
            srv = make_hub_server(
                str(Path(tmp) / "hub-cli-m4"),
                "127.0.0.1",
                0,
                mock_mode=True,
                monitoring_mode="always",
                sqlite_path=":memory:",
            )
            hub_url = f"http://127.0.0.1:{srv.server_address[1]}"
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                cli = HubClient(base_url=hub_url, token="")

                # 1. reserve claim + safe reservation validation guards
                r_res = self.run_cli(
                    "hub",
                    "slurm",
                    "reserve",
                    "node-flagship",
                    "--project",
                    "proj-alpha",
                    "--note",
                    "ablation sweep",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_res.returncode, 0, r_res.stderr)
                res_doc = json.loads(r_res.stdout)
                self.assertTrue(res_doc.get("ok"), res_doc)
                self.assertEqual(res_doc["reservation"]["node"], "node-flagship")
                self.assertEqual(res_doc["reservation"]["project"], "proj-alpha")
                self.assertEqual(res_doc["reservation"]["note"], "ablation sweep")

                # Unsafe / contradictory CLI reserve calls MUST fail and NEVER release existing reservation
                for bad_args in (
                    ("hub", "slurm", "reserve", "node-flagship", "--hub-url", hub_url),
                    ("hub", "slurm", "reserve", "node-flagship", "--project", "   ", "--hub-url", hub_url),
                    ("hub", "slurm", "reserve", "node-flagship", "--release", "--project", "proj-alpha", "--hub-url", hub_url),
                    ("hub", "slurm", "reserve", "node-flagship", "--release", "--note", "oops", "--hub-url", hub_url),
                ):
                    r_bad = self.run_cli(*bad_args, check=False)
                    self.assertNotEqual(r_bad.returncode, 0, f"Expected non-zero exit for {bad_args}")
                rsvs_after_bad = cli.slurm_list_reservations()
                self.assertTrue(
                    any(r.get("node") == "node-flagship" and r.get("project") == "proj-alpha" for r in (rsvs_after_bad.get("reservations") or [])),
                    f"Existing reservation must remain intact after rejected CLI calls: {rsvs_after_bad!r}",
                )

                # Verify capabilities(include_env=True) reflects reservation and real envProfile shape
                caps_env = cli.slurm_capabilities(include_env=True)
                self.assertTrue(caps_env.get("available"))
                flagship = next((n for n in (caps_env.get("nodes") or []) if n.get("name") == "node-flagship"), None)
                self.assertIsNotNone(flagship)
                assert flagship is not None
                self.assertEqual(flagship.get("reservedProject"), "proj-alpha")
                self.assertTrue(
                    {"recommendedPython", "pythonCandidates", "venvs", "modelDirs", "models", "notes", "source"}.issubset(
                        (flagship.get("envProfile") or {}).keys()
                    )
                )

                # 2. submit with --candidate-nodes and --project against real Hub (queues PENDING on drained node-mixed-a)
                r_sub = self.run_cli(
                    "hub",
                    "slurm",
                    "submit",
                    "--name",
                    "m4-cand-job",
                    "--command",
                    "python train.py",
                    "--partition",
                    "zone-a",
                    "--candidate-nodes",
                    "node-mixed-a",
                    "--gpu-count",
                    "1",
                    "--project",
                    "proj-alpha",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_sub.returncode, 0, r_sub.stderr)
                sub_doc = json.loads(r_sub.stdout)
                job_id = str(sub_doc["jobId"])
                self.assertEqual(sub_doc.get("state"), "queued", sub_doc)

                # 3. update <job_id>: valid separate --candidate-nodes call, valid separate --nodelist call,
                #    and explicit conflict rejection when combining --nodelist + --candidate-nodes
                r_upd_cand = self.run_cli(
                    "hub",
                    "slurm",
                    "update",
                    job_id,
                    "--candidate-nodes",
                    "node-mixed-a,node-flagship",
                    "--exclude-nodes",
                    "node-main",
                    "--partition",
                    "zone-a",
                    "--time-limit",
                    "06:00:00",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_upd_cand.returncode, 0, r_upd_cand.stderr)
                upd_cand_doc = json.loads(r_upd_cand.stdout)
                self.assertTrue(upd_cand_doc.get("ok"), upd_cand_doc)
                self.assertEqual(upd_cand_doc["updated"].get("timeLimit"), "06:00:00")

                r_upd_node = self.run_cli(
                    "hub",
                    "slurm",
                    "update",
                    job_id,
                    "--nodelist",
                    "node-mixed-a",
                    "--time-limit",
                    "07:00:00",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_upd_node.returncode, 0, r_upd_node.stderr)
                upd_node_doc = json.loads(r_upd_node.stdout)
                self.assertTrue(upd_node_doc.get("ok"), upd_node_doc)
                self.assertEqual(upd_node_doc["updated"].get("nodelist"), ["node-mixed-a"])
                self.assertEqual(upd_node_doc["updated"].get("timeLimit"), "07:00:00")

                r_upd_conflict = self.run_cli(
                    "hub",
                    "slurm",
                    "update",
                    job_id,
                    "--nodelist",
                    "node-mixed-a",
                    "--candidate-nodes",
                    "node-mixed-a,node-flagship",
                    "--hub-url",
                    hub_url,
                    "--json",
                    check=False,
                )
                self.assertNotEqual(r_upd_conflict.returncode, 0, "Combining --nodelist and --candidate-nodes must fail on real Hub")

                # 4. wait <job_id> while PENDING (times out cleanly), then cancel and wait again (completes cleanly)
                r_wait_to = self.run_cli(
                    "hub",
                    "slurm",
                    "wait",
                    job_id,
                    "--timeout",
                    "1",
                    "--poll-interval",
                    "0.5",
                    "--mode",
                    "all",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_wait_to.returncode, 0, r_wait_to.stderr)
                wait_to_doc = json.loads(r_wait_to.stdout)
                self.assertTrue(wait_to_doc.get("ok"), wait_to_doc)
                self.assertTrue(wait_to_doc.get("timedOut"), wait_to_doc)
                self.assertEqual([r["jobId"] for r in wait_to_doc["remaining"]], [job_id])

                cli.slurm_cancel(job_id)
                r_wait_done = self.run_cli(
                    "hub",
                    "slurm",
                    "wait",
                    job_id,
                    "--timeout",
                    "5",
                    "--poll-interval",
                    "0.5",
                    "--mode",
                    "all",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_wait_done.returncode, 0, r_wait_done.stderr)
                wait_done_doc = json.loads(r_wait_done.stdout)
                self.assertTrue(wait_done_doc.get("ok"), wait_done_doc)
                self.assertFalse(wait_done_doc.get("timedOut"), wait_done_doc)
                self.assertEqual([c["jobId"] for c in wait_done_doc["completed"]], [job_id])

                # 5. reserve --release explicitly releases the reservation
                r_rel = self.run_cli(
                    "hub",
                    "slurm",
                    "reserve",
                    "node-flagship",
                    "--release",
                    "--hub-url",
                    hub_url,
                    "--json",
                )
                self.assertEqual(r_rel.returncode, 0, r_rel.stderr)
                rel_doc = json.loads(r_rel.stdout)
                self.assertTrue(rel_doc.get("ok") and rel_doc.get("released"), rel_doc)
                rsvs_after_rel = cli.slurm_list_reservations()
                self.assertFalse(
                    any(r.get("node") == "node-flagship" for r in (rsvs_after_rel.get("reservations") or [])),
                    f"Reservation should be cleared after --release: {rsvs_after_rel!r}",
                )

                # 6. HubClient allow_nan=False and slurm_wait_jobs local validation
                for bad_float in (float("nan"), float("inf"), float("-inf")):
                    with self.assertRaises(ValueError):
                        cli.request("POST", "/api/plugins/jobs/wait", body={"timeoutSeconds": bad_float})
                    with self.assertRaises(ValueError):
                        cli.slurm_wait_jobs([job_id], timeout_seconds=bad_float)
                    with self.assertRaises(ValueError):
                        cli.slurm_wait_jobs([job_id], poll_interval_seconds=bad_float)
                for bad_timeout in (True, False, 0.5, 301.0):
                    with self.assertRaises(ValueError):
                        cli.slurm_wait_jobs([job_id], timeout_seconds=bad_timeout)  # type: ignore[arg-type]
                for bad_poll in (True, False, 0.2, 11.0):
                    with self.assertRaises(ValueError):
                        cli.slurm_wait_jobs([job_id], poll_interval_seconds=bad_poll)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    cli.slurm_wait_jobs([job_id], mode="invalid")
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)
