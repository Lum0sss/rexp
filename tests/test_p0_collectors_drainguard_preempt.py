"""Regression tests for Track 2: Collectors, _nvidia_cmd, Hygon DCU JSON repair, DrainGuard CAS/WDDM, and Preempt."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.contracts import ExternalThresholdPolicy
from rexp.hub.kernel.host import PluginContext, PluginHost
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.collectors._nvidia_cmd import (
    LINUX_NVIDIA_SMI_DIRS,
    build_nvidia_smi_cmd,
    resolve_healthy_gpu_indices,
    validate_nvidia_binary,
)
from rexp.hub.plugins.collectors.health_probe import (
    HealthProbeCollector,
    parse_gpu_health_output,
)
from rexp.hub.plugins.collectors.hygon_dcu import (
    HygonDcuCollector,
    _extract_json_object,
    _repair_smi_json,
    build_hygon_smi_command,
    parse_hygon_smi_json,
    parse_hygon_smi_output,
)
from rexp.hub.plugins.collectors.nvidia_smi import (
    _PMON_MARKER,
    _PS_MARKER,
    NvidiaSmiCollector,
    build_compute_apps_probe_cmd,
    parse_combined_compute_apps_and_pmon,
    parse_compute_apps_output,
    parse_ps_output,
    parse_ps_users_output,
)
from rexp.hub.plugins.schedulers.drain_guard import (
    SingleGpuDrainGuard,
    _is_windows_wddm_gui_proc,
)
from rexp.hub.plugins.schedulers.preemption import CudaCheckpointPreemptionPlugin
from rexp.preempt.daemon import GpuProbeBackend, PreemptDaemon
from rexp.preempt.models import BorrowJobRecord, BorrowJobState, GpuPreemptState, OwnerRecord, PreemptConfig
from rexp.preempt.shm import REXP_STATE_LENT_OWNER, create_shm_file, read_shm
from rexp.preempt.standalone_cli import _build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "hardware"


class TestHygonDcuJsonRepairAndCollector(unittest.TestCase):
    def test_golden_fixture_broken_hysmi_json_repaired_and_parsed(self) -> None:
        raw = (FIXTURES_DIR / "hygon_bw1000_hysmi_broken_power.json.txt").read_text(encoding="utf-8")
        gpus, procs, rc = parse_hygon_smi_output(raw)
        self.assertEqual(rc, 0)
        self.assertEqual([g["index"] for g in gpus], [0, 1, 2])

        g0, g1, g2 = gpus
        # Card 0: escaped quotes preserved, missing comma after power repaired, HCU use (%) read (NOT HBM 99!)
        self.assertEqual(g0["name"], 'Hygon DCU "BW1000" PCIe')
        self.assertEqual(g0["util"], 74)
        self.assertEqual(g0["powerW"], 182.5)
        self.assertEqual(g0["memUsedMiB"], 20480)
        self.assertEqual(g0["memTotalMiB"], 65536)
        self.assertEqual(g0["tempC"], 62.0)
        self.assertEqual(len(procs), 1)
        self.assertEqual(procs[0]["pid"], 42420)
        self.assertEqual(procs[0]["user"], "researcher_a")

        # Card 1 (`card 1` key): HCU Utilization (%), numeric power followed directly by next key
        self.assertEqual(g1["name"], "Hygon BW1000 (gfx936)")
        self.assertEqual(g1["util"], 18)
        self.assertEqual(g1["powerW"], 64.25)
        self.assertEqual(g1["powerLimitW"], 350.0)
        self.assertEqual(g1["memUsedMiB"], 0)
        self.assertEqual(g1["memTotalMiB"], 65536)

        # Card 2 (`hcu_2` key): HBM/DMA/PCIe excluded from compute util, non-numeric wildcard skipped,
        # missing/sentinel VRAM & util MUST return None instead of 0!
        self.assertIsNone(g2["util"])
        self.assertIsNone(g2["memUsedMiB"])
        self.assertIsNone(g2["memTotalMiB"])
        self.assertIsNone(g2["powerW"])

    def test_repair_smi_json_structural_boundaries_and_escaped_quotes(self) -> None:
        broken = (
            '{"a": "say \\"hi\\"""b": [1, 2,]"c": 42"d": true"e": {"x": 1}{"y": 2}}'
        )
        # Note `{"x": 1}{"y": 2}` in array context:
        broken_arr = '{"items": [{"x": 1}{"y": 2,}], "msg": "quote \\"here\\"""next": 99"tail": [3, 4]"ok": false,}'
        repaired = _repair_smi_json(broken_arr)
        parsed = json.loads(repaired)
        self.assertEqual(parsed["items"], [{"x": 1}, {"y": 2}])
        self.assertEqual(parsed["msg"], 'quote "here"')
        self.assertEqual(parsed["next"], 99)
        self.assertEqual(parsed["tail"], [3, 4])
        self.assertFalse(parsed["ok"])
        _ = broken

    def test_extract_json_object_never_falls_back_to_nested_system_object(self) -> None:
        unrepairable_with_nested_system = (
            '{\n'
            '  "card0": { BROKEN_UNQUOTED_KEY === ??? },\n'
            '  "system": {}\n'
            '}\n'
        )
        with self.assertRaises(ValueError):
            _extract_json_object(unrepairable_with_nested_system)

    def test_build_hygon_smi_command_uses_space_separated_dash_d(self) -> None:
        cmd = build_hygon_smi_command(device_indices=[2, 0, 1])
        self.assertIn(" -d 0 1 2 ", cmd)
        self.assertNotIn("-d 0,1,2", cmd)

    def test_poll_once_empty_gpus_sets_error_and_all_excluded_checks_ssh_liveness(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        cmds_seen: list[str] = []
        next_res: dict[str, object] = {"ok": True, "returncode": 0, "stdout": '{"system": {}}\n---REXP-PS---:0\n', "stderr": ""}

        class _StubRunner:
            active_process_count = 0

            def exec(self, _target, cmd, timeout_s=15.0):
                _ = timeout_s
                cmds_seen.append(cmd)
                return dict(next_res)

        host = PluginHost(
            registry=PluginRegistry(inline_overrides={}),
            event_bus=EventBus(),
            store=store,
            ssh_runner=_StubRunner(),
        )
        ctx = PluginContext(host, "collectors", "hygon-dcu")
        coll = HygonDcuCollector()
        try:
            node = store.upsert_node(
                {
                    "id": "dcu-empty",
                    "provider": "static-ssh",
                    "accelerator": "dcu",
                    "ssh": {"host": "198.51.100.77", "user": "tester"},
                }
            )
            gpus, _ = coll.poll_once(node, ctx)
            self.assertEqual(gpus, [])
            snap_e = store.build_snapshot()
            ch = next(n for n in snap_e["nodes"] if n["id"] == "dcu-empty")["channels"]["gpu"]
            self.assertEqual(ch["state"], "error")

            # All-excluded mode MUST run lightweight SSH liveness check (`true`)
            node_all_excl = store.upsert_node(
                {
                    "id": "dcu-excl",
                    "provider": "static-ssh",
                    "accelerator": "dcu",
                    "meta": {"gpuCount": 2},
                    "excludedGpus": [0, 1],
                    "excludedGpuReasons": {"0": "ecc_fault", "1": "ecc_fault"},
                    "ssh": {"host": "198.51.100.78", "user": "tester"},
                }
            )
            cmds_seen.clear()
            next_res.update({"ok": False, "returncode": 255, "stdout": "", "stderr": "Connection refused"})
            gpus_dead, _ = coll.poll_once(node_all_excl, ctx)
            self.assertEqual(gpus_dead, [])
            self.assertEqual(cmds_seen, ["true"])
            snap_d = store.build_snapshot()
            self.assertEqual(next(n for n in snap_d["nodes"] if n["id"] == "dcu-excl")["channels"]["gpu"]["state"], "error")

            cmds_seen.clear()
            next_res.update({"ok": True, "returncode": 0, "stdout": "", "stderr": ""})
            gpus_live, _ = coll.poll_once(node_all_excl, ctx)
            self.assertEqual(cmds_seen, ["true"])
            self.assertEqual(len(gpus_live), 2)
            self.assertTrue(all(g["excluded"] for g in gpus_live))
            snap_l = store.build_snapshot()
            self.assertEqual(next(n for n in snap_l["nodes"] if n["id"] == "dcu-excl")["channels"]["gpu"]["state"], "connected")
        finally:
            store.close()


class TestNvidiaCmdStreamWatchdogAndHealthProbe(unittest.TestCase):
    def test_nvidia_cmd_linux_and_windows_builders_and_validation(self) -> None:
        cmd_lin = build_nvidia_smi_cmd("--query-gpu=index --format=csv", gpu_indices=[1, 3], is_windows=False)
        for d in LINUX_NVIDIA_SMI_DIRS:
            self.assertIn(d, cmd_lin)
        self.assertIn("command -v nvidia-smi", cmd_lin)
        self.assertIn("nvidia-smi -i 1,3 --query-gpu=index", cmd_lin)

        cmd_custom = build_nvidia_smi_cmd("--query-gpu=index", binary="/opt/custom/nvidia-smi", is_windows=False)
        self.assertIn("/opt/custom/nvidia-smi", cmd_custom)
        with self.assertRaises(ValueError):
            validate_nvidia_binary("/usr/bin/nvidia-smi; rm -rf /", is_windows=False)
        with self.assertRaises(ValueError):
            validate_nvidia_binary("nvidia-smi.exe & whoami", is_windows=True)

        cmd_win = build_nvidia_smi_cmd("--query-gpu=index", gpu_indices=[0], is_windows=True)
        self.assertTrue(cmd_win.startswith('cmd.exe /d /c "'))
        self.assertIn("NVSMI", cmd_win)
        self.assertIn("nvidia-smi -i 0 --query-gpu=index", cmd_win)

    def test_compute_apps_used_mib_none_and_cgroup_parsing(self) -> None:
        combined = (
            "GPU-0, 1001, /usr/bin/python3, [N/A]\n"
            "GPU-0, 1002, /usr/bin/python3, 4096\n"
            f"{_PS_MARKER}:0\n"
            "1001 alice 0::/system.slice/slurmstepd.scope/job_42/step_0\n"
            "1002 bob 0::/user.slice/user-1000.slice/session-1.scope\n"
            f"{_PMON_MARKER}:0\n"
            "# gpu pid type sm mem enc dec jpg ofa command\n"
            "  0 1001 C 40 20 0 0 0 0 python3\n"
            "  0 1002 C 10 5 0 0 0 0 python3\n"
        )
        procs, rc, _, _, pmon_ok = parse_combined_compute_apps_and_pmon(combined, uuid_to_index={"GPU-0": 0})
        self.assertEqual(rc, 0)
        self.assertTrue(pmon_ok)
        by_pid = {p["pid"]: p for p in procs}
        self.assertIsNone(by_pid[1001]["usedMiB"])
        self.assertEqual(by_pid[1001]["user"], "alice")
        self.assertTrue(by_pid[1001].get("inSlurmCgroup"))
        self.assertEqual(by_pid[1002]["usedMiB"], 4096)
        self.assertEqual(by_pid[1002]["user"], "bob")
        self.assertFalse(by_pid[1002].get("inSlurmCgroup", False))

        # Verify parse_ps_users_output remains backward-compatible with 3-column cgroup ps output
        users = parse_ps_users_output("1001 alice 0::/system.slice/slurmstepd.scope/job_42\n")
        self.assertEqual(users, {1001: "alice"})
        users2, cg2 = parse_ps_output("1001 alice 0::/slurm/uid_1000/job_9\n")
        self.assertEqual(users2[1001], "alice")
        self.assertTrue(cg2[1001])

        # Verify build_compute_apps_probe_cmd collects cgroup on Linux and wraps Windows with cmd.exe /d /c
        lin_cmd = build_compute_apps_probe_cmd([0, 2], is_windows=False)
        self.assertIn("ps -eo pid=,user:64=,cgroup:128=", lin_cmd)
        win_cmd = build_compute_apps_probe_cmd([0], is_windows=True)
        self.assertTrue(win_cmd.startswith('cmd.exe /d /c "'))

    def test_nvidia_collector_dash_i_disconnect_clear_and_error_above_procs(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        registry = PluginRegistry(inline_overrides={})
        stream_info: dict[str, object] = {}
        proc_polled = threading.Event()

        class _FakeRunner:
            def stream(self, _target, cmd, *, on_line, on_state, on_error, inactivity_timeout_s=None):
                stream_info["cmd"] = cmd
                stream_info["inactivity_timeout_s"] = inactivity_timeout_s
                stream_info["on_line"] = on_line
                stream_info["on_state"] = on_state
                stream_info["on_error"] = on_error
                on_state("connected", {})

                class _H:
                    def stop(self) -> None:
                        pass

                return _H()

            def exec(self, _target, _cmd, timeout_s=10.0):
                _ = timeout_s
                proc_polled.set()
                # Partial proc + non-zero apps_rc -> MUST fail closed and NOT overwrite store processes!
                return {
                    "ok": False,
                    "returncode": 0,
                    "stdout": f"GPU-1, 9999, /usr/bin/python3, 1024\n{_PS_MARKER}:255\n9999 alice\n{_PMON_MARKER}:0\n",
                    "stderr": "",
                }

        class _Ctx:
            def __init__(self) -> None:
                self.store = store
                self.registry = registry
                self.ssh_runner = _FakeRunner()

            def get_plugin_config(self) -> dict[str, object]:
                return {"intervalMs": 10000, "processPollMs": 20000}

        try:
            node = store.upsert_node(
                {
                    "id": "n-excl",
                    "provider": "static-ssh",
                    "os": "linux",
                    "accelerator": "nvidia",
                    "meta": {"gpuCount": 3},
                    "excludedGpus": [0],
                    "ssh": {"host": "198.51.100.11", "user": "tester"},
                }
            )
            handle = NvidiaSmiCollector().attach(node, _Ctx())
            try:
                self.assertIn("-i 1,2", str(stream_info["cmd"]))
                self.assertEqual(stream_info["inactivity_timeout_s"], 50.0)
                on_line = stream_info["on_line"]
                on_state = stream_info["on_state"]
                on_line("1, GPU-1, NVIDIA RTX 4090, 10, 1000, 24576, 80, 450, 45, 30, 1500, P2")
                self.assertTrue(proc_polled.wait(timeout=3.0))
                time.sleep(0.25)
                # Partial proc with apps_rc=255 MUST NOT have been committed to store!
                snap = next(n for n in store.build_snapshot()["nodes"] if n["id"] == "n-excl")
                g1 = next(g for g in snap["gpus"] if g["index"] == 1)
                self.assertEqual(g1.get("processes") or [], [])

                # Disconnect clears by_idx so stale GPU 1 is not retained across reconnect
                on_state("reconnecting", {"retryInMs": 5000})
                on_state("connected", {})
                on_line("2, GPU-2, NVIDIA RTX 4090, 5, 500, 24576, 40, 450, 40, 30, 1200, P8")
                deadline = time.monotonic() + 2.0
                non_excl: list[int] = []
                while time.monotonic() < deadline:
                    snap2 = next(n for n in store.build_snapshot()["nodes"] if n["id"] == "n-excl")
                    non_excl = [g["index"] for g in snap2["gpus"] if not g.get("excluded")]
                    if non_excl == [2]:
                        break
                    time.sleep(0.02)
                self.assertEqual(non_excl, [2])
            finally:
                handle.stop()
        finally:
            store.close()

    def test_ssh_runner_stream_inactivity_watchdog_triggers_reconnect(self) -> None:
        runner = SshRunner(reconnect_base_s=0.1, reconnect_max_s=0.2)
        errors: list[str] = []
        states: list[str] = []
        reconnected = threading.Event()
        # Prints one line then hangs silently
        cmd = f'"{sys.executable}" -u -c "import time; print(\'alive\'); time.sleep(30)"'

        def _on_error(msg: str) -> None:
            errors.append(msg)
            if "inactive" in msg.lower():
                reconnected.set()

        handle = runner.stream(
            {"local": True},
            cmd,
            on_line=lambda _l: None,
            on_state=lambda s, _d: states.append(s),
            on_error=_on_error,
            inactivity_timeout_s=0.35,
        )
        try:
            self.assertTrue(reconnected.wait(timeout=4.0), f"Watchdog did not fire: errors={errors} states={states}")
            self.assertIn("connected", states)
            self.assertIn("reconnecting", states)
        finally:
            handle.stop()
            runner.stop_all()

    def test_health_probe_fail_fast_dash_i_and_indentation_sections(self) -> None:
        # 1. Section indentation parsing on golden fixture
        csv_out = "\n".join(
            [
                "0, GPU-OK, RTX 4090, 0000:86:00.0, 4, 4, 16, 16, 42, 40.0, 10, 0x0000000000000000, P2",
                "1, GPU-BAD, Tesla V100, 0000:87:00.0, 3, 3, 16, 16, 55, 100.0, 50, 0x0000000000000000, P0",
            ]
        )
        detail_out = (FIXTURES_DIR / "nvidia_smi_health_detail.txt").read_text(encoding="utf-8")
        rep = parse_gpu_health_output(csv_out, detail_out)
        g0 = next(g for g in rep["gpus"] if g["index"] == 0)
        self.assertEqual(g0["eccMode"], "Enabled")  # NOT overwritten by Other Subsystem -> Current : Disabled!
        g0_findings = [f for f in rep["findings"] if f["gpu"] == "00000000:86:00.0"]
        self.assertEqual(g0_findings, [], f"ECC Mode/Other Subsystem Pending:Yes must not false-alarm: {g0_findings}")

        g1_msgs = [f["message"] for f in rep["findings"] if f["gpu"] == "00000000:87:00.0"]
        self.assertTrue(any("(Volatile)" in m and "SRAM" in m for m in g1_msgs), g1_msgs)
        self.assertTrue(any("(Aggregate)" in m and "显存不可纠正 ECC" in m for m in g1_msgs), g1_msgs)
        self.assertTrue(any("双比特退役页 1" in m for m in g1_msgs), g1_msgs)
        self.assertTrue(any("待处理的显存行重映射" in m for m in g1_msgs), g1_msgs)

        # 2. Fail fast when csv_res times out / fails: detail_cmd MUST NOT run
        exec_calls: list[str] = []

        class _FailFastSsh:
            def exec(self, _target, cmd, timeout_s=20.0):
                _ = timeout_s
                exec_calls.append(cmd)
                return {"ok": False, "returncode": -1, "stdout": "", "stderr": "Command timed out after 20.0s"}

        probe = HealthProbeCollector()
        rep_fail = probe.probe_node(
            {
                "id": "n-hp",
                "os": "linux",
                "accelerator": "nvidia",
                "gpuCount": 4,
                "excludedGpus": [0],
                "ssh": {"host": "198.51.100.20", "user": "tester"},
            },
            _FailFastSsh(),
        )
        self.assertEqual(len(exec_calls), 1, f"Must fail fast without running detail_cmd: {exec_calls}")
        self.assertIn("-i 1,2,3", exec_calls[0])
        self.assertEqual(rep_fail["status"], "critical")


class TestDrainGuardCasWddmStandbyAndPreemptRefresh(unittest.TestCase):
    def test_cas_pre_resume_blocks_protected_drain_and_passes_expected_prefix(self) -> None:
        resume_calls: list[tuple[str, int, str | None]] = []
        live_reason_box = ["hardware_fault:ecc_uncorrectable"]

        class _CasScheduler:
            def is_available(self) -> bool:
                return True

            def list_nodes(self):
                return [
                    {
                        "name": "node-cas",
                        "gpusTotal": 1,
                        "allocatedGpuIndices": [],
                        "drainedGpus": [{"index": 0, "uuid": "GPU-0", "reason": live_reason_box[0]}],
                    }
                ]

            def list_jobs(self):
                return []

            def drain_gpu(self, node: str, idx: int, reason: str):
                return {"ok": True, "node": node, "index": idx, "reason": reason}

            def resume_gpu(self, node: str, idx: int, *, expected_reason_prefix: str | None = None):
                resume_calls.append((node, idx, expected_reason_prefix))
                return {"ok": True}

        guard = SingleGpuDrainGuard(_CasScheduler())
        stale_snodes = [
            {
                "name": "node-cas",
                "gpusTotal": 1,
                "allocatedGpuIndices": [],
                "drainedGpus": [{"index": 0, "uuid": "GPU-0", "reason": "external_process:alice_pid10"}],
            }
        ]
        idle_gpu = [{"index": 0, "uuid": "GPU-0", "util": 0, "memUsedMiB": 0, "memTotalMiB": 24576, "processes": []}]

        # Stale snapshot says external_process:, but live Slurm now says hardware_fault: -> MUST NOT resume!
        res_blocked = guard.reconcile_node("node-cas", gpus=idle_gpu, slurm_nodes=stale_snodes, slurm_jobs=[])
        self.assertEqual(resume_calls, [])
        self.assertTrue(any("protected_drain_recheck:hardware_fault:" in s["reason"] for s in res_blocked["skipped"]))

        # When live Slurm STILL says external_process: -> resumes AND passes expected_reason_prefix="external_process:"
        live_reason_box[0] = "external_process:alice_pid10"
        res_ok = guard.reconcile_node("node-cas", gpus=idle_gpu, slurm_nodes=stale_snodes, slurm_jobs=[])
        self.assertEqual(resume_calls, [("node-cas", 0, "external_process:")])
        self.assertEqual(res_ok["actions"][0]["action"], "resume")

    def test_wddm_insufficient_permissions_fail_closed(self) -> None:
        # usedMiB=None -> REFUSE exemption even if pmon_available=True
        self.assertFalse(
            _is_windows_wddm_gui_proc(
                {"pid": 4444, "name": "[Insufficient Permissions]", "usedMiB": None, "smPct": 0.0, "memPct": 0.0},
                pmon_available=True,
            )
        )
        # pmon_available=False -> REFUSE exemption even if usedMiB=0
        self.assertFalse(
            _is_windows_wddm_gui_proc(
                {"pid": 4444, "name": "[Insufficient Permissions]", "usedMiB": 0},
                pmon_available=False,
            )
        )
        # Both pmon_available=True AND usedMiB<=500 AND sm/mem<=5% -> exempt
        self.assertTrue(
            _is_windows_wddm_gui_proc(
                {"pid": 4444, "name": "[Insufficient Permissions]", "usedMiB": 0, "smPct": 0.0, "memPct": 0.0},
                pmon_available=True,
            )
        )
        # Explicit desktop whitelist (dwm.exe) with usedMiB=None stays exempt
        self.assertTrue(
            _is_windows_wddm_gui_proc(
                {"pid": 2080, "name": r"C:\Windows\System32\dwm.exe", "usedMiB": None},
                pmon_available=False,
            )
        )

    def test_concurrent_standby_probes_before_slurm_fetch_hygon_standby_and_fault_union(self) -> None:
        event_order: list[str] = []
        active_probes = [0]
        max_concurrent = [0]
        probe_lock = threading.Lock()
        dcu_raw = (FIXTURES_DIR / "hygon_bw1000_hysmi_broken_power.json.txt").read_text(encoding="utf-8")

        class _ConcurrentSsh:
            def exec(self, target, cmd, timeout_s=15.0):
                _ = timeout_s
                host = target.get("host")
                with probe_lock:
                    active_probes[0] += 1
                    max_concurrent[0] = max(max_concurrent[0], active_probes[0])
                time.sleep(0.15)
                try:
                    event_order.append(f"probe:{host}")
                    if host == "198.51.100.31":
                        return {"ok": True, "returncode": 0, "stdout": dcu_raw, "stderr": ""}
                    if "--query-gpu=" in cmd:
                        return {
                            "ok": True,
                            "returncode": 0,
                            "stdout": (
                                "1, GPU-1, NVIDIA RTX 4090, 0, 100, 24576, 30, 450, 38, 20, 1000, P8\n"
                                "2, GPU-2, NVIDIA Quadro P400, 0, 100, 2048, 10, 30, 35, 20, 500, P8\n"
                            ),
                            "stderr": "",
                        }
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": f"{_PS_MARKER}:0\n{_PMON_MARKER}:0\n# gpu pid type sm mem command\n",
                        "stderr": "",
                    }
                finally:
                    with probe_lock:
                        active_probes[0] -= 1

        class _OrderSched:
            def is_available(self) -> bool:
                return True

            def list_nodes(self):
                event_order.append("slurm:list_nodes")
                return [
                    {"name": "n-dcu", "gpusTotal": 3, "allocatedGpuIndices": [], "drainedGpus": [], "state": ["IDLE"]},
                    {"name": "n-nv", "gpusTotal": 2, "allocatedGpuIndices": [], "drainedGpus": [], "state": ["IDLE"]},
                ]

            def list_jobs(self):
                event_order.append("slurm:list_jobs")
                return []

            def drain_gpu(self, *a, **kw):
                return {"ok": True}

            def resume_gpu(self, *a, **kw):
                return {"ok": True}

        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        try:
            store.upsert_node(
                {
                    "id": "n-dcu",
                    "slurmNode": "n-dcu",
                    "provider": "static-ssh",
                    "accelerator": "dcu",
                    "ssh": {"host": "198.51.100.31", "user": "tester"},
                }
            )
            store.upsert_node(
                {
                    "id": "n-nv",
                    "slurmNode": "n-nv",
                    "provider": "static-ssh",
                    "accelerator": "nvidia",
                    "meta": {"gpuCount": 3},
                    "excludedGpus": [0],
                    "gpuFilter": "RTX 4090",
                    "ssh": {"host": "198.51.100.32", "user": "tester"},
                }
            )
            guard = SingleGpuDrainGuard(
                _OrderSched(),
                hardware_fault_gpus={"n-nv": [9]},
                ssh_runner=_ConcurrentSsh(),
            )
            res = guard.reconcile_all(store, require_fresh=True, now_ms=10_000)
            self.assertTrue(res["ok"])
            # Standby probes MUST run concurrently AND a fresh slurm:list_nodes + list_jobs MUST follow!
            self.assertGreaterEqual(max_concurrent[0], 2, f"Expected concurrent standby probes: {event_order}")
            last_probe_idx = max(i for i, ev in enumerate(event_order) if ev.startswith("probe:"))
            last_slurm_nodes_idx = len(event_order) - 1 - event_order[::-1].index("slurm:list_nodes")
            self.assertGreater(last_slurm_nodes_idx, last_probe_idx, event_order)
            self.assertGreater(event_order.index("slurm:list_jobs"), last_probe_idx, event_order)
            # Constructor _init_faults (9) UNIONED with node excludedGpus (0), NOT overwritten!
            self.assertEqual(guard.hardware_fault_gpus["n-nv"], {0, 9})
            # gpuFilter ("RTX 4090") filtered out Quadro P400 on n-nv while keeping excluded GPU 0 + RTX 4090 GPU 1
            snap_after = store.build_snapshot(now_ms=10_000)
            nv_gpus = next(n for n in snap_after["nodes"] if n["id"] == "n-nv")["gpus"]
            self.assertEqual([g["index"] for g in nv_gpus], [0, 1])
            # Hygon DCU standby probe populated all 3 DCUs in store
            dcu_gpus = next(n for n in snap_after["nodes"] if n["id"] == "n-dcu")["gpus"]
            self.assertEqual(len(dcu_gpus), 3)
        finally:
            store.close()

    def test_p1_4_standby_probes_skip_non_slurm_nodes_while_preserving_fresh_slurm_fetch(self) -> None:
        probed_hosts: list[str] = []
        call_order: list[str] = []

        class _TrackingSsh:
            def exec(self, target, cmd, timeout_s=15.0):
                _ = timeout_s
                host = str(target.get("host") or "")
                probed_hosts.append(host)
                call_order.append(f"probe:{host}")
                if "--query-gpu=" in cmd:
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": "0, GPU-0, NVIDIA RTX 4090, 0, 100, 24576, 30, 450, 35, 20, 1000, P8\n",
                        "stderr": "",
                    }
                return {"ok": True, "returncode": 0, "stdout": f"{_PS_MARKER}:0\n{_PMON_MARKER}\n", "stderr": ""}

        class _SlurmOnlySched:
            def is_available(self):
                return True

            def list_nodes(self):
                call_order.append("slurm:list_nodes")
                return [
                    {"name": "n-slurm-stby", "gpusTotal": 1, "allocatedGpuIndices": [], "drainedGpus": [], "state": ["IDLE"]},
                ]

            def list_jobs(self):
                call_order.append("slurm:list_jobs")
                return []

            def drain_gpu(self, *a, **kw):
                return {"ok": True}

            def resume_gpu(self, *a, **kw):
                return {"ok": True}

        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        try:
            # 1 Slurm standby node + 2 non-Slurm on-demand standby nodes (with and without slurmNode field)
            store.upsert_node(
                {
                    "id": "n-slurm-stby",
                    "slurmNode": "n-slurm-stby",
                    "provider": "static-ssh",
                    "accelerator": "nvidia",
                    "ssh": {"host": "198.51.100.51", "user": "tester"},
                }
            )
            store.upsert_node(
                {
                    "id": "n-nonslurm-unattached",
                    "provider": "static-ssh",
                    "accelerator": "nvidia",
                    "ssh": {"host": "198.51.100.52", "user": "tester"},
                }
            )
            store.upsert_node(
                {
                    "id": "n-nonslurm-static-alias",
                    "slurmNode": "n-nonslurm-static-alias",
                    "provider": "static-ssh",
                    "accelerator": "nvidia",
                    "ssh": {"host": "198.51.100.53", "user": "tester"},
                }
            )
            guard = SingleGpuDrainGuard(_SlurmOnlySched(), ssh_runner=_TrackingSsh())
            res = guard.reconcile_all(store, require_fresh=True, now_ms=20_000)
            self.assertTrue(res["ok"])
            # ONLY the Slurm node should ever be SSH-probed!
            self.assertTrue(all(h == "198.51.100.51" for h in probed_hosts), probed_hosts)
            self.assertNotIn("198.51.100.52", probed_hosts)
            self.assertNotIn("198.51.100.53", probed_hosts)
            # Fresh slurm:list_nodes and slurm:list_jobs MUST run after standby probes complete
            last_probe = max(i for i, ev in enumerate(call_order) if ev.startswith("probe:"))
            last_nodes = len(call_order) - 1 - call_order[::-1].index("slurm:list_nodes")
            self.assertGreater(last_nodes, last_probe, call_order)
            self.assertGreater(call_order.index("slurm:list_jobs"), last_probe, call_order)
        finally:
            store.close()

    def test_preemption_force_refresh_prevents_false_drain_of_new_borrower(self) -> None:
        plugin = CudaCheckpointPreemptionPlugin()
        status_calls = [0]

        def _fake_status(ctx, *, force_refresh=False):
            _ = (ctx, force_refresh)
            status_calls[0] += 1
            now_m = time.monotonic()
            with plugin._lock:
                pids = {7777} if status_calls[0] >= 2 else set()
                plugin._cached_pids_by_node = {"node-p": (pids, now_m)}
                plugin._last_pid_refresh_s = now_m
            return {"enabled": True, "nodes": [], "borrowJobs": [], "recentEvents": []}

        with (
            mock.patch.object(plugin, "_resolve_node_entries", return_value=[({"id": "node-p", "slurmNode": "node-p"}, {"enabled": True})]),
            mock.patch.object(plugin, "get_cluster_status", side_effect=_fake_status),
        ):
            # Initial call populates cache with empty PIDs
            first = plugin.get_active_borrower_pids_by_node(None, max_age_s=60.0, force=False)
            self.assertEqual(first, {})
            self.assertEqual(status_calls[0], 1)
            # Non-forced call hits cache (still 1 call)
            second = plugin.get_active_borrower_pids_by_node(None, max_age_s=60.0, force=False)
            self.assertEqual(status_calls[0], 1)
            # Forced call bypasses cache and discovers borrower PID 7777!
            forced = plugin.get_active_borrower_pids_by_node(None, max_age_s=60.0, force=True)
            self.assertEqual(status_calls[0], 2)
            self.assertEqual(forced["node-p"], {7777})

        # Now wire into SingleGpuDrainGuard: stale exempt_pids={} but force-refresh finds PID 7777 -> NO drain!
        drained: list[tuple[str, int, str]] = []

        class _MockSched:
            def is_available(self) -> bool:
                return True

            def list_nodes(self):
                return [{"name": "node-p", "gpusTotal": 1, "allocatedGpuIndices": [], "drainedGpus": []}]

            def list_jobs(self):
                return []

            def drain_gpu(self, node: str, idx: int, reason: str):
                drained.append((node, idx, reason))
                return {"ok": True}

            def resume_gpu(self, *a, **kw):
                return {"ok": True}

        guard = SingleGpuDrainGuard(
            _MockSched(),
            external_threshold=ExternalThresholdPolicy(free_mem_mib=0, free_mem_pct=0),
        )
        res = guard.reconcile_node(
            "node-p",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-P0",
                    "util": 50,
                    "memUsedMiB": 4096,
                    "memTotalMiB": 24576,
                    "processes": [{"pid": 7777, "user": "researcher", "name": "python3", "usedMiB": 4096}],
                }
            ],
            slurm_nodes=_MockSched().list_nodes(),
            slurm_jobs=[],
            exempt_pids=None,
            exempt_pids_refresh_fn=lambda: {7777},
        )
        self.assertEqual(drained, [])
        self.assertTrue(any(s["reason"] == "preempt_borrower_recheck_race" for s in res["skipped"]))


class TestPreemptDaemonHooksAndGateFixes(unittest.TestCase):
    def _make_daemon(self, tmp: Path, **cfg_kw) -> PreemptDaemon:
        defaults = dict(
            node_id="test-preempt",
            enabled_gpus=[0, 1],
            runtime_dir=str(tmp / "run"),
            state_db_path=str(tmp / "state.db"),
            borrow_log_dir=str(tmp / "logs"),
            use_systemd_scope=False,
            allow_root_borrow=True,
            external_confirm_ticks=2,
        )
        defaults.update(cfg_kw)
        return PreemptDaemon(PreemptConfig(**defaults))

    def test_dead_owner_reconciled_across_borrowed_from_owner_and_reclaiming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                daemon.register_owner(job_id="501", gpu_index=0, uid=1000, pid=999999)
                owner = daemon._owners[0]
                owner.pid = 999999
                owner.pid_starttime_ticks = 12345
                owner.lent = True
                owner.checkpointed = True
                daemon._machines[0].state = GpuPreemptState.BORROWED_FROM_OWNER

                # Even when probe fails, poll_once MUST reconcile dead owner in BORROWED_FROM_OWNER!
                with (
                    mock.patch.object(daemon.gpu_probe, "probe", return_value=([], [], False)),
                    mock.patch("rexp.preempt.daemon._pid_matches_starttime", return_value=False),
                ):
                    daemon.poll_once()

                self.assertEqual(daemon._machines[0].state, GpuPreemptState.OWNER_ACTIVE)
                self.assertIsNone(daemon._owners[0].pid)
                self.assertFalse(daemon._owners[0].checkpointed)
                self.assertFalse(daemon._owners[0].lent)

                # Same for RECLAIMING state
                daemon._owners[0].pid = 999998
                daemon._owners[0].pid_starttime_ticks = 54321
                daemon._owners[0].checkpointed = True
                daemon._machines[0].state = GpuPreemptState.RECLAIMING
                with (
                    mock.patch.object(daemon.gpu_probe, "probe", return_value=([], [], False)),
                    mock.patch("rexp.preempt.daemon._pid_matches_starttime", return_value=False),
                ):
                    daemon.poll_once()
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.OWNER_ACTIVE)
                self.assertIsNone(daemon._owners[0].pid)
                self.assertFalse(daemon._owners[0].checkpointed)
            finally:
                daemon.db.close()

    def test_release_owner_rechecks_pid_liveness_after_failed_reclaim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                daemon.register_owner(job_id="502", gpu_index=0, uid=1000, pid=888888)
                owner = daemon._owners[0]
                owner.pid = 888888
                owner.pid_starttime_ticks = 111
                owner.lent = True
                owner.checkpointed = True
                daemon._machines[0].state = GpuPreemptState.BORROWED_FROM_OWNER

                # Alive BEFORE reclaim_gpu, then dies DURING failed reclaim_gpu -> MUST release cleanly!
                alive_seq = iter([True, False])
                with (
                    mock.patch("rexp.preempt.daemon._pid_matches_starttime", side_effect=lambda *_a: next(alive_seq, False)),
                    mock.patch.object(
                        daemon,
                        "reclaim_gpu",
                        return_value={"gpuIndex": 0, "reclaimed": False, "error": "owner_restore_failed"},
                    ),
                ):
                    rel = daemon.release_owner(0, job_id="502")
                self.assertTrue(rel["released"])
                self.assertNotIn(0, daemon._owners)
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.IDLE_FREE)
            finally:
                daemon.db.close()

    def test_borrowed_from_free_evicts_borrower_on_confirmed_external_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s), external_confirm_ticks=2)
            try:
                sm = daemon._ensure_gpu_slot_locked(0)
                sm.state = GpuPreemptState.BORROWED_FROM_FREE
                from rexp.preempt.models import BorrowJobRecord

                job = BorrowJobRecord(
                    borrow_id="brw-ext-1",
                    name="b1",
                    node="test-preempt",
                    gpu_index=0,
                    state=BorrowJobState.RUNNING,
                    command="sleep 60",
                    pid=40001,
                    pid_starttime_ticks=100,
                )
                daemon._borrow_jobs[job.borrow_id] = job
                daemon._active_borrow_by_gpu[0] = job.borrow_id

                reclaim_calls: list[dict[str, object]] = []

                def _fake_reclaim(g_idx, **kw):
                    reclaim_calls.append({"gpu": g_idx, **kw})
                    daemon._active_borrow_by_gpu.pop(g_idx, None)
                    daemon._machines[g_idx].state = GpuPreemptState.IDLE_FREE
                    return {"gpuIndex": g_idx, "reclaimed": True, "state": "IDLE_FREE"}

                probe_ret = (
                    [{"index": 0, "util": 80.0, "memUsedMiB": 4096, "memTotalMiB": 24576, "uuid": "GPU-0"}],
                    [{"gpuIndex": 0, "pid": 55555, "usedMemoryMiB": 4096, "name": "wild.py"}],
                    True,
                )
                with (
                    mock.patch.object(daemon.gpu_probe, "probe", return_value=probe_ret),
                    mock.patch.object(daemon, "_reap_single_borrower_locked", return_value=False),
                    mock.patch.object(daemon, "_borrower_tree_pids", return_value=[40001]),
                    mock.patch("rexp.preempt.daemon._is_slurm_job_pid", return_value=False),
                    mock.patch.object(daemon, "reclaim_gpu", side_effect=_fake_reclaim),
                ):
                    daemon.poll_once()
                    # Tick 1: streak=1 (<2), not yet evicted
                    self.assertEqual(len(reclaim_calls), 0)
                    daemon.poll_once()
                    # Tick 2: confirmed -> borrower evicted & GPU disabled!
                    self.assertEqual(len(reclaim_calls), 1)
                    self.assertTrue(reclaim_calls[0]["terminate_borrower"])
                    self.assertEqual(daemon._machines[0].state, GpuPreemptState.DISABLED)
                    self.assertIn("external_process:pid=55555", daemon._machines[0].disabled_reason or "")
            finally:
                daemon.db.close()

    def test_disallowed_gpu_no_shm_slurm_map_submit_and_atomic_prolog_claim_release_by_job_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            daemon = self._make_daemon(
                tmp,
                enabled_gpus=[0],
                excluded_gpus=[1],
                slurm_to_physical_gpu={3: 0},
            )
            try:
                # Excluded/disallowed GPU 1 MUST get lending_eligible=False and NO shm file!
                reg_disallowed = daemon.register_owner(job_id="601", gpu_index=1, uid=1000)
                self.assertFalse(reg_disallowed["lendingEligible"])
                self.assertEqual(reg_disallowed["shmPath"], "")

                # Atomic PROLOG_CLAIM via control payload
                claim_resp = daemon.handle_control_payload(
                    {
                        "action": "PROLOG_CLAIM",
                        "job_id": "602",
                        "gpu_indices": [3],
                        "uid": 1000,
                        "gpu_count": 1,
                        "nnodes": 1,
                        "reserved_only": True,
                    }
                )
                self.assertTrue(claim_resp["ok"])
                self.assertTrue(claim_resp["data"]["claimed"])
                self.assertEqual(claim_resp["data"]["gpus"][0]["gpuIndex"], 0)
                self.assertFalse(claim_resp["data"]["gpus"][0]["lendingEligible"])
                self.assertEqual(daemon._owners[0].job_id, "602")

                # RELEASE_BY_JOB_ID releases job 602 without needing numeric SLURM_JOB_GPUS
                rel_resp = daemon.handle_control_payload(
                    {"action": "RELEASE_BY_JOB_ID", "job_id": "602", "trigger": "slurm_epilog"}
                )
                self.assertTrue(rel_resp["ok"])
                self.assertTrue(rel_resp["data"]["released"])
                self.assertEqual(rel_resp["data"]["releasedGpus"], [0])
                self.assertNotIn(0, daemon._owners)

                # submit_borrow resolves Slurm GPU 3 -> physical 0 consistently
                with (
                    mock.patch(
                        "rexp.preempt.daemon.check_platform_eligibility",
                        return_value={"eligible": True, "cudaCheckpointAvailable": True, "gateLibAvailable": True, "reason": None},
                    ),
                    mock.patch.object(daemon, "_probe_once_if_needed", return_value=False),
                ):
                    sub = daemon.submit_borrow({"name": "map-job", "command": "echo hi", "gpuIndex": 3})
                    self.assertEqual(sub["gpuIndex"], 0)
                    with self.assertRaises(ValueError):
                        daemon.submit_borrow({"name": "bad-gpu", "command": "echo hi", "gpuIndex": 1})
            finally:
                daemon.db.close()

    def test_p1_2_dead_owner_during_reclaiming_with_active_borrower_keeps_shm_lent_owner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg = PreemptConfig(
                enabled_gpus=[0],
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
            )
            daemon = PreemptDaemon(cfg)
            try:
                shm_dir = tmp / "run" / "shm"
                shm_dir.mkdir(parents=True, exist_ok=True)
                shm_path = str(shm_dir / "owner_job701_gpu0.shm")
                create_shm_file(
                    shm_path,
                    state=REXP_STATE_LENT_OWNER,
                    checkpointed=True,
                    owner_pid=999991,
                    generation=3,
                )
                owner = OwnerRecord(
                    gpu_index=0,
                    job_id="701",
                    uid=1000,
                    pid=999991,
                    pid_starttime_ticks=123456,
                    shm_path=shm_path,
                    lending_eligible=True,
                    lent=True,
                    checkpointed=True,
                )
                borr = BorrowJobRecord(
                    borrow_id="b-live-reclaim",
                    name="live-borrower",
                    node="local",
                    gpu_index=0,
                    state=BorrowJobState.RUNNING,
                    command="python train.py",
                    pid=888881,
                )
                with daemon._lock:
                    sm0 = daemon._ensure_gpu_slot_locked(0)
                    daemon._owners[0] = owner
                    daemon.db.upsert_owner(owner)
                    daemon._borrow_jobs[borr.borrow_id] = borr
                    daemon.db.upsert_borrow_job(borr)
                    daemon._active_borrow_by_gpu[0] = borr.borrow_id
                    sm0.state = GpuPreemptState.RECLAIMING

                probe_ret = (
                    [{"index": 0, "util": 50.0, "memUsedMiB": 2048, "memTotalMiB": 24576, "uuid": "GPU-0"}],
                    [{"gpuIndex": 0, "pid": 888881, "usedMemoryMiB": 2048, "name": "python"}],
                    True,
                )
                with (
                    mock.patch.object(daemon.gpu_probe, "probe", return_value=probe_ret),
                    mock.patch.object(daemon, "_reap_single_borrower_locked", return_value=False),
                    mock.patch.object(daemon, "_borrower_tree_pids", return_value=[888881]),
                    mock.patch("rexp.preempt.daemon._pid_matches_starttime", return_value=False),
                ):
                    daemon.poll_once()

                shm_after = read_shm(shm_path)
                self.assertEqual(shm_after["state"], REXP_STATE_LENT_OWNER)
                self.assertEqual(shm_after["owner_pid"], 0)
                self.assertFalse(bool(shm_after["checkpointed"]))
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.BORROWED_FROM_OWNER)
                self.assertTrue(daemon._owners[0].lent)
                self.assertIsNone(daemon._owners[0].pid)
            finally:
                daemon.db.close()

    def test_gpu_probe_cancel_and_standalone_cli_new_subcommands(self) -> None:
        stop_ev = threading.Event()
        # Spawn a slow python script as probe_bin and verify cancel() unblocks probe() immediately!
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            slow_script = tmp / "slow_probe.py"
            slow_script.write_text("import time; time.sleep(15)\n", encoding="utf-8")
            if sys.platform == "win32":
                wrapper = tmp / "slow_probe.cmd"
                wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{slow_script}" %*\r\n', encoding="utf-8")
            else:
                wrapper = tmp / "slow_probe.sh"
                wrapper.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{slow_script}" "$@"\n', encoding="utf-8")
                wrapper.chmod(0o755)

            probe = GpuProbeBackend(str(wrapper), stop_event=stop_ev)
            t0 = time.monotonic()

            def _trigger_stop() -> None:
                time.sleep(0.25)
                stop_ev.set()
                probe.cancel()

            stopper = threading.Thread(target=_trigger_stop, daemon=True)
            stopper.start()
            _g, _p, ok = probe.probe()
            elapsed = time.monotonic() - t0
            stopper.join(timeout=2.0)
            self.assertFalse(ok)
            self.assertLess(elapsed, 4.0)

        # Verify standalone_cli registers prolog-claim and release-by-job-id
        parser = _build_parser(json_hint=True)
        ns_claim = parser.parse_args(
            ["prolog-claim", "--job-id", "700", "--gpus", "0,1", "--reserved-only", "--json"]
        )
        self.assertEqual(ns_claim.subcommand, "prolog-claim")
        self.assertEqual(ns_claim.job_id, "700")
        self.assertTrue(ns_claim.reserved_only)

        ns_rel = parser.parse_args(["release-by-job-id", "--job-id", "700", "--json"])
        self.assertEqual(ns_rel.subcommand, "release-by-job-id")
        self.assertEqual(ns_rel.job_id, "700")

    def test_gate_c_and_slurm_hook_scripts_static_invariants(self) -> None:
        gate_c = (REPO_ROOT / "rexp" / "preempt" / "c" / "librexp_gpu_gate.c").read_text(encoding="utf-8")
        self.assertIn("#define REXP_UNSUP_SLOTS           64", gate_c)
        self.assertIn("REXP_FOR_16(REXP_EMIT_UNSUP_STUB, 0x3)", gate_c)
        self.assertIn("REXP_FOR_16(REXP_EMIT_UNSUP_STUB_PTR, 0x3)", gate_c)
        self.assertIn("return rexp_wrap_ptr(sym, real_ptr);", gate_c)
        self.assertIn("non-x86_64 architecture", gate_c)
        self.assertNotIn("#warning", gate_c)

        task_prolog = (REPO_ROOT / "tools" / "slurm-preempt" / "task_prolog.sh").read_text(encoding="utf-8")
        self.assertNotIn("${REXP_GATE_LIB", task_prolog)
        self.assertIn("/etc/rexp/preempt.env", task_prolog)
        self.assertIn("/usr/local/lib/rexp/librexp_gpu_gate.so", task_prolog)
        self.assertIn('ENV_UID" = "0"', task_prolog)
        self.assertIn("& 022", task_prolog)

        prolog = (REPO_ROOT / "tools" / "slurm-preempt" / "prolog.sh").read_text(encoding="utf-8")
        self.assertIn("scontrol show job", prolog)
        self.assertIn("container=1", prolog)
        self.assertIn("--reserved-only", prolog)
        self.assertIn("prolog-claim", prolog)
        self.assertNotIn("prolog-claim --help", prolog)
        self.assertIn('CLAIM_RC" -ne 2', prolog)

        epilog = (REPO_ROOT / "tools" / "slurm-preempt" / "epilog.sh").read_text(encoding="utf-8")
        self.assertIn("release-by-job-id", epilog)

        fstab = (REPO_ROOT / "tools" / "slurm-preempt" / "50-rexp-task-prolog.fstab").read_text(encoding="utf-8")
        self.assertIn("/etc/slurm/rexp-preempt/task_prolog_container.sh", fstab)
        self.assertIn("/etc/slurm/rexp-preempt/task_prolog.sh", fstab)

        installer = (REPO_ROOT / "tools" / "slurm-preempt" / "install-preempt-node.sh").read_text(encoding="utf-8")
        self.assertIn("ENROOT_MOUNTS_DIR", installer)
        self.assertIn('"$HOOK_DIR" "$HOOK_DIR"', installer)
        self.assertIn("/etc/rexp/preempt.env", installer)
        self.assertIn('rm -f "$PREEMPT_ENV_FILE"', installer)
        self.assertIn('rm -f "$ENV_DST"', installer)


if __name__ == "__main__":
    unittest.main()
