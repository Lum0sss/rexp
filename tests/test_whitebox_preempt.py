"""White-box unit tests for REXP event-driven transparent GPU borrowing (`rexp/preempt/`)."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from rexp.preempt.guard import (
    check_memory_headroom,
    is_wsl2,
    parse_proc_meminfo,
    read_mem_available_mib,
    read_proc_cgroup_mem_available_mib,
)
from rexp.preempt.models import GpuPreemptState, OwnerRecord, PreemptConfig
from rexp.preempt.monitor import IdleCycleTracker
from rexp.preempt.shm import (
    REXP_GATE_SHM_MAGIC,
    REXP_GATE_SHM_SIZE,
    REXP_GATE_SHM_VERSION,
    REXP_STATE_ACTIVE,
    REXP_STATE_FROZEN_BORROWER,
    REXP_STATE_LENT_OWNER,
    create_shm_file,
    pack_gate_shm,
    read_shm,
    unpack_gate_shm,
    write_shm_state,
)
from rexp.preempt.state_machine import (
    GpuPreemptStateMachine,
    InvalidPreemptTransitionError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_RFC1918_RE = re.compile(
    r"(?<![0-9.])(?:"
    r"10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}|"
    r"192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r")(?![0-9.])"
)


class TestIdleCycleTracker(unittest.TestCase):
    def test_short_dataloader_bursts_never_lend(self) -> None:
        tracker = IdleCycleTracker(min_idle_s=60.0, idle_util_threshold=5.0, swap_amortization_factor=4.0)
        t = 100.0
        for _cycle in range(10):
            # 8 seconds of DataLoader stall (0% GPU util)
            for dt in range(0, 9, 2):
                dec = tracker.update(t + dt, util_pct=0.0, vram_mib=4096.0, owner_pid=1001)
                self.assertFalse(dec.should_lend)
            t += 10.0
            # 12 seconds of busy GPU training
            for dt in range(0, 12, 2):
                dec = tracker.update(t + dt, util_pct=92.0, vram_mib=4096.0, owner_pid=1001)
                self.assertFalse(dec.should_lend)
            t += 12.0
        self.assertGreaterEqual(len(tracker.recent_idle_windows), 5)
        self.assertIsNone(dec.predicted_idle_s)

    def test_continuous_idle_reaches_effective_threshold_and_lends(self) -> None:
        tracker = IdleCycleTracker(min_idle_s=60.0, idle_util_threshold=5.0, swap_amortization_factor=4.0)
        # 2 GiB VRAM -> est_swap_s = 2*(0.625+0.333)+1.5 = 3.417s -> base = max(60, 13.67) = 60.0s
        dec0 = tracker.update(0.0, util_pct=0.0, vram_mib=2048.0, owner_pid=2001)
        self.assertFalse(dec0.should_lend)
        dec59 = tracker.update(59.0, util_pct=2.0, vram_mib=2048.0, owner_pid=2001)
        self.assertFalse(dec59.should_lend)
        dec60 = tracker.update(60.0, util_pct=1.0, vram_mib=2048.0, owner_pid=2001)
        self.assertTrue(dec60.should_lend)
        self.assertGreaterEqual(dec60.idle_streak_s, 60.0)
        # Strictly lending-side only: never carries a proactive return trigger
        self.assertFalse(hasattr(dec60, "should_return"))
        self.assertFalse(hasattr(dec60, "early_return"))

    def test_high_vram_scales_amortization_threshold(self) -> None:
        tracker = IdleCycleTracker(min_idle_s=60.0, swap_amortization_factor=4.0)
        # 24 GiB VRAM -> est_swap_s ~= 24*(0.625+0.3333)+1.5 = 24.5s -> 4x = 98.0s > 60s
        tracker.update(0.0, util_pct=0.0, vram_mib=24576.0, owner_pid=3001)
        dec70 = tracker.update(70.0, util_pct=0.0, vram_mib=24576.0, owner_pid=3001)
        self.assertFalse(dec70.should_lend)
        self.assertGreater(dec70.effective_threshold_s, 90.0)
        dec105 = tracker.update(105.0, util_pct=0.0, vram_mib=24576.0, owner_pid=3001)
        self.assertTrue(dec105.should_lend)

    def test_periodic_long_idle_adapts_threshold_with_safety_floor(self) -> None:
        tracker = IdleCycleTracker(min_idle_s=60.0, swap_amortization_factor=4.0)
        vram = 2048.0  # est_swap_s ~= 3.417s, long_floor = 30.0s
        # Two consistent ~120s idle windows (CV <= 0.35)
        tracker.update(0.0, util_pct=0.0, vram_mib=vram, owner_pid=4001)
        tracker.update(118.0, util_pct=0.0, vram_mib=vram, owner_pid=4001)
        tracker.update(120.0, util_pct=85.0, vram_mib=vram, owner_pid=4001)  # completes 120s idle
        tracker.update(140.0, util_pct=0.0, vram_mib=vram, owner_pid=4001)
        tracker.update(264.0, util_pct=0.0, vram_mib=vram, owner_pid=4001)
        tracker.update(266.0, util_pct=90.0, vram_mib=vram, owner_pid=4001)  # completes 126s idle

        # Third idle phase starts at t=280; median=123s -> 0.25*123 = 30.75s (< 60s base, > 15s floor)
        tracker.update(280.0, util_pct=0.0, vram_mib=vram, owner_pid=4001)
        dec_early = tracker.update(305.0, util_pct=0.0, vram_mib=vram, owner_pid=4001)
        self.assertIsNotNone(dec_early.predicted_idle_s)
        self.assertAlmostEqual(dec_early.predicted_idle_s or 0.0, 123.0, places=1)
        self.assertLess(dec_early.effective_threshold_s, 60.0)
        self.assertGreaterEqual(dec_early.effective_threshold_s, 15.0)
        self.assertFalse(dec_early.should_lend)

        dec_adapted = tracker.update(312.0, util_pct=0.0, vram_mib=vram, owner_pid=4001)
        self.assertTrue(dec_adapted.should_lend)

    def test_reclaim_cooldown_blocks_thrashing_and_pid_change_resets(self) -> None:
        tracker = IdleCycleTracker(min_idle_s=10.0, reclaim_cooldown_s=30.0)
        tracker.update(0.0, util_pct=0.0, vram_mib=1024.0, owner_pid=5001)
        self.assertTrue(tracker.update(12.0, util_pct=0.0, vram_mib=1024.0, owner_pid=5001).should_lend)

        tracker.record_reclaim(15.0)
        tracker.update(16.0, util_pct=0.0, vram_mib=1024.0, owner_pid=5001)
        dec_cool = tracker.update(35.0, util_pct=0.0, vram_mib=1024.0, owner_pid=5001)
        self.assertFalse(dec_cool.should_lend)
        self.assertGreater(dec_cool.cooldown_remaining_s, 0.0)

        dec_after = tracker.update(46.0, util_pct=0.0, vram_mib=1024.0, owner_pid=5001)
        self.assertTrue(dec_after.should_lend)

        # New owner PID resets idle streak
        dec_new = tracker.update(48.0, util_pct=0.0, vram_mib=1024.0, owner_pid=5002)
        self.assertFalse(dec_new.should_lend)
        self.assertEqual(dec_new.idle_streak_s, 0.0)


class TestGuardAndMemoryHeadroom(unittest.TestCase):
    def test_parse_proc_meminfo_and_headroom_boundaries(self) -> None:
        sample = (
            "MemTotal:       263847936 kB\n"
            "MemFree:         12582912 kB\n"
            "MemAvailable:    32768000 kB\n"
            "Buffers:          1048576 kB\n"
            "Cached:          18874368 kB\n"
        )
        parsed = parse_proc_meminfo(sample)
        self.assertEqual(parsed["mem_available_mib"], 32000)
        self.assertEqual(parsed["mem_total_mib"], 263847936 // 1024)

        with tempfile.TemporaryDirectory() as tmp:
            meminfo = Path(tmp) / "meminfo"
            meminfo.write_text(sample, encoding="utf-8")
            self.assertEqual(read_mem_available_mib(meminfo), 32000)

            # required = int(1.5 * 12000) + 8192 = 26192 <= 32000 -> OK
            ok_res = check_memory_headroom(12000, mem_multiplier=1.5, mem_reserve_mib=8192, meminfo_path=meminfo)
            self.assertTrue(ok_res["ok"])
            self.assertEqual(ok_res["requiredMiB"], 26192)

            # Exact boundary: required = 32000 -> OK
            exact = check_memory_headroom(16000, mem_available_mib=32192, mem_multiplier=1.5, mem_reserve_mib=8192)
            self.assertTrue(exact["ok"])
            # 1 MiB short -> rejected
            short = check_memory_headroom(16000, mem_available_mib=32191, mem_multiplier=1.5, mem_reserve_mib=8192)
            self.assertFalse(short["ok"])
            self.assertIn("insufficient_host_mem", short["reason"])

            # Missing meminfo -> fail-closed
            missing = check_memory_headroom(1024, meminfo_path=Path(tmp) / "nonexistent")
            self.assertFalse(missing["ok"])

    def test_wsl2_detection_fuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dxg = Path(tmp) / "dxg"
            ver = Path(tmp) / "version"
            ver.write_text("Linux version 6.8.0-generic (ubuntu)\n", encoding="utf-8")
            self.assertFalse(is_wsl2(dxg_path=dxg, proc_version_path=ver))

            # /dev/dxg present -> WSL2 detected
            dxg.write_bytes(b"")
            self.assertTrue(is_wsl2(dxg_path=dxg, proc_version_path=ver))
            dxg.unlink()

            # /proc/version has microsoft-standard-WSL2 -> WSL2 detected
            ver.write_text("Linux version 5.15.153.1-microsoft-standard-WSL2\n", encoding="utf-8")
            self.assertTrue(is_wsl2(dxg_path=dxg, proc_version_path=ver))

    def test_cgroup_v2_memory_headroom_and_slurm_gpu_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            proc_root = tmp / "proc"
            cg_root = tmp / "cgroup"
            (proc_root / "1234").mkdir(parents=True)
            (proc_root / "1234" / "cgroup").write_text(
                "0::/system.slice/slurmstepd.scope/job_42\n", encoding="utf-8"
            )
            # Parent slice has 16 GiB cap with 4 GiB used -> 12288 MiB left;
            # Leaf job_42 has 8 GiB cap with 2 GiB used -> 6144 MiB left (tighter!)
            slice_dir = cg_root / "system.slice"
            leaf_dir = slice_dir / "slurmstepd.scope" / "job_42"
            leaf_dir.mkdir(parents=True)
            (cg_root / "memory.max").write_text("max\n", encoding="utf-8")
            (cg_root / "memory.current").write_text("0\n", encoding="utf-8")
            (slice_dir / "memory.max").write_text(str(16 * 1024**3), encoding="utf-8")
            (slice_dir / "memory.current").write_text(str(4 * 1024**3), encoding="utf-8")
            (leaf_dir / "memory.max").write_text(str(8 * 1024**3), encoding="utf-8")
            (leaf_dir / "memory.current").write_text(str(2 * 1024**3), encoding="utf-8")

            avail = read_proc_cgroup_mem_available_mib(1234, proc_root=proc_root, cgroup_root=cg_root)
            self.assertEqual(avail, 6144)

            # Unlimited cgroup returns None
            (slice_dir / "memory.max").write_text("max\n", encoding="utf-8")
            (leaf_dir / "memory.max").write_text("max\n", encoding="utf-8")
            self.assertIsNone(read_proc_cgroup_mem_available_mib(1234, proc_root=proc_root, cgroup_root=cg_root))

        cfg = PreemptConfig.from_dict({"slurm_to_physical_gpu": {"0": 1, "1": 2}})
        self.assertEqual(cfg.resolve_physical_gpu(0), 1)
        self.assertEqual(cfg.resolve_physical_gpu(1), 2)
        self.assertEqual(cfg.resolve_physical_gpu(3), 3)


class TestGateShmBinaryLayout(unittest.TestCase):
    def test_pack_unpack_and_in_place_mmap_visibility(self) -> None:
        raw = pack_gate_shm(state=REXP_STATE_LENT_OWNER, checkpointed=True, owner_pid=4242, generation=7)
        self.assertEqual(len(raw), REXP_GATE_SHM_SIZE)
        self.assertEqual(raw[0], REXP_STATE_LENT_OWNER)
        self.assertEqual(raw[1], REXP_GATE_SHM_VERSION)
        self.assertEqual(raw[2], 1)
        self.assertEqual(raw[3], 0)
        self.assertEqual(struct.unpack_from("<I", raw, 4)[0], REXP_GATE_SHM_MAGIC)
        self.assertEqual(struct.unpack_from("<I", raw, 8)[0], 4242)
        self.assertEqual(struct.unpack_from("<I", raw, 12)[0], 7)

        dec = unpack_gate_shm(raw)
        self.assertEqual(dec["state"], REXP_STATE_LENT_OWNER)
        self.assertEqual(dec["checkpointed"], 1)
        self.assertEqual(dec["owner_pid"], 4242)
        self.assertEqual(dec["generation"], 7)

        # Reject bad length / bad magic
        with self.assertRaises(ValueError):
            unpack_gate_shm(b"\x00" * 32)
        with self.assertRaises(ValueError):
            unpack_gate_shm(b"\x00" * 64)

        # In-place state + checkpointed flips preserve inode and are visible immediately through read-only mmap
        with tempfile.TemporaryDirectory() as tmp:
            shm_file = Path(tmp) / "owner.shm"
            create_shm_file(shm_file, state=REXP_STATE_ACTIVE, checkpointed=False, owner_pid=1234, generation=1)
            ino_before = shm_file.stat().st_ino
            with open(shm_file, "rb") as fh:
                mm = mmap.mmap(fh.fileno(), REXP_GATE_SHM_SIZE, access=mmap.ACCESS_READ)
                try:
                    self.assertEqual(mm[0], REXP_STATE_ACTIVE)
                    self.assertEqual(mm[2], 0)
                    write_shm_state(shm_file, REXP_STATE_LENT_OWNER, checkpointed=True)
                    self.assertEqual(mm[0], REXP_STATE_LENT_OWNER)
                    self.assertEqual(mm[2], 1)
                    write_shm_state(shm_file, REXP_STATE_FROZEN_BORROWER, generation=2)
                    self.assertEqual(mm[0], REXP_STATE_FROZEN_BORROWER)
                    self.assertEqual(mm[2], 1)  # preserved when checkpointed=None
                    self.assertEqual(read_shm(shm_file)["generation"], 2)
                    write_shm_state(shm_file, REXP_STATE_ACTIVE, checkpointed=False)
                    self.assertEqual(mm[0], REXP_STATE_ACTIVE)
                    self.assertEqual(mm[2], 0)
                finally:
                    mm.close()
            self.assertEqual(shm_file.stat().st_ino, ino_before)


class TestGpuPreemptStateMachine(unittest.TestCase):
    def test_valid_and_invalid_transitions(self) -> None:
        sm = GpuPreemptStateMachine(gpu_index=0)
        self.assertEqual(sm.state, GpuPreemptState.IDLE_FREE)

        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason="job_start")
        sm.transition(GpuPreemptState.BORROWED_FROM_OWNER, reason="idle_lent")
        self.assertTrue(sm.is_borrowed)

        # Cannot jump directly from BORROWED_FROM_OWNER -> OWNER_ACTIVE without RECLAIMING
        with self.assertRaises(InvalidPreemptTransitionError):
            sm.transition(GpuPreemptState.OWNER_ACTIVE, reason="illegal_skip")

        sm.transition(GpuPreemptState.RECLAIMING, reason="cuda_gate")
        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason="restored")
        sm.transition(GpuPreemptState.IDLE_FREE, reason="epilog")

        # State A: free GPU borrow -> reclaim -> free
        sm.transition(GpuPreemptState.BORROWED_FROM_FREE, reason="dispatch")
        sm.transition(GpuPreemptState.RECLAIMING, reason="prolog")
        sm.transition(GpuPreemptState.IDLE_FREE, reason="reclaimed")

        # DISABLED cannot directly transition to borrowed states
        sm.transition(GpuPreemptState.DISABLED, reason="hardware_fault")
        with self.assertRaises(InvalidPreemptTransitionError):
            sm.transition(GpuPreemptState.BORROWED_FROM_FREE, reason="illegal")

    def test_owner_eligibility_fuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shm = Path(tmp) / "o.shm"
            create_shm_file(shm)
            owner = OwnerRecord(gpu_index=0, job_id="100", uid=1000, pid=999, gpu_count=1, shm_path=str(shm))
            ok, reason = owner.is_lending_eligible()
            self.assertTrue(ok)
            self.assertIsNone(reason)

            # Multi-GPU hard fuse
            owner.gpu_count = 2
            ok, reason = owner.is_lending_eligible()
            self.assertFalse(ok)
            self.assertIn("multi_gpu", reason or "")

            # Unsupported API hard fuse
            owner.gpu_count = 1
            owner.unsupported_flags.add("uvm")
            ok, reason = owner.is_lending_eligible()
            self.assertFalse(ok)
            self.assertIn("unsupported_api:uvm", reason or "")

            # Reserved-only owner hard fuse
            owner.unsupported_flags.clear()
            owner.lending_eligible = False
            ok, reason = owner.is_lending_eligible()
            self.assertFalse(ok)
            self.assertEqual(reason, "reserved_owner_only")


class TestHubPreemptionRemediationWhitebox(unittest.TestCase):
    def test_sse_delivers_preemption_update_and_plugin_statuses_expose_hooks(self) -> None:
        from rexp.hub.kernel.app import create_hub_kernel

        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always", sqlite_path=":memory:", coalesce_ms=50)
        try:
            statuses = kernel.plugin_host.get_plugin_statuses()
            self.assertIn("preemption_hooks", statuses)
            self.assertEqual(len(statuses["preemption_hooks"]), 1)
            self.assertEqual(statuses["preemption_hooks"][0]["status"], "running")

            # Verify MockPreemptionPlugin aligns ownerJobId with MockSlurmSchedulerPlugin (no 4101/4102)
            preempt = kernel.plugin_host.get_active_preemption()
            st = preempt.get_cluster_status(None)
            fl = next(n for n in st["nodes"] if n["nodeId"] == "node-flagship")
            mn = next(n for n in st["nodes"] if n["nodeId"] == "node-main")
            self.assertEqual(fl["gpus"][0]["ownerJobId"], "104")
            self.assertEqual(mn["gpus"][0]["ownerJobId"], "101")

            # Verify check_memory_headroom applies 1.5x multiplier + reserve
            hr = preempt.check_memory_headroom("node-flagship", 10000)
            self.assertEqual(hr["requiredMiB"], int(1.5 * 10000) + 8192)
            self.assertEqual(hr["memMultiplier"], 1.5)

            # Verify SseHub subscribes to "preemption:update" and emits updated snapshot frame
            client = kernel.sse_hub.subscribe()
            try:
                # Drain initial snapshot + plugins frames
                _, f1 = client.get_frame(timeout=1.0)
                _, f2 = client.get_frame(timeout=1.0)
                self.assertIsNotNone(f1)
                self.assertIsNotNone(f2)

                kernel.store.update_preemption_state(
                    "node-flagship",
                    {"3": {"state": "BORROWED_FROM_FREE", "borrowerJobId": "brw-sse-1"}},
                )
                alive, frame = client.get_frame(timeout=2.0)
                self.assertTrue(alive)
                self.assertIsNotNone(frame)
                decoded = (frame or b"").decode("utf-8")
                self.assertIn("event: snapshot", decoded)
                self.assertIn("brw-sse-1", decoded)
            finally:
                kernel.sse_hub.unsubscribe(client)
        finally:
            kernel.stop()

    def test_remote_preemption_error_mapping_stdin_and_stale_overlay_clear(self) -> None:
        import json as _json
        from types import SimpleNamespace
        from rexp.hub.kernel.store import TelemetryStore
        from rexp.hub.plugins.schedulers.preemption import CudaCheckpointPreemptionPlugin

        recorded_calls: list[dict[str, object]] = []

        class _FakeRunner:
            def __init__(self) -> None:
                self.next_resp: dict[str, object] = {"returncode": 0, "stdout": "{}", "stderr": ""}

            def exec(self, target, cmd, *, timeout_s=20.0, stdin_data=None):
                recorded_calls.append({"target": target, "cmd": cmd, "stdin_data": stdin_data})
                return dict(self.next_resp)

        store = TelemetryStore(sqlite_path=":memory:")
        try:
            store.upsert_node(
                {
                    "id": "remote-gpu-1",
                    "provider": "static-ssh",
                    "slurmNode": "remote-gpu-1",
                    "os": "linux",
                    "ssh": {"alias": "remote-gpu-1"},
                    "preemption": {"enabled": True},
                }
            )
            store.update_gpus(
                "remote-gpu-1",
                [{"index": 0, "uuid": "GPU-R-0", "name": "RTX 4090", "util": 0, "memUsedMiB": 0, "memTotalMiB": 24576}],
            )
            runner = _FakeRunner()
            ctx = SimpleNamespace(store=store, ssh_runner=runner, registry=None)
            plugin = CudaCheckpointPreemptionPlugin(ctx_provider=lambda: ctx)

            # 1. Healthy status populates overlay and activeBorrowerPids
            runner.next_resp = {
                "returncode": 0,
                "stdout": _json.dumps(
                    {
                        "nodeId": "remote-gpu-1",
                        "available": True,
                        "memAvailableMiB": 64000,
                        "memReserveMiB": 8192,
                        "memMultiplier": 1.5,
                        "activeBorrowerPids": [7777, 7778],
                        "gpus": [{"index": 0, "state": "BORROWED_FROM_FREE", "borrowerJobId": "brw-r1"}],
                        "borrowJobs": [],
                        "recentEvents": [],
                    }
                ),
                "stderr": "",
            }
            st = plugin.get_cluster_status(ctx, force_refresh=True)
            self.assertTrue(st["nodes"][0]["available"])
            self.assertEqual(store.runtime["remote-gpu-1"]["gpuPreemption"]["0"]["borrowerJobId"], "brw-r1")
            self.assertEqual(plugin.get_active_borrower_pids_by_node(ctx)["remote-gpu-1"], {7777, 7778})

            # 2. Transient SSH timeout clears stale Monitor overlay, but preserves cached activeBorrowerPids for DrainGuard!
            runner.next_resp = {"returncode": 255, "stdout": "", "stderr": "ssh: connect timed out"}
            st_fail = plugin.get_cluster_status(ctx, force_refresh=True)
            self.assertFalse(st_fail["nodes"][0]["available"])
            self.assertEqual(store.runtime["remote-gpu-1"]["gpuPreemption"], {})
            self.assertEqual(plugin.get_active_borrower_pids_by_node(ctx)["remote-gpu-1"], {7777, 7778})

            # 3. Remote SUBMIT_BORROW passes JSON via stdin (--json-stdin) so env secrets NEVER appear in argv!
            runner.next_resp = {
                "returncode": 0,
                "stdout": _json.dumps({"borrowId": "brw-r2", "name": "sec-job", "state": "QUEUED"}),
                "stderr": "",
            }
            recorded_calls.clear()
            plugin.submit_borrow(
                ctx,
                {
                    "name": "sec-job",
                    "command": "-leading-dash-cmd --flag",
                    "node": "remote-gpu-1",
                    "env": {"MY_VAL": "super_secret_val"},
                },
                user="bob",
            )
            submit_call = recorded_calls[0]
            self.assertIn("--json-stdin", str(submit_call["cmd"]))
            self.assertNotIn("super_secret_val", str(submit_call["cmd"]))
            self.assertNotIn("-leading-dash-cmd", str(submit_call["cmd"]))
            stdin_obj = _json.loads(str(submit_call["stdin_data"]))
            self.assertEqual(stdin_obj["env"]["MY_VAL"], "super_secret_val")
            self.assertEqual(stdin_obj["command"], "-leading-dash-cmd --flag")

            # 4. Structured JSON CLI errors map cleanly to ValueError (400), KeyError (404), PermissionError (403)
            for code, exc_cls in (
                ("INVALID_ARGS", ValueError),
                ("NOT_FOUND", KeyError),
                ("FORBIDDEN", PermissionError),
                ("TRANSPORT_ERROR", RuntimeError),
            ):
                runner.next_resp = {
                    "returncode": 1,
                    "stdout": _json.dumps({"ok": False, "code": code, "error": f"err_{code}"}),
                    "stderr": "",
                }
                with self.assertRaises(exc_cls):
                    plugin.reclaim_gpu(ctx, "remote-gpu-1", 0)
        finally:
            store.close()

    def test_daemon_shm_path_escape_and_root_privilege_drop_fail_closed(self) -> None:
        from rexp.preempt.daemon import PreemptDaemon

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            gate_dummy = tmp / "librexp_gpu_gate.so"
            gate_dummy.write_bytes(b"\x7fELF")
            cfg = PreemptConfig(
                node_id="wb-node",
                enabled_gpus=[0],
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                cuda_checkpoint_bin=str(gate_dummy),
                gate_lib_path=str(gate_dummy),
                use_systemd_scope=False,
            )
            daemon = PreemptDaemon(cfg)
            try:
                # Arbitrary shm_path outside shm_dir MUST be rejected with PermissionError
                with self.assertRaises(PermissionError):
                    daemon._validate_owner_shm_path(str(tmp / "escape.shm"))
                with self.assertRaises(PermissionError):
                    daemon._validate_owner_shm_path(str(cfg.shm_dir / ".." / "escape.shm"))
                ok_shm = daemon._validate_owner_shm_path(str(cfg.shm_dir / "job_1_gpu0.shm"))
                self.assertEqual(Path(ok_shm).parent.resolve(), cfg.shm_dir.resolve())

                # Simulated root effective_uid=0 (allow_root_borrow == False) MUST fail closed on root/missing user
                if os.name == "posix":
                    with self.assertRaises(PermissionError):
                        daemon._resolve_borrow_posix_account("root", effective_uid=0)
                    with self.assertRaises(PermissionError):
                        daemon._resolve_borrow_posix_account("nonexistent_user_xyz_9999", effective_uid=0)
            finally:
                daemon.db.close()


class TestRound2And3PreemptFixesWhitebox(unittest.TestCase):
    """Zero-mock white-box & real-process regression tests for Round-2 & Round-3 audit fixes."""

    def test_embedded_fake_gpu_probes_parse_cleanly_with_ast(self) -> None:
        import ast
        import importlib.util

        for rel_path, attr_name in (
            ("tests/test_integration_preempt_gate_and_daemon.py", "_FAKE_GPU_PROBE_PY"),
            ("tests/test_preempt_complex_scenarios.py", "_COMPLEX_PROBE_PY"),
        ):
            mod_path = REPO_ROOT / rel_path
            spec = importlib.util.spec_from_file_location(f"probe_ast_{attr_name}", mod_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            src = getattr(mod, attr_name)
            self.assertIsInstance(src, str)
            tree = ast.parse(src)
            self.assertIsNotNone(tree)

    def test_reclaim_owner_restore_failed_maps_503_and_error_codes_separated(self) -> None:
        import json as _json
        import socket as _socket
        import sys as _sys
        import threading as _threading
        from typer.testing import CliRunner

        from rexp.cli.preempt import preempt_app
        from rexp.hub.plugins.modules.preemption import PreemptionModulePlugin, _map_preempt_error
        from rexp.hub.plugins.schedulers.preemption import OwnerRestoreFailedError
        from rexp.hub.kernel.host import RouteError

        # 1. Real Unix socket server (on Linux/POSIX) proves `rexp preempt reclaim --json` exits 1 on owner_restore_failed
        if hasattr(_socket, "AF_UNIX") and _sys.platform != "win32":
            with tempfile.TemporaryDirectory() as tmp_s:
                sock_path = Path(tmp_s) / "ctrl.sock"
                srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
                srv.bind(str(sock_path))
                srv.listen(2)

                def _serve_once() -> None:
                    try:
                        conn, _ = srv.accept()
                        with conn:
                            conn.recv(4096)
                            reply = {
                                "ok": True,
                                "data": {
                                    "node": "n0",
                                    "gpuIndex": 0,
                                    "reclaimed": False,
                                    "durationMs": 42,
                                    "state": GpuPreemptState.BORROWED_FROM_OWNER.value,
                                    "error": "owner_restore_failed",
                                },
                            }
                            conn.sendall((_json.dumps(reply) + "\n").encode("utf-8"))
                    finally:
                        srv.close()

                t = _threading.Thread(target=_serve_once, daemon=True)
                t.start()
                runner = CliRunner()
                res = runner.invoke(preempt_app, ["reclaim", "--gpu", "0", "--socket", str(sock_path), "--json"])
                t.join(timeout=5.0)
                self.assertEqual(res.exit_code, 1)
                payload = _json.loads(res.stdout)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["code"], "OWNER_RESTORE_FAILED")
                self.assertEqual(payload["error"], "owner_restore_failed")
                self.assertEqual(payload["data"]["gpuIndex"], 0)

        # 2. _map_preempt_error cleanly separates FORBIDDEN vs FORBIDDEN_LOG_PATH and maps OWNER_RESTORE_FAILED -> 503
        err_restore = _map_preempt_error(OwnerRestoreFailedError("owner_restore_failed"))
        self.assertEqual(err_restore.status, 503)
        self.assertEqual(err_restore.code, "OWNER_RESTORE_FAILED")
        err_perm = _map_preempt_error(PermissionError("Refused to run borrower as root"))
        self.assertEqual(err_perm.status, 403)
        self.assertEqual(err_perm.code, "FORBIDDEN")
        err_log = _map_preempt_error(PermissionError("logPath must reside under /var/log/rexp-preempt"))
        self.assertEqual(err_log.status, 403)
        self.assertEqual(err_log.code, "FORBIDDEN_LOG_PATH")

        # 3. Hub module reclaim route raises 503 OWNER_RESTORE_FAILED when hook returns error="owner_restore_failed"
        routes: dict[str, object] = {}

        class _Router:
            def get(self, path: str, fn: object) -> None:
                routes[f"GET {path}"] = fn

            def post(self, path: str, fn: object) -> None:
                routes[f"POST {path}"] = fn

        class _Store:
            def __init__(self) -> None:
                self.events: list[dict[str, object]] = []

            def record_event(self, **kw: object) -> None:
                self.events.append(dict(kw))

        class _RestoreFailHook:
            def reclaim_gpu(self, _ctx: object, _node: str, _gpu: int, *, reason: str = "") -> dict[str, object]:
                return {
                    "node": "n0",
                    "gpuIndex": 0,
                    "reclaimed": False,
                    "durationMs": 15,
                    "state": "BORROWED_FROM_OWNER",
                    "error": "owner_restore_failed",
                }

        class _Ctx:
            store = _Store()

            def get_preemption(self) -> _RestoreFailHook:
                return _RestoreFailHook()

        class _AdminUser:
            role = "admin"
            user_id = "admin"

        PreemptionModulePlugin().register_routes(_Router(), _Ctx())
        reclaim_handler = routes["POST /api/preemption/reclaim"]
        assert callable(reclaim_handler)
        with self.assertRaises(RouteError) as cm:
            reclaim_handler({"user": _AdminUser(), "body": {"node": "n0", "gpuIndex": 0}})
        self.assertEqual(cm.exception.status, 503)
        self.assertEqual(cm.exception.code, "OWNER_RESTORE_FAILED")

    def test_real_checkpoint_script_suspend_abort_and_register_owner_fail_closed(self) -> None:
        import sys as _sys
        from rexp.preempt.daemon import PreemptDaemon
        from rexp.preempt.models import BorrowJobRecord, BorrowJobState

        if _sys.platform != "linux":
            return

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            state_file = tmp / "driver_state.txt"
            mode_file = tmp / "ckpt_mode.txt"
            state_file.write_text("checkpointed\n", encoding="utf-8")
            mode_file.write_text("fail_ckpt_stays_checkpointed\n", encoding="utf-8")
            ckpt_script = tmp / "real_ckpt.py"
            ckpt_script.write_text(
                f"#!{_sys.executable}\n"
                "import sys\n"
                "from pathlib import Path\n"
                f"sf = Path({str(state_file)!r})\n"
                f"mf = Path({str(mode_file)!r})\n"
                "args = sys.argv[1:]\n"
                "mode = mf.read_text().strip()\n"
                "if '--get-state' in args:\n"
                "    print(sf.read_text().strip())\n"
                "    sys.exit(0)\n"
                "action = args[args.index('--action') + 1] if '--action' in args else ''\n"
                "if action == 'restore':\n"
                "    sys.stderr.write('simulated restore failure\\n')\n"
                "    sys.exit(1)\n"
                "if action == 'lock':\n"
                "    sf.write_text('locked\\n')\n"
                "    sys.exit(0)\n"
                "if action == 'checkpoint':\n"
                "    if mode == 'fail_ckpt_stays_checkpointed':\n"
                "        sf.write_text('checkpointed\\n')\n"
                "    sys.stderr.write('simulated checkpoint error\\n')\n"
                "    sys.exit(1)\n"
                "if action == 'unlock':\n"
                "    if sf.read_text().strip() == 'locked':\n"
                "        sf.write_text('running\\n')\n"
                "        sys.exit(0)\n"
                "    sys.exit(1)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            ckpt_script.chmod(0o755)
            gate_dummy = tmp / "librexp_gpu_gate.so"
            gate_dummy.write_bytes(b"\x7fELF")
            meminfo = tmp / "meminfo"
            meminfo.write_text("MemTotal: 262144000 kB\nMemAvailable: 200000000 kB\n", encoding="utf-8")

            cfg = PreemptConfig(
                node_id="wb-ckpt",
                enabled_gpus=[0],
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                cuda_checkpoint_bin=str(ckpt_script),
                gate_lib_path=str(gate_dummy),
                meminfo_path=str(meminfo),
                mem_reserve_mib=0,
                use_systemd_scope=False,
                skip_gate_maps_check=True,
            )
            daemon = PreemptDaemon(cfg)
            try:
                daemon._platform_check = {"eligible": True, "reason": None}
                # 1. register_owner MUST fail closed and refuse overwriting checkpointed owner when restore fails
                old_shm = cfg.shm_dir / "old_owner.shm"
                create_shm_file(old_shm, state=REXP_STATE_LENT_OWNER, checkpointed=True, owner_pid=os.getpid())
                old_owner = OwnerRecord(
                    gpu_index=0,
                    job_id="old-900",
                    uid=os.getuid(),
                    pid=os.getpid(),
                    shm_path=str(old_shm),
                    lent=True,
                    checkpointed=True,
                )
                daemon._owners[0] = old_owner
                daemon._machines[0].state = GpuPreemptState.BORROWED_FROM_OWNER
                daemon.db.upsert_owner(old_owner)
                with self.assertRaisesRegex(RuntimeError, "owner_restore_failed"):
                    daemon.register_owner(job_id="new-901", gpu_index=0, uid=os.getuid())
                self.assertEqual(daemon._owners[0].job_id, "old-900")
                self.assertEqual(read_shm(old_shm)["state"], REXP_STATE_LENT_OWNER)
                self.assertEqual(read_shm(old_shm)["checkpointed"], 1)

                # 2. suspend() error where driver stayed checkpointed -> MUST keep shm LENT_OWNER(checkpointed=1)!
                owner_shm = cfg.shm_dir / "lend_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE, checkpointed=False, owner_pid=os.getpid(), generation=1)
                owner = OwnerRecord(
                    gpu_index=0,
                    job_id="job-lend-1",
                    uid=os.getuid(),
                    pid=os.getpid(),
                    shm_path=str(owner_shm),
                    generation=1,
                    vram_mib=128,
                    lending_eligible=True,
                )
                daemon._owners[0] = owner
                daemon._machines[0].state = GpuPreemptState.OWNER_ACTIVE
                daemon._live_procs[0] = [{"pid": os.getpid(), "usedMiB": 128}]
                state_file.write_text("running\n", encoding="utf-8")
                mode_file.write_text("fail_ckpt_stays_checkpointed\n", encoding="utf-8")
                borr = BorrowJobRecord(
                    borrow_id="brw-q",
                    name="q",
                    node="wb-ckpt",
                    gpu_index=0,
                    state=BorrowJobState.QUEUED,
                    command="echo hi",
                    log_path=str(tmp / "logs" / "q.log"),
                )
                daemon._borrow_jobs[borr.borrow_id] = borr
                ok = daemon._try_lend_owner_gpu_locked(0, owner)
                self.assertFalse(ok)
                shm_now = read_shm(owner_shm)
                self.assertEqual(shm_now["state"], REXP_STATE_LENT_OWNER)
                self.assertEqual(shm_now["checkpointed"], 1)
                self.assertGreater(shm_now["generation"], 1)
                self.assertTrue(owner.lent)
                self.assertTrue(owner.checkpointed)
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.BORROWED_FROM_OWNER)
                self.assertTrue(any(e.event == "OWNER_SUSPEND_UNCERTAIN" for e in daemon.db.list_events(limit=10)))

                # 3. suspend() error where driver stayed locked -> unlock + verify running -> safe to clear shm=ACTIVE(0)
                owner.lent = False
                owner.checkpointed = False
                daemon._machines[0].state = GpuPreemptState.OWNER_ACTIVE
                write_shm_state(owner_shm, REXP_STATE_ACTIVE, checkpointed=False)
                state_file.write_text("running\n", encoding="utf-8")
                mode_file.write_text("fail_ckpt_stays_locked\n", encoding="utf-8")
                ok2 = daemon._try_lend_owner_gpu_locked(0, owner)
                self.assertFalse(ok2)
                shm_after = read_shm(owner_shm)
                self.assertEqual(shm_after["state"], REXP_STATE_ACTIVE)
                self.assertEqual(shm_after["checkpointed"], 0)
                self.assertFalse(owner.lent)
                self.assertFalse(owner.checkpointed)

                # 4. _terminate_borrower_tree MUST be a safe no-op when host boot_id changed (reboot safety!)
                old_boot_job = BorrowJobRecord(
                    borrow_id="brw-old-boot",
                    name="old-boot",
                    node="wb-ckpt",
                    gpu_index=0,
                    state=BorrowJobState.RUNNING,
                    command="echo hi",
                    pid=os.getpid(),
                    pgid=os.getpgrp(),
                    boot_id="00000000-0000-0000-0000-000000000000",
                )
                daemon._terminate_borrower_tree(old_boot_job)
            finally:
                daemon.db.close()

    def test_systemd_borrow_argv_env_file_no_secrets_and_no_expand(self) -> None:
        from rexp.preempt.daemon import _build_systemd_borrow_argv, _format_borrow_launch_script

        script_text = _format_borrow_launch_script(
            {
                "APP_TOKEN": "tok'with spaces;id",
                "REXP_BORROW_ID": "brw-sysd-1",
                "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128,expandable_segments:False",
            },
            "echo $APP_TOKEN && python train.py",
        )
        self.assertIn("APP_TOKEN=", script_text)
        self.assertIn("REXP_BORROW_ID=brw-sysd-1", script_text)
        self.assertIn("expandable_segments:False", script_text)
        self.assertIn("exec /bin/sh -c", script_text)

        argv = _build_systemd_borrow_argv(
            scope_base="rexp-borrow-brw-sysd-1",
            gpu_index=0,
            command="echo $APP_TOKEN && python train.py",
            env_file="/run/rexp-preempt/env/borrow_brw-sysd-1.sh",
            setpriv_bin="/usr/bin/setpriv",
            uid=1001,
            gid=1001,
        )
        self.assertEqual(argv[0], "systemd-run")
        self.assertIn("--scope", argv)
        # Must NOT require systemd >=254 --expand-environment=no (breaks Ubuntu 22.04 systemd 249!)
        self.assertFalse(any(a.startswith("--expand-environment") for a in argv), argv)
        self.assertFalse(any(a.startswith("--setenv=") for a in argv), f"Secrets leaked in argv: {argv}")
        self.assertNotIn("$", " ".join(argv), f"Shell expansion risk in systemd-run argv: {argv}")
        self.assertNotIn("tok'with spaces;id", " ".join(argv))
        self.assertIn("/usr/bin/setpriv", argv)
        self.assertIn("--reuid=1001", argv)
        self.assertIn("--regid=1001", argv)
        self.assertIn("--clear-groups", argv)
        self.assertIn("--no-new-privs", argv)
        self.assertEqual(argv[-2:], ["/bin/sh", "/run/rexp-preempt/env/borrow_brw-sysd-1.sh"])

    def test_auto_requeue_false_strings_blocked_env_and_mock_topology(self) -> None:
        from rexp.hub.plugins.schedulers.preemption import MockPreemptionPlugin
        from rexp.preempt.daemon import sanitize_borrow_env

        for bad_key in ("DBUS_SYSTEM_BUS_ADDRESS", "GCONV_PATH", "LOCPATH", "LD_PROFILE"):
            with self.assertRaises(ValueError):
                sanitize_borrow_env({bad_key: "/tmp/evil"})

        mock_preempt = MockPreemptionPlugin()
        st = mock_preempt.get_cluster_status(None)
        fl = next(n for n in st["nodes"] if n["nodeId"] == "node-flagship")
        mn = next(n for n in st["nodes"] if n["nodeId"] == "node-main")
        mx = next(n for n in st["nodes"] if n["nodeId"] == "node-mixed-a")

        self.assertEqual(fl["gpus"][0]["state"], GpuPreemptState.BORROWED_FROM_OWNER.value)
        self.assertEqual(fl["gpus"][0]["ownerJobId"], "104")
        self.assertEqual(fl["gpus"][1]["state"], GpuPreemptState.DISABLED.value)
        self.assertEqual(fl["gpus"][1]["disabledReason"], "external_process:dave_pid20109")
        self.assertEqual(fl["gpus"][2]["state"], GpuPreemptState.OWNER_ACTIVE.value)
        self.assertEqual(fl["gpus"][2]["ownerJobId"], "102")
        self.assertEqual(fl["gpus"][2]["ownerPid"], 20102)
        self.assertEqual(fl["gpus"][3]["state"], GpuPreemptState.IDLE_FREE.value)

        self.assertEqual(mn["gpus"][4]["state"], GpuPreemptState.IDLE_FREE.value)
        self.assertEqual(mn["gpus"][5]["state"], GpuPreemptState.DISABLED.value)
        self.assertEqual(mn["gpus"][5]["disabledReason"], "external_process:alice_pid18204")
        self.assertEqual(mx["gpus"][1]["state"], GpuPreemptState.DISABLED.value)
        self.assertEqual(st["recentEvents"][0]["trigger"], "slurm_prolog")
        self.assertIsNone(st["recentEvents"][0]["ownerJobId"])

        for raw_val in ("false", "0", "no"):
            sub = mock_preempt.submit_borrow(
                None,
                {"name": f"ar-{raw_val}", "command": "echo ok", "node": "node-main", "gpuIndex": 6, "autoRequeue": raw_val},
                user="tester",
            )
            self.assertFalse(sub["job"]["autoRequeue"])
            mock_preempt.cancel_borrow(None, sub["borrowId"], node="node-main")

    def test_slurm_cgroup_policy_store_dedupe_and_static_artifacts(self) -> None:
        from rexp.hub.kernel.event_bus import EventBus
        from rexp.hub.kernel.store import TelemetryStore
        from rexp.preempt.daemon import _select_verified_slurm_job_id

        # 1. Slurm cgroup policy forbids environ fallback when host has Slurm cgroups
        from rexp.preempt.daemon import _is_cuda_not_initialized_error

        self.assertTrue(_is_cuda_not_initialized_error(RuntimeError('Error getting process state for process ID 1: "initialization error"')))
        self.assertFalse(_is_cuda_not_initialized_error(RuntimeError("permission denied")))
        self.assertIsNone(_select_verified_slurm_job_id(None, "forged-123", host_has_slurm_cgroup=True))
        self.assertEqual(_select_verified_slurm_job_id("real-456", "forged-123", host_has_slurm_cgroup=True), "real-456")
        self.assertEqual(_select_verified_slurm_job_id(None, "ci-789", host_has_slurm_cgroup=False), "ci-789")

        # 2. TelemetryStore.update_preemption_state only emits preemption:update when overlay actually changes
        bus = EventBus()
        emitted: list[dict[str, object]] = []
        bus.on("preemption:update", lambda ev: emitted.append(dict(ev)))
        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
        try:
            store.upsert_node({"id": "n0", "name": "N0", "provider": "mock", "os": "linux", "accelerator": "nvidia"})
            overlay = {"0": {"state": "IDLE_FREE"}}
            store.update_preemption_state("n0", overlay)
            store.update_preemption_state("n0", overlay)
            self.assertEqual(len(emitted), 1)
            store.update_preemption_state("n0", {"0": {"state": "BORROWED_FROM_FREE", "borrowerJobId": "b1"}})
            self.assertEqual(len(emitted), 2)
        finally:
            store.close()

        # 2b. Standby DrainGuard probe returns store-decorated GPUs (with processes & BORROWED_FROM_FREE overlay)
        #     so active borrowers on free GPUs in on-demand standby are NEVER drained as external_process:unknown_pid0!
        from rexp.hub.plugins.collectors.nvidia_smi import _PS_MARKER
        from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard

        class _StandbyRunner:
            def exec(self, _ssh: object, cmd: str, timeout_s: float = 10.0) -> dict[str, object]:
                _ = timeout_s
                if "--query-gpu=" in cmd:
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": "0, GPU-STBY-0, Tesla V100-SXM2-32GB, 45, 2048, 32768, 120, 300, 50, 30, 1200, P0\n",
                        "stderr": "",
                    }
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": f"GPU-STBY-0, 44444, python, 1800\n{_PS_MARKER}:0\n44444 arc\n",
                    "stderr": "",
                }

        class _NoopSched:
            def __init__(self) -> None:
                self.drains: list[tuple[str, int, str]] = []

            def is_available(self) -> bool:
                return True

            def list_nodes(self) -> list[dict[str, object]]:
                return [{"name": "stby-node", "gpusTotal": 1, "drainedGpus": [], "state": ["IDLE"], "features": []}]

            def list_jobs(self) -> list[dict[str, object]]:
                return []

            def drain_gpu(self, node: str, idx: int, reason: str) -> dict[str, object]:
                self.drains.append((node, idx, reason))
                return {"ok": True}

            def resume_gpu(self, node: str, idx: int) -> dict[str, object]:
                return {"ok": True}

        stby_store = TelemetryStore(sqlite_path=":memory:")
        try:
            stby_store.upsert_node(
                {
                    "id": "stby-node",
                    "name": "Standby Node",
                    "slurmNode": "stby-node",
                    "provider": "ssh",
                    "os": "linux",
                    "accelerator": "nvidia",
                    "ssh": {"host": "stby-node"},
                }
            )
            stby_store.update_preemption_state("stby-node", {"0": {"state": "BORROWED_FROM_FREE", "borrowerJobId": "b-stby"}})
            sched_stby = _NoopSched()
            dg = SingleGpuDrainGuard(sched_stby, ssh_runner=_StandbyRunner())
            dg_res = dg.reconcile_all(stby_store, require_fresh=True, exempt_pids_by_node={"stby-node": {44444}})
            self.assertTrue(dg_res["ok"])
            self.assertEqual(sched_stby.drains, [], f"Standby DrainGuard falsely drained borrower GPU: {sched_stby.drains}")
            self.assertEqual(dg_res["results"][0]["gpuOwners"]["0"]["source"], "preempt_borrower")
            self.assertEqual(dg_res["results"][0]["gpuOwners"]["0"]["pids"], [44444])
        finally:
            stby_store.close()

        # 3. Static verification of systemd unit, bash hooks, gate C aligned(4)+generation, stress harness UID
        svc = (REPO_ROOT / "tools" / "slurm-preempt" / "rexp-preemptd.service").read_text(encoding="utf-8")
        self.assertIn("RuntimeDirectoryPreserve=yes", svc)
        self.assertIn("ExecStopPost=-/bin/rm -f /run/rexp-preempt/control.sock /run/rexp-preempt/gate.sock", svc)
        prolog = (REPO_ROOT / "tools" / "slurm-preempt" / "prolog.sh").read_text(encoding="utf-8")
        self.assertIn("rexp-borrow-*.scope", prolog)
        self.assertIn("TRANSPORT_ERROR", prolog)
        self.assertIn("systemctl kill --signal=SIGKILL", prolog)
        installer = (REPO_ROOT / "tools" / "slurm-preempt" / "install-preempt-node.sh").read_text(encoding="utf-8")
        self.assertIn("--borrow-user", installer)
        self.assertIn("default_borrow_user", installer)
        gate_c = (REPO_ROOT / "rexp" / "preempt" / "c" / "librexp_gpu_gate.c").read_text(encoding="utf-8")
        self.assertIn("aligned(4)", gate_c)
        self.assertIn("g_sticky_failopen_gen", gate_c)
        stress = (REPO_ROOT / "tools" / "live_preempt_stress.py").read_text(encoding="utf-8")
        self.assertIn('"SLURM_JOB_UID"', stress)


class TestM2BPreemptAndPackagingHardening(unittest.TestCase):
    def test_m2b_release_physical_index_no_double_translation(self) -> None:
        """P1 regression: RELEASE only translates slurm_to_physical_gpu when trigger starts with 'slurm'."""
        from rexp.preempt.daemon import PreemptDaemon

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg = PreemptConfig(
                node_id="wb-map",
                enabled_gpus=[1, 2],
                slurm_to_physical_gpu={0: 1, 1: 2},
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                use_systemd_scope=False,
            )
            daemon = PreemptDaemon(cfg)
            try:
                r1 = daemon.handle_control_payload(
                    {"action": "REGISTER_OWNER", "job_id": "job-101", "gpu_index": 0, "uid": 1000}
                )
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["data"]["gpuIndex"], 1)

                r2 = daemon.handle_control_payload(
                    {"action": "REGISTER_OWNER", "job_id": "job-102", "gpu_index": 1, "uid": 1000}
                )
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["data"]["gpuIndex"], 2)

                # Hub restore_job_gpu sends physical index 1 with no 'slurm*' trigger -> MUST NOT double-translate 1 -> 2!
                rel_phys = daemon.handle_control_payload(
                    {"action": "RELEASE", "gpu_index": 1, "job_id": "job-101"}
                )
                self.assertTrue(rel_phys["ok"])
                self.assertTrue(rel_phys["data"]["released"])
                self.assertEqual(rel_phys["data"]["gpuIndex"], 1)
                self.assertNotIn(1, daemon._owners)
                self.assertIn(2, daemon._owners)
                self.assertEqual(daemon._owners[2].job_id, "job-102")

                # Slurm Epilog / Prolog rollback passes trigger='slurm_epilog' with Slurm index 1 -> translates 1 -> 2!
                rel_slurm = daemon.handle_control_payload(
                    {"action": "RELEASE", "gpu_index": 1, "job_id": "job-102", "trigger": "slurm_epilog"}
                )
                self.assertTrue(rel_slurm["ok"])
                self.assertTrue(rel_slurm["data"]["released"])
                self.assertEqual(rel_slurm["data"]["gpuIndex"], 2)
                self.assertNotIn(2, daemon._owners)
            finally:
                daemon.db.close()

    def test_m2b_release_owner_state_b_checkpointed_guard_and_script_cleanup(self) -> None:
        """P1 regression: State B release_owner never flips shm->ACTIVE on live checkpointed owner; borrow scripts always unlinked."""
        import subprocess
        import sys
        from rexp.preempt.daemon import PreemptDaemon
        from rexp.preempt.models import BorrowJobRecord, BorrowJobState

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            state_file = tmp / "driver_state.txt"
            mode_file = tmp / "ckpt_mode.txt"
            state_file.write_text("checkpointed\n", encoding="utf-8")
            mode_file.write_text("fail_restore\n", encoding="utf-8")

            ckpt_py = tmp / "fake_ckpt.py"
            ckpt_py.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                f"sf = Path({str(state_file)!r})\n"
                f"mf = Path({str(mode_file)!r})\n"
                "args = sys.argv[1:]\n"
                "mode = mf.read_text(encoding='utf-8').strip()\n"
                "if '--get-state' in args:\n"
                "    print(sf.read_text(encoding='utf-8').strip())\n"
                "    sys.exit(0)\n"
                "action = args[args.index('--action') + 1] if '--action' in args else ''\n"
                "if action == 'restore':\n"
                "    if mode == 'fail_restore':\n"
                "        sys.stderr.write('simulated restore failure\\n')\n"
                "        sys.exit(1)\n"
                "    sf.write_text('locked\\n', encoding='utf-8')\n"
                "    sys.exit(0)\n"
                "if action == 'unlock':\n"
                "    sf.write_text('running\\n', encoding='utf-8')\n"
                "    sys.exit(0)\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            if sys.platform == "win32":
                ckpt_bin = tmp / "fake_ckpt.cmd"
                ckpt_bin.write_text(f'@echo off\r\n"{sys.executable}" "{ckpt_py}" %*\r\n', encoding="utf-8")
            else:
                ckpt_bin = tmp / "fake_ckpt.sh"
                ckpt_bin.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{ckpt_py}" "$@"\n', encoding="utf-8")
                ckpt_bin.chmod(0o755)

            gate_dummy = tmp / "librexp_gpu_gate.so"
            gate_dummy.write_bytes(b"\x7fELF")
            meminfo = tmp / "meminfo"
            meminfo.write_text("MemTotal: 262144000 kB\nMemAvailable: 200000000 kB\n", encoding="utf-8")

            cfg = PreemptConfig(
                node_id="wb-stateb",
                enabled_gpus=[0],
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                cuda_checkpoint_bin=str(ckpt_bin),
                gate_lib_path=str(gate_dummy),
                meminfo_path=str(meminfo),
                mem_reserve_mib=0,
                use_systemd_scope=False,
                skip_gate_maps_check=True,
            )
            daemon = PreemptDaemon(cfg)
            try:
                uid_val = os.getuid() if hasattr(os, "getuid") else 1000
                owner_shm = cfg.shm_dir / "stateb_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_LENT_OWNER, checkpointed=True, owner_pid=os.getpid())
                owner = OwnerRecord(
                    gpu_index=0,
                    job_id="job-sb-1",
                    uid=uid_val,
                    pid=os.getpid(),
                    shm_path=str(owner_shm),
                    lent=True,
                    checkpointed=True,
                )
                daemon._owners[0] = owner
                daemon._machines[0].state = GpuPreemptState.BORROWED_FROM_OWNER
                daemon.db.upsert_owner(owner)

                # 1. Live checkpointed owner with failing restore MUST fail closed & preserve shm=LENT_OWNER(checkpointed=1)!
                res_fail = daemon.release_owner(0, job_id="job-sb-1")
                self.assertFalse(res_fail["released"])
                self.assertEqual(res_fail["error"], "owner_restore_failed")
                self.assertIn(0, daemon._owners)
                self.assertTrue(owner_shm.is_file())
                shm_now = read_shm(owner_shm)
                self.assertEqual(shm_now["state"], REXP_STATE_LENT_OWNER)
                self.assertEqual(shm_now["checkpointed"], 1)

                # 2. Once restore succeeds, release_owner cleanly restores first and then releases owner
                mode_file.write_text("ok\n", encoding="utf-8")
                res_ok = daemon.release_owner(0, job_id="job-sb-1")
                self.assertTrue(res_ok["released"])
                self.assertNotIn(0, daemon._owners)
                self.assertFalse(owner_shm.exists())
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.IDLE_FREE)

                # 3. Dead checkpointed owner (process already exited) releases cleanly without needing restore
                dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
                dead_proc.wait(timeout=5.0)
                dead_shm = cfg.shm_dir / "dead_owner.shm"
                create_shm_file(dead_shm, state=REXP_STATE_LENT_OWNER, checkpointed=True, owner_pid=dead_proc.pid)
                dead_owner = OwnerRecord(
                    gpu_index=0,
                    job_id="job-sb-dead",
                    uid=uid_val,
                    pid=dead_proc.pid,
                    shm_path=str(dead_shm),
                    lent=True,
                    checkpointed=True,
                )
                mode_file.write_text("fail_restore\n", encoding="utf-8")
                daemon._owners[0] = dead_owner
                daemon._machines[0].state = GpuPreemptState.BORROWED_FROM_OWNER
                daemon.db.upsert_owner(dead_owner)
                res_dead = daemon.release_owner(0, job_id="job-sb-dead")
                self.assertTrue(res_dead["released"])
                self.assertNotIn(0, daemon._owners)
                self.assertFalse(dead_shm.exists())

                # 4. Leaked borrow launch script cleanup across normal reap, dead-frozen reap & terminate
                env_dir = Path(cfg.runtime_dir) / "env"
                env_dir.mkdir(parents=True, exist_ok=True)

                # (a) _reap_single_borrower_locked
                p_done = subprocess.Popen([sys.executable, "-c", "pass"])
                p_done.wait(timeout=5.0)
                s1 = env_dir / "borrow_brw-clean-1.sh"
                s1.write_text("#!/bin/sh\nSECRET=1\n", encoding="utf-8")
                j1 = BorrowJobRecord(
                    borrow_id="brw-clean-1",
                    name="c1",
                    node="wb-stateb",
                    gpu_index=0,
                    state=BorrowJobState.RUNNING,
                    command="echo 1",
                    pid=p_done.pid,
                )
                daemon._procs[j1.borrow_id] = p_done
                self.assertTrue(daemon._reap_single_borrower_locked(j1))
                self.assertFalse(s1.exists(), "borrow script leaked after _reap_single_borrower_locked")

                # (b) _reap_dead_frozen_borrower
                s2 = env_dir / "borrow_brw-clean-2.sh"
                s2.write_text("#!/bin/sh\nSECRET=2\n", encoding="utf-8")
                j2 = BorrowJobRecord(
                    borrow_id="brw-clean-2",
                    name="c2",
                    node="wb-stateb",
                    gpu_index=0,
                    state=BorrowJobState.FROZEN,
                    command="echo 2",
                    pid=dead_proc.pid,
                )
                daemon._reap_dead_frozen_borrower(j2)
                self.assertFalse(s2.exists(), "borrow script leaked after _reap_dead_frozen_borrower")

                # (c) _terminate_borrower_locked
                s3 = env_dir / "borrow_brw-clean-3.sh"
                s3.write_text("#!/bin/sh\nSECRET=3\n", encoding="utf-8")
                j3 = BorrowJobRecord(
                    borrow_id="brw-clean-3",
                    name="c3",
                    node="wb-stateb",
                    gpu_index=0,
                    state=BorrowJobState.RUNNING,
                    command="echo 3",
                    pid=dead_proc.pid,
                )
                daemon._terminate_borrower_locked(j3, suspend_before_kill=False)
                self.assertFalse(s3.exists(), "borrow script leaked after _terminate_borrower_locked")
            finally:
                daemon.db.close()

    def test_m2b_scope_cgroup_pids_prolog_hardening_and_publish_workflow(self) -> None:
        """P0/P1 regression: cgroup scope PID helper, prolog timeout/rollback invariants, and publish.yml hardening."""
        import yaml
        from rexp.preempt.daemon import _collect_scope_cgroup_pids

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            proc_root = tmp / "proc"
            cg_root = tmp / "cgroup"
            (proc_root / "5555").mkdir(parents=True)
            (proc_root / "5555" / "cgroup").write_text(
                "0::/system.slice/rexp-borrow-brw-1.scope\n", encoding="utf-8"
            )
            scope_dir = cg_root / "system.slice" / "rexp-borrow-brw-1.scope"
            scope_dir.mkdir(parents=True)
            (scope_dir / "cgroup.procs").write_text("5555\n5556\n5599\n", encoding="utf-8")

            self.assertEqual(
                _collect_scope_cgroup_pids(5555, "rexp-borrow-brw-1.scope", proc_root=proc_root, cgroup_root=cg_root),
                [5555, 5556, 5599],
            )
            # Non-matching scope unit name MUST return empty list (never read parent slice!)
            self.assertEqual(
                _collect_scope_cgroup_pids(5555, "rexp-borrow-other.scope", proc_root=proc_root, cgroup_root=cg_root),
                [],
            )

        # Static checks on prolog.sh: TIMEOUT_ERROR fail-closed, 65s default timeout, multi-GPU rollback
        import socket as _sock
        from rexp.cli.preempt import _classify_control_error

        # Real loopback socket timeout -> TIMEOUT_ERROR (distinct from TRANSPORT_ERROR!)
        srv = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli = _sock.create_connection(("127.0.0.1", port), timeout=2.0)
        srv_conn, _ = srv.accept()
        try:
            cli.settimeout(0.05)
            try:
                cli.recv(16)
                self.fail("Expected real socket timeout")
            except OSError as to_exc:
                self.assertEqual(_classify_control_error(to_exc), "TIMEOUT_ERROR")
        finally:
            cli.close()
            srv_conn.close()
            srv.close()

        # P1-17 error classification: ONLY ENOENT or ECONNREFUSED-with-confirmed-dead-PID -> TRANSPORT_ERROR;
        # TimeoutError, BlockingIOError (EAGAIN), ConnectionResetError, and ECONNREFUSED-while-alive -> TIMEOUT_ERROR!
        import errno as _errno

        self.assertEqual(_classify_control_error(FileNotFoundError("no sock")), "TRANSPORT_ERROR")
        self.assertEqual(
            _classify_control_error(ConnectionRefusedError("refused"), daemon_alive=False),
            "TRANSPORT_ERROR",
        )
        self.assertEqual(
            _classify_control_error(ConnectionRefusedError("refused"), daemon_alive=True),
            "TIMEOUT_ERROR",
        )
        self.assertEqual(_classify_control_error(ConnectionRefusedError("refused")), "TIMEOUT_ERROR")
        self.assertEqual(_classify_control_error(BlockingIOError(_errno.EAGAIN, "busy")), "TIMEOUT_ERROR")
        self.assertEqual(_classify_control_error(OSError(_errno.EAGAIN, "eagain")), "TIMEOUT_ERROR")
        self.assertEqual(_classify_control_error(ConnectionResetError("reset")), "TIMEOUT_ERROR")

        # PID-file based dead vs alive classification for ECONNREFUSED
        with tempfile.TemporaryDirectory() as pid_tmp_s:
            pid_tmp = Path(pid_tmp_s)
            fake_sock = pid_tmp / "control.sock"
            pid_file = pid_tmp / "rexp-preemptd.pid"
            # Live PID -> TIMEOUT_ERROR
            pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
            self.assertEqual(
                _classify_control_error(ConnectionRefusedError("busy"), socket_path=fake_sock),
                "TIMEOUT_ERROR",
            )
            # Dead PID (real exited subprocess) -> TRANSPORT_ERROR
            p_dead = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(0)"])
            p_dead.wait(timeout=5.0)
            pid_file.write_text(f"{p_dead.pid}\n", encoding="utf-8")
            self.assertEqual(
                _classify_control_error(ConnectionRefusedError("dead"), socket_path=fake_sock),
                "TRANSPORT_ERROR",
            )

        # P1-17: control_request & CLI reject --timeout <= 0 (ValueError / exit code 2)
        from rexp.preempt.daemon import control_request
        from typer.testing import CliRunner
        from rexp.cli.preempt import preempt_app

        for bad_to in (0, -1, -0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                control_request("/tmp/unused.sock", {"action": "PING"}, timeout_s=bad_to)
        cli_runner = CliRunner()
        for bad_arg in ("0", "-1"):
            res_cli = cli_runner.invoke(preempt_app, ["reclaim", "--gpu", "0", "--timeout", bad_arg, "--json"])
            self.assertEqual(res_cli.exit_code, 2, res_cli.output)
            self.assertIn("INVALID_ARGS", res_cli.output)

        prolog_path = REPO_ROOT / "tools" / "slurm-preempt" / "prolog.sh"
        prolog_raw = prolog_path.read_bytes()
        self.assertNotIn(b"\r\n", prolog_raw)
        prolog_txt = prolog_raw.decode("utf-8")
        self.assertIn("TIMEOUT_ERROR", prolog_txt)
        self.assertIn("REXP_PREEMPT_RECLAIM_TIMEOUT:-65", prolog_txt)
        self.assertIn("REGISTERED_GPUS", prolog_txt)
        self.assertIn("preempt release", prolog_txt)
        self.assertNotIn("--timeout 20", prolog_txt)

        # Static checks on .github/workflows/publish.yml: valid YAML + C-gate build + GLIBC <= 2.34 + wheel/sdist checks
        pub_path = REPO_ROOT / ".github" / "workflows" / "publish.yml"
        pub_txt = pub_path.read_text(encoding="utf-8")
        parsed_yaml = yaml.safe_load(pub_txt)
        self.assertIn("jobs", parsed_yaml)
        self.assertIn("publish", parsed_yaml["jobs"])
        self.assertIn("rexp/preempt/c/librexp_gpu_gate.c", pub_txt)
        self.assertIn("gcc -shared -fPIC -O2 -Wall -Wextra -Werror", pub_txt)
        self.assertIn("(2, 34)", pub_txt)
        self.assertIn("/tmp/pkg-smoke", pub_txt)
        self.assertNotIn("-o dist/librexp_gpu_gate", pub_txt)

        # Static checks on rexp-preemptd.service & install-preempt-node.sh hardening (P1-16 & P1-20)
        svc_path = REPO_ROOT / "tools" / "slurm-preempt" / "rexp-preemptd.service"
        svc_raw = svc_path.read_bytes()
        self.assertNotIn(b"\r\n", svc_raw)
        svc_txt = svc_raw.decode("utf-8")
        self.assertIn("TimeoutStopSec=90", svc_txt)
        self.assertIn("KillMode=mixed", svc_txt)

        inst_path = REPO_ROOT / "tools" / "slurm-preempt" / "install-preempt-node.sh"
        inst_raw = inst_path.read_bytes()
        self.assertNotIn(b"\r\n", inst_raw)
        inst_txt = inst_raw.decode("utf-8")
        self.assertIn('HOOK_DIR="/etc/slurm/rexp-preempt"', inst_txt)
        self.assertIn("# REXP-PREEMPT-HOOK", inst_txt)
        self.assertIn("_slurm_conf_references_hooks", inst_txt)
        self.assertNotIn("EXISTING_PROLOG", inst_txt)
        self.assertIn("--hook-dir", inst_txt)
        self.assertIn("--trigger", inst_txt)
        self.assertIn("--timeout", inst_txt)
        self.assertIn("_install_hook_atomic", inst_txt)

    def test_m2b_pid_alive_and_safe_signal_target_cross_platform(self) -> None:
        """P1-3 regression: is_process_alive / _pid_alive / _safe_signal_target handle live PIDs, dead exit-259 PIDs, and Windows CTRL_C/CTRL_BREAK safety."""
        import subprocess
        import sys
        from rexp.core.process import is_process_alive
        from rexp.preempt.daemon import _pid_alive, _safe_signal_target

        # 1. Live current PID -> True; invalid PIDs -> False
        self.assertTrue(is_process_alive(os.getpid()))
        self.assertTrue(_pid_alive(os.getpid()))
        for invalid_pid in (None, 0, -1):
            self.assertFalse(is_process_alive(invalid_pid))
            self.assertFalse(_pid_alive(invalid_pid))

        # 2. Normal exited subprocess -> False
        p_ok = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(0)"])
        p_ok.wait(timeout=5.0)
        self.assertFalse(is_process_alive(p_ok.pid))
        self.assertFalse(_pid_alive(p_ok.pid))

        # 3. Subprocess exiting with code 259 (Windows STILL_ACTIVE sentinel) -> False, zero CTRL_C_EVENT
        p_259 = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(259)"])
        p_259.wait(timeout=5.0)
        self.assertFalse(is_process_alive(p_259.pid))
        self.assertFalse(_pid_alive(p_259.pid))

        # 4. On win32, _safe_signal_target with sig=0 (CTRL_C_EVENT) or sig=1 (CTRL_BREAK_EVENT) MUST be a safe no-op
        if sys.platform == "win32":
            self.assertIsNone(_safe_signal_target(os.getpid(), None, 0))
            self.assertIsNone(_safe_signal_target(os.getpid(), None, 1))
            self.assertIsNone(_safe_signal_target(p_259.pid, None, 0))
            self.assertIsNone(_safe_signal_target(p_259.pid, None, 1))

        # 5. P2-17: node_lifecycle.py uses is_process_alive (NEVER raw os.kill(..., 0))
        #    and process.py conservatively returns True if GetExitCodeProcess fails (== 0).
        lifecycle_src = (REPO_ROOT / "rexp" / "server" / "node_lifecycle.py").read_text(encoding="utf-8")
        self.assertIn("is_process_alive", lifecycle_src)
        self.assertNotIn("os.kill(old_pid, 0)", lifecycle_src)
        proc_src = (REPO_ROOT / "rexp" / "core" / "process.py").read_text(encoding="utf-8")
        self.assertIn("if not k32.GetExitCodeProcess(q_handle, ctypes.byref(exit_code)):", proc_src)
        self.assertNotIn("if not k32.GetExitCodeProcess(q_handle, ctypes.byref(exit_code)):\n                    return False", proc_src)

    def test_p1_12_p1_18_p1_19_p1_20_p2_16_preempt_daemon_hardening(self) -> None:
        """Regressions for P1-12 (daemon UID >= 1000), P1-18 (env-pid cgroup/UID filter), P1-19 (stop/poll race), P1-20 (parallel stop), P2-16 (transient accept OSError)."""
        import errno as _errno
        import socket as _sock
        from rexp.preempt.daemon import (
            PreemptDaemon,
            _collect_borrow_env_pids,
            _is_allowed_borrow_uid,
        )
        from rexp.preempt.models import OwnerRecord

        # 1. P1-12: _is_allowed_borrow_uid & _resolve_borrow_posix_account enforce 1000..4294967294 excluding 65534 & system users
        self.assertTrue(_is_allowed_borrow_uid(1000))
        self.assertTrue(_is_allowed_borrow_uid(4294967294))
        for bad_uid in (-1, 0, 1, 500, 999, 65534, 4294967295, 2**40, True, False):
            self.assertFalse(_is_allowed_borrow_uid(bad_uid), f"uid={bad_uid!r}")  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            gate_dummy = tmp / "dummy"
            gate_dummy.write_bytes(b"ok")
            cfg = PreemptConfig(
                node_id="wb-hard",
                enabled_gpus=[0, 1, 2, 3],
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                cuda_checkpoint_bin=str(gate_dummy),
                gate_lib_path=str(gate_dummy),
                use_systemd_scope=False,
            )
            daemon = PreemptDaemon(cfg)
            try:
                # Rejects privileged/system usernames regardless of effective_uid
                for sys_user in ("root", "slurm", "nobody", "daemon", "sshd"):
                    with self.assertRaises(PermissionError, msg=f"user={sys_user}"):
                        daemon._resolve_borrow_posix_account(sys_user, effective_uid=0)
                    with self.assertRaises(PermissionError, msg=f"nonroot user={sys_user}"):
                        daemon._resolve_borrow_posix_account(sys_user, effective_uid=1000)

                # 2. P1-18: _collect_borrow_env_pids filters out Slurm job cgroups (job_<id> / slurmstepd) AND foreign UIDs
                proc_root = tmp / "fake_proc"
                proc_root.mkdir()

                def _make_fake_proc(pid: int, *, uid: int, cgroup: str, env_bytes: bytes, state: str = "S") -> None:
                    d = proc_root / str(pid)
                    d.mkdir()
                    (d / "stat").write_text(f"{pid} (python) {state} 1 {pid} {pid} 0 -1 0 0 0 0 0 0 0 0 20 0 1 0 12345\n", encoding="utf-8")
                    (d / "status").write_text(f"Name:\tpython\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n", encoding="utf-8")
                    (d / "cgroup").write_text(cgroup, encoding="utf-8")
                    (d / "environ").write_bytes(env_bytes)

                marker_env = b"PATH=/usr/bin\x00REXP_BORROW_ID=brw-filter-1\x00"
                _make_fake_proc(20001, uid=2000, cgroup="0::/system.slice/rexp-borrow-1.scope\n", env_bytes=marker_env)
                _make_fake_proc(20002, uid=2000, cgroup="0::/system.slice/slurmstepd.scope/job_123/step_0\n", env_bytes=marker_env)
                _make_fake_proc(20003, uid=2000, cgroup="0::/slurm/uid_2000/job_456\n", env_bytes=marker_env)
                _make_fake_proc(20004, uid=3000, cgroup="0::/user.slice/user-3000.slice\n", env_bytes=marker_env)
                _make_fake_proc(20005, uid=2000, cgroup="0::/user.slice/user-2000.slice\n", env_bytes=marker_env, state="Z")

                # Slurm cgroup PIDs (20002, 20003) & zombie (20005) ALWAYS excluded; foreign UID (20004) excluded when expected_uid=2000
                self.assertEqual(
                    _collect_borrow_env_pids("brw-filter-1", expected_uid=2000, proc_root=proc_root),
                    [20001],
                )
                # Without expected_uid, non-Slurm live PIDs (20001, 20004) are collected, still excluding Slurm cgroups!
                self.assertEqual(
                    _collect_borrow_env_pids("brw-filter-1", proc_root=proc_root),
                    [20001, 20004],
                )

                # 3. P2-16: _serve_control_loop & _serve_gate_loop survive transient OSError (ECONNABORTED, EMFILE, EAGAIN) and keep accepting!
                class _TransientAcceptSocket:
                    def __init__(self, daemon_ref: PreemptDaemon) -> None:
                        self.calls = 0
                        self._daemon = daemon_ref
                        self.transient_errors = [
                            OSError(_errno.ECONNABORTED, "aborted"),
                            OSError(_errno.EMFILE, "too many open files"),
                            OSError(_errno.EAGAIN, "try again"),
                        ]
                        self.recovered = threading.Event()

                    def accept(self):
                        self.calls += 1
                        if self.calls <= len(self.transient_errors):
                            raise self.transient_errors[self.calls - 1]
                        self.recovered.set()
                        self._daemon._stop_event.set()
                        raise _sock.timeout("done")

                for loop_attr, sock_attr in (("_serve_control_loop", "_ctrl_sock"), ("_serve_gate_loop", "_gate_sock")):
                    daemon._stop_event.clear()
                    fake_sock = _TransientAcceptSocket(daemon)
                    setattr(daemon, sock_attr, fake_sock)
                    t_loop = threading.Thread(target=getattr(daemon, loop_attr), daemon=True)
                    t_loop.start()
                    t_loop.join(timeout=5.0)
                    self.assertFalse(t_loop.is_alive(), f"{loop_attr} did not exit cleanly")
                    self.assertTrue(fake_sock.recovered.is_set(), f"{loop_attr} broke out on transient OSError instead of retrying!")
                    self.assertGreaterEqual(fake_sock.calls, 4)
                    setattr(daemon, sock_attr, None)

                # 4. P1-19 & P1-20: Parallel multi-GPU stop() reclaim completes in parallel (~1x delay, not 4x)
                #    and restores all 4 lent/checkpointed owners; stop() also blocks lending when _stop_event is set!
                daemon._stop_event.clear()

                class _SlowRestoreCheckpoint:
                    def __init__(self, delay_s: float) -> None:
                        self.delay_s = delay_s
                        self.restored: list[int] = []
                        self._lk = threading.Lock()

                    def is_available(self) -> bool:
                        return True

                    def get_state(self, pid: int) -> str:
                        return "checkpointed"

                    def suspend(self, pid: int) -> None:
                        time.sleep(self.delay_s)

                    def restore(self, pid: int) -> None:
                        time.sleep(self.delay_s)
                        with self._lk:
                            self.restored.append(pid)

                    def resume(self, pid: int) -> None:
                        self.restore(pid)

                    def unlock(self, pid: int) -> None:
                        pass

                slow_ckpt = _SlowRestoreCheckpoint(delay_s=0.35)
                daemon.checkpoint = slow_ckpt  # type: ignore[assignment]
                for g_i in range(4):
                    shm_p = str(cfg.shm_dir / f"job_p20_{g_i}_gpu{g_i}.shm")
                    create_shm_file(shm_p, state=REXP_STATE_LENT_OWNER, checkpointed=True, owner_pid=os.getpid(), generation=2, mode=0o644)
                    owner_rec = OwnerRecord(
                        gpu_index=g_i,
                        job_id=f"p20-{g_i}",
                        uid=1000,
                        pid=os.getpid(),
                        pid_starttime_ticks=None,
                        shm_path=shm_p,
                        lent=True,
                        checkpointed=True,
                    )
                    daemon._owners[g_i] = owner_rec
                    daemon._machines[g_i].state = GpuPreemptState.BORROWED_FROM_OWNER

                # Verify control.sock is unlinked right at the start of stop() (BEFORE shutdown restore finishes!)
                cfg.control_socket_path.parent.mkdir(parents=True, exist_ok=True)
                cfg.control_socket_path.write_text("sock-placeholder", encoding="utf-8")
                ctrl_existed_during_restore: list[bool] = []
                orig_restore = slow_ckpt.restore

                def _tracking_restore(pid: int) -> None:
                    ctrl_existed_during_restore.append(cfg.control_socket_path.exists())
                    orig_restore(pid)

                slow_ckpt.restore = _tracking_restore  # type: ignore[method-assign]

                t0 = time.monotonic()
                daemon.stop()
                elapsed = time.monotonic() - t0
                # control.sock MUST already have been unlinked BEFORE restore() ran (P1-17)!
                self.assertEqual(ctrl_existed_during_restore, [False, False, False, False])
                # Parallel reclaim of 4 GPUs x 0.35s should finish well under serial 1.4s (e.g. < 1.1s)
                self.assertEqual(len(slow_ckpt.restored), 4, f"All 4 owners must be restored on stop(): {slow_ckpt.restored}")
                self.assertLess(elapsed, 1.2, f"Expected parallel stop() reclaim (<1.2s), took {elapsed:.2f}s")
                for g_i in range(4):
                    self.assertFalse(daemon._owners[g_i].lent)
                    self.assertFalse(daemon._owners[g_i].checkpointed)
                    self.assertEqual(read_shm(daemon._owners[g_i].shm_path)["state"], REXP_STATE_ACTIVE)
                # Once _stop_event is set, _try_lend_owner_gpu_locked & _maybe_dispatch_for_free_gpu_locked MUST return False!
                self.assertFalse(daemon._try_lend_owner_gpu_locked(0, daemon._owners[0]))
                self.assertFalse(daemon._maybe_dispatch_for_free_gpu_locked(0))

                # 5. P1-19: stop() called while poll thread is blocked inside slow cuda-checkpoint suspend()
                #    MUST join poll thread cleanly, leave ZERO owners lent/checkpointed, and NEVER launch borrower!
                cfg2 = PreemptConfig(
                    node_id="wb-stop-race",
                    enabled_gpus=[0],
                    runtime_dir=str(tmp / "run2"),
                    state_db_path=str(tmp / "state2.db"),
                    borrow_log_dir=str(tmp / "logs2"),
                    cuda_checkpoint_bin=str(gate_dummy),
                    gate_lib_path=str(gate_dummy),
                    use_systemd_scope=False,
                    meminfo_path=str(tmp / "meminfo2"),
                    skip_gate_maps_check=True,
                )
                (tmp / "meminfo2").write_text("MemTotal: 131072000 kB\nMemAvailable: 98304000 kB\n", encoding="utf-8")
                daemon2 = PreemptDaemon(cfg2)
                try:
                    suspend_entered = threading.Event()
                    release_suspend = threading.Event()
                    restored_race: list[int] = []

                    class _BlockingLendCheckpoint:
                        def is_available(self) -> bool:
                            return True

                        def get_state(self, pid: int) -> str:
                            return "checkpointed"

                        def suspend(self, pid: int) -> None:
                            suspend_entered.set()
                            release_suspend.wait(timeout=5.0)

                        def restore(self, pid: int) -> None:
                            restored_race.append(pid)

                        def resume(self, pid: int) -> None:
                            self.restore(pid)

                        def unlock(self, pid: int) -> None:
                            pass

                    class _StaticProbe:
                        def probe(self):
                            return (
                                [{"index": 0, "util": 0.0, "memUsedMiB": 1024, "memTotalMiB": 32768, "uuid": "GPU-RACE-0"}],
                                [{"gpuIndex": 0, "pid": os.getpid(), "usedMemoryMiB": 1024}],
                                True,
                            )

                    daemon2._platform_check = {"eligible": True, "reason": None}
                    daemon2.checkpoint = _BlockingLendCheckpoint()  # type: ignore[assignment]
                    daemon2.gpu_probe = _StaticProbe()  # type: ignore[assignment]
                    shm_r = str(cfg2.shm_dir / "job_race_gpu0.shm")
                    create_shm_file(shm_r, state=REXP_STATE_ACTIVE, checkpointed=False, owner_pid=os.getpid(), generation=1, mode=0o644)
                    owner_r = OwnerRecord(
                        gpu_index=0,
                        job_id="race-1",
                        uid=1000,
                        pid=os.getpid(),
                        pid_starttime_ticks=None,
                        shm_path=shm_r,
                        vram_mib=1024,
                    )
                    daemon2._owners[0] = owner_r
                    daemon2._machines[0].state = GpuPreemptState.OWNER_ACTIVE
                    from rexp.preempt.models import BorrowJobRecord, BorrowJobState

                    daemon2._borrow_jobs["brw-race-1"] = BorrowJobRecord(
                        borrow_id="brw-race-1",
                        name="race-borr",
                        node="wb-stop-race",
                        gpu_index=0,
                        state=BorrowJobState.QUEUED,
                        command="echo should-not-run",
                        workdir=str(tmp / "logs2"),
                        log_path=str(tmp / "logs2" / "brw-race-1.log"),
                        user="alice",
                    )

                    lend_results: list[bool] = []

                    def _poll_worker() -> None:
                        with daemon2._get_gpu_lock(0):
                            lend_results.append(daemon2._try_lend_owner_gpu_locked(0, owner_r))

                    poll_t = threading.Thread(target=_poll_worker, name="rexp-preempt-poll", daemon=True)
                    daemon2._threads = [poll_t]
                    poll_t.start()
                    self.assertTrue(suspend_entered.wait(timeout=5.0), "Expected poll thread to enter cuda-checkpoint suspend()")

                    # Call stop() concurrently while poll thread is mid-suspend; release suspend 0.2s later
                    def _release_soon() -> None:
                        time.sleep(0.2)
                        release_suspend.set()

                    threading.Thread(target=_release_soon, daemon=True).start()
                    daemon2.stop()

                    self.assertFalse(poll_t.is_alive(), "stop() must join rexp-preempt-poll cleanly")
                    self.assertEqual(lend_results, [False])
                    self.assertFalse(owner_r.lent, "Owner must NOT remain lent after stop()")
                    self.assertFalse(owner_r.checkpointed, "Owner must NOT remain checkpointed after stop()")
                    self.assertEqual(read_shm(shm_r)["state"], REXP_STATE_ACTIVE)
                    self.assertNotIn(0, daemon2._active_borrow_by_gpu)
                    self.assertEqual(daemon2._procs, {})
                    self.assertIn(os.getpid(), restored_race)
                finally:
                    release_suspend.set()
                    try:
                        daemon2.db.close()
                    except Exception:
                        pass
            finally:
                try:
                    daemon.db.close()
                except Exception:
                    pass

    @unittest.skipUnless(os.name == "posix", "Real bash install-preempt-node.sh E2E runs on POSIX")
    def test_p1_16_install_preempt_node_protects_site_hooks_and_blocks_active_uninstall(self) -> None:
        """P1-16 regression: install-preempt-node.sh refuses to overwrite/delete non-REXP site hooks and refuses --uninstall while slurm.conf references hooks."""
        installer = REPO_ROOT / "tools" / "slurm-preempt" / "install-preempt-node.sh"
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            fake_bin = tmp / "bin"
            fake_bin.mkdir()
            # Minimal real POSIX command shims for non-root CI sandbox (id=0, systemctl no-op, rexp --help stub)
            for name, body in (
                ("id", "#!/usr/bin/env bash\necho 0\n"),
                ("systemctl", "#!/usr/bin/env bash\nexit 0\n"),
                (
                    "rexp",
                    "#!/usr/bin/env bash\n"
                    "echo '--trigger --timeout'\n"
                    "exit 0\n",
                ),
            ):
                p = fake_bin / name
                p.write_text(body, encoding="utf-8")
                os.chmod(p, 0o755)

            gate_src = tmp / "librexp_gpu_gate.so"
            gate_src.write_bytes(b"FAKE_GATE_SO")

            site_dir = tmp / "site-hooks"
            site_dir.mkdir()
            site_prolog = site_dir / "prolog.sh"
            site_prolog_bytes = b"#!/usr/bin/env bash\n# Site custom prolog (NOT REXP)\necho site-ok\n"
            site_prolog.write_bytes(site_prolog_bytes)

            slurm_conf = tmp / "slurm.conf"
            slurm_conf.write_text(f"Prolog={site_prolog}\n", encoding="utf-8")

            base_env = {
                **os.environ,
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "SLURM_CONF": str(slurm_conf),
                "REXP_BIN": str(fake_bin / "rexp"),
                "GATE_DST": str(tmp / "dst" / "librexp_gpu_gate.so"),
                "CONF_DIR": str(tmp / "etc-rexp"),
                "UNIT_DST": str(tmp / "systemd" / "rexp-preemptd.service"),
                "RUNTIME_DIR": str(tmp / "run"),
                "STATE_DIR": str(tmp / "state"),
                "LOG_DIR": str(tmp / "log"),
            }

            # 1. Attempting to install into site_dir containing non-REXP prolog.sh MUST fail non-zero and leave bytes unchanged!
            p_clobber = subprocess.run(
                ["bash", str(installer), "--gate-lib", str(gate_src), "--hook-dir", str(site_dir)],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertNotEqual(p_clobber.returncode, 0, f"Must refuse overwriting non-REXP site hook: {p_clobber.stdout}")
            self.assertEqual(site_prolog.read_bytes(), site_prolog_bytes)

            # 2. Installing into dedicated REXP dir succeeds, stamps # REXP-PREEMPT-HOOK, and leaves site_prolog untouched!
            rexp_hook_dir = tmp / "rexp-preempt-hooks"
            p_ok = subprocess.run(
                ["bash", str(installer), "--gate-lib", str(gate_src), "--hook-dir", str(rexp_hook_dir)],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertEqual(site_prolog.read_bytes(), site_prolog_bytes)
            for fname in ("prolog.sh", "epilog.sh", "task_prolog.sh"):
                txt = (rexp_hook_dir / fname).read_text(encoding="utf-8")
                self.assertIn("# REXP-PREEMPT-HOOK", txt)

            # Idempotent re-install into REXP-owned dir succeeds cleanly
            p_idem = subprocess.run(
                ["bash", str(installer), "--gate-lib", str(gate_src), "--hook-dir", str(rexp_hook_dir)],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p_idem.returncode, 0, p_idem.stderr)

            # 3. --uninstall MUST refuse if slurm.conf still actively references rexp_hook_dir!
            slurm_conf.write_text(f"Prolog={rexp_hook_dir}/prolog.sh\n", encoding="utf-8")
            p_refuse_uninst = subprocess.run(
                ["bash", str(installer), "--uninstall", "--hook-dir", str(rexp_hook_dir)],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertNotEqual(p_refuse_uninst.returncode, 0, "Must refuse --uninstall while slurm.conf references hooks")
            self.assertTrue((rexp_hook_dir / "prolog.sh").is_file())

            # 4. --uninstall on site_dir (after removing slurm.conf reference) MUST NOT delete non-REXP site_prolog!
            slurm_conf.write_text("# Prolog removed\n", encoding="utf-8")
            p_uninst_site = subprocess.run(
                ["bash", str(installer), "--uninstall", "--hook-dir", str(site_dir)],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p_uninst_site.returncode, 0, p_uninst_site.stderr)
            self.assertEqual(site_prolog.read_bytes(), site_prolog_bytes)

            # 5. --uninstall on rexp_hook_dir (with no slurm.conf reference) cleanly removes REXP hooks
            p_uninst_ok = subprocess.run(
                ["bash", str(installer), "--uninstall", "--hook-dir", str(rexp_hook_dir)],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p_uninst_ok.returncode, 0, p_uninst_ok.stderr)
            self.assertFalse((rexp_hook_dir / "prolog.sh").exists())


class TestPreemptPrivacyAndLineEndings(unittest.TestCase):
    def test_no_private_ips_or_internal_paths_in_preempt_files(self) -> None:
        targets = [
            *sorted((REPO_ROOT / "rexp" / "preempt").rglob("*")),
            REPO_ROOT / "rexp" / "cli" / "preempt.py",
            REPO_ROOT / "rexp" / "hub" / "plugins" / "schedulers" / "preemption.py",
            REPO_ROOT / "rexp" / "hub" / "plugins" / "modules" / "preemption.py",
            REPO_ROOT / "tools" / "live_preempt_stress.py",
            REPO_ROOT / "tests" / "test_preempt_complex_scenarios.py",
            *sorted((REPO_ROOT / "tools" / "slurm-preempt").rglob("*")),
        ]
        for path in targets:
            if not path.is_file() or path.suffix in (".pyc", ".so"):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            self.assertIsNone(_RFC1918_RE.search(text), f"RFC1918 IP found in {path}")
            self.assertNotIn("/mnt/nvme-disk", text, f"Private path found in {path}")
            if path.suffix in (".sh", ".service"):
                raw = path.read_bytes()
                self.assertNotIn(b"\r\n", raw, f"CRLF line endings found in POSIX script {path}")


if __name__ == "__main__":
    unittest.main()
