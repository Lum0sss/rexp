"""Regression & unit tests for the 5 P1 architectural reliability fixes.

Covers:
1. NFS/network-FS all_squash safe remote & local log reader (contracts.py).
2. SingleGpuDrainGuard TOCTOU live re-verification, Slurm cgroup filter,
   stale external_process self-healing on Slurm-owned GPUs, and state pruning.
3. PreemptDaemon Slurm cgroup filter, 2-tick external confirmation counter,
   register_owner transient recovery (while preserving excluded_by_config),
   and decoupled external_process_exited recovery when owner is present.
4. CloudModulePlugin fault-isolated bounded-budget provider fetch + SWR cache
   + in-flight dedup, SCNetProvider tightened timeout & list_instances budget,
   and Hub HTTP quiet BrokenPipeError/ConnectionResetError handling.
5. Memory leak & glibc arena fragmentation fixes: bounded caches/maps across
   zones/preemption/health/slurm_cloud/store, persistent executors in
   preemption/service, and periodic GC + glibc malloc_trim(0) in app.py.
"""
from __future__ import annotations

from email.message import Message
import logging
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.app import HubKernel, create_hub_kernel, reclaim_process_memory
from rexp.hub.kernel.contracts import (
    _SAFE_REMOTE_LOG_TAIL_PY,
    _is_network_fs_squashed_owner_allowed,
    _is_strict_uid_log_root,
    _resolve_mount_fs_type,
    read_local_log_tail,
)
from rexp.hub.kernel.host import Router
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.modules.cloud import CloudModulePlugin
from rexp.hub.plugins.modules.health import HealthModulePlugin, _MAX_NODE_CACHE_ENTRIES
from rexp.hub.plugins.modules.zones import ZonesModulePlugin, _MAX_CACHE_KEYS
from rexp.hub.plugins.providers.scnet import SCNetProvider
from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard
from rexp.hub.plugins.schedulers.preemption import (
    CudaCheckpointPreemptionPlugin,
    _MAX_BORROW_NODE_MAP,
)
from rexp.hub.service import HubService
from rexp.hub.slurm_cloud import CloudSlurmManager, _MAX_AUTO_ATTACH_FAILURES
from rexp.hub.store import HubStore
from rexp.preempt.daemon import PreemptDaemon
from rexp.preempt.models import GpuPreemptState, PreemptConfig


class _FakeStat:
    def __init__(self, *, st_uid: int, st_mode: int, st_dev: int = 0, st_size: int = 16) -> None:
        self.st_uid = st_uid
        self.st_mode = st_mode
        self.st_dev = st_dev
        self.st_size = st_size


class TestFix1NfsAllSquashLogReader(unittest.TestCase):
    def test_safe_remote_log_tail_script_compiles_and_keeps_invariants(self) -> None:
        compile(_SAFE_REMOTE_LOG_TAIL_PY, "<_SAFE_REMOTE_LOG_TAIL_PY>", "exec")
        for token in (
            "O_NOFOLLOW",
            "dir_fd=",
            "os.fstat(",
            "int(st.st_uid) != int(expected_uid)",
            "setgroups",
            "setuid",
            "/proc/self/mountinfo",
            "NETWORK_FS_TYPES",
            "S_ISVTX",
            "0o002",
        ):
            self.assertIn(token, _SAFE_REMOTE_LOG_TAIL_PY)

    def test_mountinfo_fs_type_parsing_and_all_squash_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mountinfo = Path(tmp_dir) / "mountinfo"
            mountinfo.write_text(
                "\n".join(
                    [
                        "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw",
                        "55 22 0:47 / /mnt/shared-disk rw,relatime shared:29 - nfs4 storage.local:/export/shared rw,vers=4.2",
                        "60 22 0:52 / /mnt/smb-share rw - cifs //nas.local/data rw",
                        "65 22 0:99 / /tmp rw,nosuid,nodev - tmpfs tmpfs rw",
                        "malformed line without separator",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            def _fake_major(dev: int) -> int:
                return dev >> 8

            def _fake_minor(dev: int) -> int:
                return dev & 0xFF

            nfs_dev = (0 << 8) | 47
            cifs_dev = (0 << 8) | 52
            ext4_dev = (8 << 8) | 1
            tmpfs_dev = (0 << 8) | 99

            with (
                mock.patch.object(os, "major", side_effect=_fake_major, create=True),
                mock.patch.object(os, "minor", side_effect=_fake_minor, create=True),
            ):
                self.assertEqual(_resolve_mount_fs_type(nfs_dev, mountinfo_path=str(mountinfo)), "nfs4")
                self.assertEqual(_resolve_mount_fs_type(cifs_dev, mountinfo_path=str(mountinfo)), "cifs")
                self.assertEqual(_resolve_mount_fs_type(ext4_dev, mountinfo_path=str(mountinfo)), "ext4")
                self.assertEqual(_resolve_mount_fs_type(tmpfs_dev, mountinfo_path=str(mountinfo)), "tmpfs")

                safe_dir_st = _FakeStat(st_uid=1000, st_mode=stat.S_IFDIR | 0o755, st_dev=nfs_dev)
                squashed_file_st = _FakeStat(st_uid=1000, st_mode=stat.S_IFREG | 0o644, st_dev=nfs_dev)

                # 1. NFSv4 all_squash non-root file in 0755 dir under /mnt/shared-disk -> ALLOWED
                self.assertTrue(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=squashed_file_st,  # type: ignore[arg-type]
                        dir_st=safe_dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                    )
                )

                # 2. Root-owned file (st_uid == 0) MUST ALWAYS BE REJECTED even over NFSv4
                root_file_st = _FakeStat(st_uid=0, st_mode=stat.S_IFREG | 0o644, st_dev=nfs_dev)
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=root_file_st,  # type: ignore[arg-type]
                        dir_st=safe_dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                    )
                )

                # 3. World-writable parent dir (0777) MUST BE REJECTED
                world_writable_dir = _FakeStat(st_uid=1000, st_mode=stat.S_IFDIR | 0o777, st_dev=nfs_dev)
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=squashed_file_st,  # type: ignore[arg-type]
                        dir_st=world_writable_dir,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                    )
                )

                # 4. Sticky parent dir (1755) MUST BE REJECTED
                sticky_dir = _FakeStat(st_uid=1000, st_mode=stat.S_IFDIR | 0o1755, st_dev=nfs_dev)
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=squashed_file_st,  # type: ignore[arg-type]
                        dir_st=sticky_dir,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                    )
                )

                # 5. Strict temp/cloud-user roots MUST BE REJECTED even on NFSv4
                for strict_root in (
                    "/tmp",
                    "/tmp/rexp-logs",
                    "/var/tmp/logs",
                    "/scratch/job-1",
                    "/root/autodl-tmp/rexp-users/alice",
                ):
                    self.assertTrue(_is_strict_uid_log_root(strict_root))
                    self.assertFalse(
                        _is_network_fs_squashed_owner_allowed(
                            file_st=squashed_file_st,  # type: ignore[arg-type]
                            dir_st=safe_dir_st,  # type: ignore[arg-type]
                            root_norm=strict_root,
                            mountinfo_path=str(mountinfo),
                        )
                    )

                # 6. Local ext4 filesystem with mismatched uid MUST BE REJECTED
                ext4_file_st = _FakeStat(st_uid=1000, st_mode=stat.S_IFREG | 0o644, st_dev=ext4_dev)
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=ext4_file_st,  # type: ignore[arg-type]
                        dir_st=safe_dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                    )
                )

    def test_read_local_log_tail_still_reads_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "train.log"
            log_path.write_text("line1\nline2\nline3\n", encoding="utf-8")
            content, count, truncated = read_local_log_tail(str(log_path), 2)
            self.assertEqual(content, "line2\nline3")
            self.assertEqual(count, 2)
            self.assertTrue(truncated)


class _MutableMockScheduler:
    def __init__(self, nodes: list[dict], jobs: list[dict] | None = None) -> None:
        self.nodes = nodes
        self.jobs = list(jobs or [])
        self.drained_calls: list[tuple[str, int, str]] = []
        self.resumed_calls: list[tuple[str, int]] = []
        self.list_nodes_hook = None

    def is_available(self) -> bool:
        return True

    def list_nodes(self) -> list[dict]:
        if self.list_nodes_hook is not None:
            return self.list_nodes_hook()
        return self.nodes

    def list_jobs(self) -> list[dict]:
        return self.jobs

    def drain_gpu(self, node: str, idx: int, reason: str) -> None:
        self.drained_calls.append((node, idx, reason))
        for n in self.nodes:
            if n["name"] == node:
                n.setdefault("drainedGpus", []).append({"index": idx, "reason": reason, "uuid": ""})

    def resume_gpu(self, node: str, idx: int) -> None:
        self.resumed_calls.append((node, idx))
        for n in self.nodes:
            if n["name"] == node:
                n["drainedGpus"] = [d for d in n.get("drainedGpus", []) if int(d.get("index", -1)) != idx]


class TestFix2DrainGuardToctouAndSelfHeal(unittest.TestCase):
    def test_pre_drain_live_recheck_aborts_toctou_race(self) -> None:
        stale_nodes = [{"name": "node-a", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
        fresh_nodes = [{"name": "node-a", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": [0]}]
        fresh_jobs = [
            {
                "jobId": "401",
                "name": "train-job",
                "user": "alice",
                "state": "running",
                "nodeList": ["node-a"],
                "allocatedGpuIndicesByNode": {"node-a": [0]},
            }
        ]
        sched = _MutableMockScheduler(nodes=fresh_nodes, jobs=fresh_jobs)
        guard = SingleGpuDrainGuard(sched)

        # Simulate stale T=0 snapshot passed into reconcile_node while live scheduler now shows job 401 running
        res = guard.reconcile_node(
            "node-a",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-A0",
                    "util": 80,
                    "memUsedMiB": 20000,
                    "memTotalMiB": 24576,
                    "processes": [{"pid": 9001, "user": "alice", "name": "python3", "usedMiB": 20000, "smPct": 80.0}],
                }
            ],
            slurm_nodes=stale_nodes,
            slurm_jobs=[],
        )
        self.assertEqual(sched.drained_calls, [])
        self.assertEqual(res["gpuOwners"]["0"]["source"], "slurm")
        self.assertEqual(res["gpuOwners"]["0"]["jobId"], "401")
        self.assertTrue(any(s.get("reason") == "slurm_alloc_recheck_race" for s in res["skipped"]))

    def test_slurm_cgroup_process_never_drained(self) -> None:
        nodes = [{"name": "node-local", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
        sched = _MutableMockScheduler(nodes=nodes, jobs=[])
        guard = SingleGpuDrainGuard(sched)

        # 1. Explicit inSlurmCgroup flag from collector
        res1 = guard.reconcile_node(
            "node-local",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-L0",
                    "util": 90,
                    "memUsedMiB": 18000,
                    "memTotalMiB": 24576,
                    "processes": [
                        {"pid": 5100, "user": "alice", "name": "python3", "usedMiB": 18000, "inSlurmCgroup": True}
                    ],
                }
            ],
            slurm_nodes=nodes,
            slurm_jobs=[],
        )
        self.assertEqual(sched.drained_calls, [])
        self.assertEqual(res1["gpuOwners"]["0"]["source"], "slurm")

        # 2. Local /proc/<pid>/cgroup check when is_local=True
        with mock.patch(
            "rexp.hub.plugins.schedulers.drain_guard._is_pid_in_slurm_cgroup",
            return_value=True,
        ):
            res2 = guard.reconcile_node(
                "node-local",
                gpus=[
                    {
                        "index": 0,
                        "uuid": "GPU-L0",
                        "util": 90,
                        "memUsedMiB": 18000,
                        "memTotalMiB": 24576,
                        "processes": [{"pid": 5101, "user": "alice", "name": "python3", "usedMiB": 18000}],
                    }
                ],
                slurm_nodes=nodes,
                slurm_jobs=[],
                is_local=True,
            )
        self.assertEqual(sched.drained_calls, [])
        self.assertEqual(res2["gpuOwners"]["0"]["source"], "slurm")

    def test_self_heal_stale_external_drain_on_slurm_owned_gpu_and_preserve_foreign_or_fault(self) -> None:
        nodes = [
            {
                "name": "node-heal",
                "gpusTotal": 3,
                "allocatedGpuIndices": [0, 1, 2],
                "drainedGpus": [
                    {"index": 0, "uuid": "GPU-H0", "reason": "external_process:alice_pid4001"},
                    {"index": 1, "uuid": "GPU-H1", "reason": "external_process:bob_pid4002"},
                    {"index": 2, "uuid": "GPU-H2", "reason": "hardware_fault:ecc_uncorrectable"},
                ],
            }
        ]
        jobs = [
            {
                "jobId": "501",
                "name": "j0",
                "user": "alice",
                "state": "running",
                "nodeList": ["node-heal"],
                "allocatedGpuIndicesByNode": {"node-heal": [0, 1, 2]},
            }
        ]
        sched = _MutableMockScheduler(nodes=nodes, jobs=jobs)
        guard = SingleGpuDrainGuard(sched)

        res = guard.reconcile_node(
            "node-heal",
            gpus=[
                # GPU 0: only Slurm owner's process -> stale external_process drain MUST self-heal!
                {
                    "index": 0,
                    "uuid": "GPU-H0",
                    "memUsedMiB": 12000,
                    "memTotalMiB": 24576,
                    "processes": [{"pid": 4001, "user": "alice", "name": "python3", "usedMiB": 12000}],
                },
                # GPU 1: foreign user bob still running -> MUST keep drain intact!
                {
                    "index": 1,
                    "uuid": "GPU-H1",
                    "memUsedMiB": 12000,
                    "memTotalMiB": 24576,
                    "processes": [{"pid": 4002, "user": "bob", "name": "python3", "usedMiB": 12000}],
                },
                # GPU 2: hardware_fault: -> NEVER auto-resume!
                {
                    "index": 2,
                    "uuid": "GPU-H2",
                    "memUsedMiB": 0,
                    "memTotalMiB": 24576,
                    "processes": [],
                },
            ],
            slurm_nodes=nodes,
            slurm_jobs=jobs,
        )
        self.assertEqual(sched.resumed_calls, [("node-heal", 0)])
        self.assertEqual(len(res["actions"]), 1)
        self.assertEqual(res["actions"][0]["action"], "resume_slurm_owned_stale_external")
        remaining_idxs = {int(d["index"]) for d in res["drainedGpus"]}
        self.assertEqual(remaining_idxs, {1, 2})

    def test_external_confirm_debounce_and_state_pruning(self) -> None:
        nodes = [{"name": "node-deb", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
        sched = _MutableMockScheduler(nodes=nodes, jobs=[])
        guard = SingleGpuDrainGuard(sched, external_confirm_ticks=2)
        heavy_gpu = [
            {
                "index": 0,
                "uuid": "GPU-D0",
                "memUsedMiB": 20000,
                "memTotalMiB": 24576,
                "processes": [{"pid": 7777, "user": "carol", "name": "python3", "usedMiB": 20000}],
            }
        ]
        res1 = guard.reconcile_node("node-deb", gpus=heavy_gpu, slurm_nodes=nodes, slurm_jobs=[])
        self.assertEqual(sched.drained_calls, [])
        self.assertTrue(any(s.get("reason") == "external_confirm_debounce" for s in res1["skipped"]))

        res2 = guard.reconcile_node("node-deb", gpus=heavy_gpu, slurm_nodes=nodes, slurm_jobs=[])
        self.assertEqual(len(sched.drained_calls), 1)
        self.assertEqual(res2["actions"][0]["action"], "drain")

        # Pruning removed nodes in reconcile_all
        store = TelemetryStore(sqlite_path=":memory:")
        try:
            guard._last_slurm_alloc["ghost-node"] = {0}
            guard._post_release_ticks[("ghost-node", 0)] = 1
            guard._ext_confirm_ticks[("ghost-node", 0)] = 1
            guard.reconcile_all(store, require_fresh=False)
            self.assertNotIn("ghost-node", guard._last_slurm_alloc)
            self.assertNotIn(("ghost-node", 0), guard._post_release_ticks)
            self.assertNotIn(("ghost-node", 0), guard._ext_confirm_ticks)
        finally:
            store.close()


class _ScriptedPreemptProbe:
    def __init__(self) -> None:
        self.gpus: list[dict] = [
            {"index": 0, "uuid": "GPU-P0", "name": "RTX 4090", "util": 0, "memUsedMiB": 0, "memTotalMiB": 24576},
            {"index": 1, "uuid": "GPU-P1", "name": "RTX 4090", "util": 0, "memUsedMiB": 0, "memTotalMiB": 24576},
        ]
        self.procs: list[dict] = []

    def probe(self) -> tuple[list[dict], list[dict], bool]:
        return list(self.gpus), list(self.procs), True


class TestFix3PreemptDaemonHandoffDeadlock(unittest.TestCase):
    def _make_daemon(self, tmp: Path, *, excluded_gpus: list[int] | None = None) -> PreemptDaemon:
        cfg = PreemptConfig.from_dict(
            {
                "node_id": "preempt-test",
                "slurm_node": "preempt-test",
                "runtime_dir": str(tmp / "rt"),
                "state_db_path": str(tmp / "state.db"),
                "borrow_log_dir": str(tmp / "logs"),
                "enabled_gpus": [0, 1],
                "excluded_gpus": excluded_gpus or [],
                "use_systemd_scope": False,
            }
        )
        return PreemptDaemon(cfg)

    def test_slurm_cgroup_pid_filtered_never_disables_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            daemon = self._make_daemon(Path(tmp_dir))
            try:
                probe = _ScriptedPreemptProbe()
                probe.procs = [{"gpuIndex": 0, "gpuUuid": "GPU-P0", "pid": 44444, "name": "python3", "usedMiB": 8000}]
                daemon.gpu_probe = probe  # type: ignore[assignment]
                with mock.patch("rexp.preempt.daemon._is_slurm_job_pid", return_value=True):
                    daemon.poll_once()
                    daemon.poll_once()
                    daemon.poll_once()
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.IDLE_FREE)
                self.assertIsNone(daemon._machines[0].disabled_reason)
            finally:
                daemon.db.close()

    def test_two_tick_confirmation_and_register_owner_recovery_vs_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            daemon = self._make_daemon(Path(tmp_dir), excluded_gpus=[1])
            try:
                probe = _ScriptedPreemptProbe()
                # Dead PID (guaranteed non-alive)
                dead_pid = 999_991
                probe.procs = [{"gpuIndex": 0, "gpuUuid": "GPU-P0", "pid": dead_pid, "name": "jupyter", "usedMiB": 4000}]
                daemon.gpu_probe = probe  # type: ignore[assignment]

                with mock.patch("rexp.preempt.daemon._is_slurm_job_pid", return_value=False):
                    # Tick 1: streak=1 -> stays IDLE_FREE (no false disable on transient handoff)
                    daemon.poll_once()
                    self.assertEqual(daemon._machines[0].state, GpuPreemptState.IDLE_FREE)

                    # Tick 2: streak=2 -> transitions to DISABLED (external_process:pid=...)
                    daemon.poll_once()
                    self.assertEqual(daemon._machines[0].state, GpuPreemptState.DISABLED)
                    self.assertEqual(daemon._machines[0].disabled_reason, f"external_process:pid={dead_pid}")

                # register_owner on GPU 0 when dead_pid is gone MUST recover DISABLED -> OWNER_ACTIVE!
                with mock.patch("rexp.preempt.daemon._pid_alive", return_value=False):
                    reg0 = daemon.register_owner(job_id="job-101", gpu_index=0, uid=2000)
                self.assertEqual(reg0["state"], GpuPreemptState.OWNER_ACTIVE.value)
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.OWNER_ACTIVE)
                self.assertIsNone(daemon._machines[0].disabled_reason)

                # register_owner on excluded GPU 1 MUST keep it DISABLED (excluded_by_config)!
                self.assertEqual(daemon._machines[1].state, GpuPreemptState.DISABLED)
                self.assertEqual(daemon._machines[1].disabled_reason, "excluded_by_config")
                reg1 = daemon.register_owner(job_id="job-102", gpu_index=1, uid=2000)
                self.assertEqual(reg1["state"], GpuPreemptState.DISABLED.value)
                self.assertEqual(daemon._machines[1].disabled_reason, "excluded_by_config")
            finally:
                daemon.db.close()

    def test_decoupled_external_process_exited_recovers_with_owner_registered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            daemon = self._make_daemon(Path(tmp_dir))
            try:
                probe = _ScriptedPreemptProbe()
                live_ext_pid = os.getpid()  # guaranteed alive during register_owner
                probe.procs = [{"gpuIndex": 0, "gpuUuid": "GPU-P0", "pid": live_ext_pid, "name": "vllm", "usedMiB": 4000}]
                daemon.gpu_probe = probe  # type: ignore[assignment]

                with mock.patch("rexp.preempt.daemon._is_slurm_job_pid", return_value=False):
                    daemon.poll_once()
                    daemon.poll_once()
                    self.assertEqual(daemon._machines[0].state, GpuPreemptState.DISABLED)

                    # Owner arrives while external PID is STILL alive -> stays DISABLED temporarily
                    reg = daemon.register_owner(job_id="job-202", gpu_index=0, uid=2000)
                    self.assertEqual(reg["state"], GpuPreemptState.DISABLED.value)
                    self.assertIn(0, daemon._owners)

                    # External PID exits -> next poll_once MUST recover directly to OWNER_ACTIVE!
                    probe.procs = []
                    daemon.poll_once()
                    self.assertEqual(daemon._machines[0].state, GpuPreemptState.OWNER_ACTIVE)
                    self.assertIsNone(daemon._machines[0].disabled_reason)
            finally:
                daemon.db.close()


class TestFix4CloudFaultIsolationAndHttpBrokenPipe(unittest.TestCase):
    def test_cloud_provider_timeout_isolation_swr_cache_and_dedup(self) -> None:
        release_slow = threading.Event()
        slow_calls = 0
        slow_lock = threading.Lock()
        slow_mode = {"hang": True, "version": 1}

        class _FastAutoDL:
            id = "autodl"

            def is_configured(self) -> bool:
                return True

            def list_instances(self) -> dict:
                return {
                    "configured": True,
                    "instances": [{"id": "ad-1", "provider": "autodl", "name": "fast-gpu", "status": "running"}],
                }

        class _SlowSCNet:
            id = "scnet"

            def is_configured(self) -> bool:
                return True

            def list_instances(self) -> dict:
                nonlocal slow_calls
                with slow_lock:
                    slow_calls += 1
                if slow_mode["hang"]:
                    release_slow.wait(timeout=3.0)
                return {
                    "configured": True,
                    "instances": [
                        {
                            "id": f"sc-{slow_mode['version']}",
                            "provider": "scnet",
                            "name": "scnet-nb",
                            "status": "running",
                        }
                    ],
                }

        class _FakeCtx:
            def __init__(self, providers: dict) -> None:
                self._providers = providers

            def get_provider(self, pid: str):
                return self._providers.get(pid)

            def get_plugin_config(self) -> dict:
                return {}

        ctx = _FakeCtx({"autodl": _FastAutoDL(), "scnet": _SlowSCNet()})
        plugin = CloudModulePlugin(provider_budget_s=0.15)
        try:
            # 1. Cold cache: SCNet hangs -> returns quickly (~0.15s), AutoDL healthy, SCNet stale timeout
            t0 = time.monotonic()
            insts1, states1, any_cfg1 = plugin._fetch_all_cloud_instances(ctx)
            elapsed1 = time.monotonic() - t0
            self.assertLess(elapsed1, 1.5)
            self.assertTrue(any_cfg1)
            self.assertEqual([i["id"] for i in insts1], ["ad-1"])
            self.assertTrue(states1["autodl"]["configured"])
            self.assertNotIn("error", states1["autodl"])
            self.assertTrue(states1["scnet"].get("stale"))
            self.assertIn("Upstream timeout", states1["scnet"].get("error", ""))

            # 2. Second request while first SCNet future is still in-flight -> deduped (slow_calls stays 1!)
            insts2, states2, _ = plugin._fetch_all_cloud_instances(ctx)
            self.assertEqual(slow_calls, 1)
            self.assertEqual([i["id"] for i in insts2], ["ad-1"])
            self.assertTrue(states2["scnet"].get("stale"))

            # 3. Release first slow call so SWR cache gets populated in done_callback
            release_slow.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with plugin._fetch_lock:
                    if "scnet" in plugin._provider_cache and "scnet" not in plugin._inflight_futs:
                        break
                time.sleep(0.02)
            self.assertIn("scnet", plugin._provider_cache)

            # 4. Now make SCNet hang again -> SWR cache serves cached sc-1 with stale=True + AutoDL fresh!
            release_slow.clear()
            slow_mode["hang"] = True
            slow_mode["version"] = 2
            insts3, states3, _ = plugin._fetch_all_cloud_instances(ctx)
            ids3 = sorted(i["id"] for i in insts3)
            self.assertEqual(ids3, ["ad-1", "sc-1"])
            self.assertTrue(states3["scnet"].get("stale"))
            self.assertIn("showing cached snapshot", states3["scnet"].get("error", ""))

            # 5. Query filter (?provider=autodl) fetches only autodl
            router = Router()
            plugin.register_routes(router, ctx)
            matched = router.match("GET", "/api/plugins/cloud/instances")
            self.assertIsNotNone(matched)
            handler, _params = matched
            filtered = handler({"query": {"provider": "autodl"}})
            self.assertEqual(list(filtered["providers"].keys()), ["autodl"])
            self.assertEqual([i["id"] for i in filtered["instances"]], ["ad-1"])
        finally:
            release_slow.set()

    def test_scnet_default_timeout_and_list_instances_budget(self) -> None:
        prov = SCNetProvider(user="u", access_key="ak", secret_key="sk")
        self.assertEqual(prov.timeout_s, 10.0)

        call_count = 0

        def _slow_http(url: str, *, method: str = "GET", headers=None, body=None, timeout_s: float = 10.0) -> dict:
            nonlocal call_count
            call_count += 1
            if url.endswith("/tokens"):
                return {
                    "code": "0",
                    "data": [
                        {"clusterId": "101", "clusterName": "r1", "token": "tok1"},
                        {"clusterId": "102", "clusterName": "r2", "token": "tok2"},
                        {"clusterId": "103", "clusterName": "r3", "token": "tok3"},
                    ],
                }
            if "/center" in url:
                time.sleep(0.3)
                return {"code": "0", "data": {"name": "r", "aiUrls": [{"url": "https://ai.example.com", "enable": True}]}}
            time.sleep(0.3)
            return {"code": "0", "data": {"total": 0, "records": []}}

        prov_budget = SCNetProvider(
            user="u",
            access_key="ak",
            secret_key="sk",
            timeout_s=5.0,
            http_client=_slow_http,
        )
        res = prov_budget.list_instances(total_budget_s=0.5)
        self.assertTrue(res["configured"])
        self.assertIn("regionErrors", res)
        self.assertTrue(any("budget exceeded" in msg for msg in res["regionErrors"].values()))

    def test_http_api_broken_pipe_handled_quietly_without_exception_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            kernel = create_hub_kernel(mock_mode=True, monitoring_mode="on-demand", sqlite_path=":memory:")
            try:
                def _boom(_req: dict) -> dict:
                    raise BrokenPipeError(32, "Broken pipe")

                kernel.router.get("/api/test-broken-pipe", _boom)
                server = make_hub_server(str(Path(tmp_dir) / "hub"), "127.0.0.1", 0, kernel=kernel)
                try:
                    for exc_type in (BrokenPipeError, ConnectionResetError):
                        called = []

                        def _boom(_req: dict, _et=exc_type, _c=called) -> dict:
                            _c.append(True)
                            raise _et(32, "peer closed")

                        path_str = f"/api/plugins/test-disconnect-{exc_type.__name__.lower()}"
                        kernel.router.get(path_str, _boom)
                        handler_cls = server.RequestHandlerClass
                        fake = handler_cls.__new__(handler_cls)
                        fake.server = server
                        fake.command = "GET"
                        fake.path = path_str
                        hdrs = Message()
                        hdrs["Host"] = "127.0.0.1"
                        fake.headers = hdrs
                        fake.request_version = "HTTP/1.1"
                        fake.client_address = ("127.0.0.1", 12345)
                        fake.connection = mock.MagicMock()
                        fake.rfile = mock.MagicMock()
                        fake.wfile = mock.MagicMock()
                        fake.close_connection = False
                        fake._headers_sent = False
                        fake._body_consumed = True
                        fake.respond = mock.MagicMock()

                        http_logger = logging.getLogger("rexp.hub.http_api")
                        with mock.patch.object(http_logger, "exception") as mock_exc_log:
                            fake.handle_request()
                        self.assertEqual(called, [True])
                        mock_exc_log.assert_not_called()
                        fake.respond.assert_not_called()
                        self.assertTrue(fake.close_connection)
                finally:
                    server.server_close()
            finally:
                kernel.stop()


class TestFix5MemoryBoundsAndReclaim(unittest.TestCase):
    def test_zones_cache_evicts_expired_and_enforces_cap(self) -> None:
        plugin = ZonesModulePlugin()
        now = time.monotonic()
        with plugin._cache_lock:
            for i in range(_MAX_CACHE_KEYS + 40):
                # First 20 entries are expired
                ts = now - 60.0 if i < 20 else now
                plugin._cache[("z1", "/mnt/z1", f"k{i}")] = (ts, {"exists": True})
            plugin._prune_cache_locked(now, 30.0)
            self.assertLessEqual(len(plugin._cache), _MAX_CACHE_KEYS)
            for i in range(20):
                self.assertNotIn(("z1", "/mnt/z1", f"k{i}"), plugin._cache)

    def test_preemption_plugin_caps_borrow_map_prunes_pids_and_reuses_executor(self) -> None:
        plugin = CudaCheckpointPreemptionPlugin()
        try:
            with plugin._lock:
                for i in range(_MAX_BORROW_NODE_MAP + 50):
                    plugin._record_borrow_node_locked(f"borrow-{i}", "node-1")
                self.assertEqual(len(plugin._borrow_node_map), _MAX_BORROW_NODE_MAP)
                self.assertNotIn("borrow-0", plugin._borrow_node_map)
                self.assertIn(f"borrow-{_MAX_BORROW_NODE_MAP + 49}", plugin._borrow_node_map)

            ex1 = plugin._get_remote_executor()
            ex2 = plugin._get_remote_executor()
            self.assertIsNotNone(ex1)
            self.assertIs(ex1, ex2)

            # Verify removed nodes are pruned from _cached_pids_by_node (both id and slurmNode)
            store = TelemetryStore(sqlite_path=":memory:")
            try:
                store.upsert_node(
                    {"id": "n-live", "provider": "static", "slurmNode": "sl-live", "preemption": {"enabled": True}}
                )
                ctx = SimpleNamespace(store=store, registry=None)
                with plugin._lock:
                    plugin._cached_pids_by_node["n-gone"] = ({111}, time.monotonic())
                    plugin._cached_pids_by_node["sl-gone"] = ({111}, time.monotonic())
                with mock.patch.object(
                    plugin,
                    "_query_single_node_status",
                    return_value=("n-live", "sl-live", True, {"nodeId": "n-live", "available": True, "gpus": []}, {222}, [], []),
                ):
                    plugin.get_cluster_status(ctx, force_refresh=True)
                self.assertNotIn("n-gone", plugin._cached_pids_by_node)
                self.assertNotIn("sl-gone", plugin._cached_pids_by_node)
                self.assertIn("n-live", plugin._cached_pids_by_node)
            finally:
                store.close()
        finally:
            plugin.stop()
            self.assertIsNone(plugin._get_remote_executor())

    def test_health_plugin_prunes_removed_nodes_and_enforces_cap(self) -> None:
        plugin = HealthModulePlugin()
        store = TelemetryStore(sqlite_path=":memory:")
        try:
            store.upsert_node({"id": "keep-1", "provider": "static"})
            for i in range(100):
                nid = f"ephemeral-{i}"
                plugin._node_lock(nid)
                plugin._last_checked[nid] = time.monotonic()
            # Trigger store-backed prune
            plugin._node_lock("keep-1", store=store)
            self.assertEqual(set(plugin._node_locks.keys()), {"keep-1"})
            self.assertEqual(plugin._last_checked, {})

            # Without store, hard cap must stay <= _MAX_NODE_CACHE_ENTRIES
            for i in range(_MAX_NODE_CACHE_ENTRIES + 40):
                nid = f"unbounded-{i}"
                plugin._node_lock(nid, store=None)
                plugin._last_checked[nid] = time.monotonic()
            self.assertLessEqual(len(plugin._node_locks), _MAX_NODE_CACHE_ENTRIES)
            self.assertLessEqual(len(plugin._last_checked), _MAX_NODE_CACHE_ENTRIES)
        finally:
            store.close()

    def test_slurm_cloud_auto_attach_failures_pruned_and_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mgr = CloudSlurmManager(
                db_path=str(Path(tmp_dir) / "cloud_slurm.db"),
                enabled=False,
                auto_attach_providers=["autodl"],
            )
            try:
                with mgr._auto_attach_lock:
                    for i in range(_MAX_AUTO_ATTACH_FAILURES + 30):
                        mgr._auto_attach_failures[("autodl", f"inst-{i}")] = {
                            "count": 1,
                            "next_retry_mono": time.monotonic() + 60.0,
                            "last_error": "boom",
                        }
                # reconcile_once with empty live snapshot prunes all vanished instances
                res = mgr.reconcile_once(cloud_instances=[], provider_states={})
                self.assertTrue(res["ok"])
                self.assertEqual(len(mgr._auto_attach_failures), 0)
            finally:
                mgr.stop()

    def test_store_cleans_trackers_on_remove_and_identity_replace(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:")
        try:
            store.upsert_node({"id": "cloud-01", "provider": "autodl", "ssh": {"host": "h1.example", "port": 2201}})
            store._empty_gpu_poll_warn_mono["cloud-01"] = 1.0
            store._seen_real_gpu_indices["cloud-01"] = {0, 1}
            store.idle_tracker[("cloud-01", 0)] = (1000, 1.0)
            store.stall_tracker[("cloud-01", 0)] = (1000, 1.0)

            # Replacing node identity (different host/port) clears old trackers
            store.upsert_node({"id": "cloud-01", "provider": "autodl", "ssh": {"host": "h2.example", "port": 2202}})
            self.assertNotIn("cloud-01", store._empty_gpu_poll_warn_mono)
            self.assertNotIn("cloud-01", store._seen_real_gpu_indices)
            self.assertNotIn(("cloud-01", 0), store.idle_tracker)
            self.assertNotIn(("cloud-01", 0), store.stall_tracker)

            # Orphan cleanup works even if node was never in self.nodes
            store._seen_real_gpu_indices["orphan-node"] = {0}
            store._empty_gpu_poll_warn_mono["orphan-node"] = 2.0
            store.idle_tracker[("orphan-node", 0)] = (1000, 1.0)
            removed = store.prune_orphaned_trackers()
            self.assertGreaterEqual(removed, 3)
            self.assertNotIn("orphan-node", store._seen_real_gpu_indices)
        finally:
            store.close()

    def test_hub_service_reuses_node_pool_executor_and_closes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            hub_store = HubStore(Path(tmp_dir) / "hub.db")
            svc = HubService(hub_store)
            try:
                ex = svc._node_pool_executor
                self.assertIsNotNone(ex)
                out = svc._map_nodes(lambda n: n["id"] * 2, [{"id": 1}, {"id": 2}, {"id": 3}])
                self.assertEqual(out, [2, 4, 6])
                self.assertIs(svc._node_pool_executor, ex)
            finally:
                svc.close()
                # Fallback sequential execution after close does not crash
                self.assertEqual(svc._map_nodes(lambda n: n["id"] + 1, [{"id": 10}, {"id": 20}]), [11, 21])
                hub_store.close()

    def test_reclaim_process_memory_and_kernel_interval(self) -> None:
        res = reclaim_process_memory()
        self.assertIn("collected", res)
        self.assertIn("trimmed", res)
        self.assertIsInstance(res["collected"], int)
        self.assertIsInstance(res["trimmed"], bool)

        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="on-demand", sqlite_path=":memory:")
        try:
            self.assertIsInstance(kernel, HubKernel)
            # Before 300s elapsed -> skipped (returns None)
            self.assertIsNone(kernel._maybe_reclaim_memory(now_mono=kernel._last_mem_reclaim_mono + 10.0))
            # After 300s elapsed -> runs reclaim
            out = kernel._maybe_reclaim_memory(now_mono=kernel._last_mem_reclaim_mono + 301.0)
            self.assertIsNotNone(out)
            self.assertIn("collected", out or {})
        finally:
            kernel.stop()


if __name__ == "__main__":
    unittest.main()
