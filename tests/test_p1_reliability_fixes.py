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

from concurrent.futures import CancelledError
from email.message import Message
import json
import logging
import os
from pathlib import Path
import stat
import subprocess
import sys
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
    _SAFE_REMOTE_LOG_TAIL_PY_Z64,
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
                squashed_file_st = _FakeStat(st_uid=1000, st_mode=stat.S_IFREG | 0o664, st_dev=nfs_dev)

                # 1. Non-dropped non-root reader (euid=2000 != st_uid=1000) reading NFSv4 0664 in 0755 dir -> ALLOWED
                self.assertTrue(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=squashed_file_st,  # type: ignore[arg-type]
                        dir_st=safe_dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                        reader_euid=2000,
                    )
                )

                # 1b. Non-dropped reader MUST NOT disclose its own service-account files (st_uid == reader_euid)
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=squashed_file_st,  # type: ignore[arg-type]
                        dir_st=safe_dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                        reader_euid=1000,
                    )
                )

                # 1c. Root reader (euid == 0) MUST NEVER use non-dropped bypass
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=squashed_file_st,  # type: ignore[arg-type]
                        dir_st=safe_dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                        reader_euid=0,
                    )
                )

                # 1d. Non-dropped reader MUST REJECT non-world-readable victim files (0600 / 0640)
                for priv_mode in (0o600, 0o640):
                    priv_file_st = _FakeStat(st_uid=1000, st_mode=stat.S_IFREG | priv_mode, st_dev=nfs_dev)
                    self.assertFalse(
                        _is_network_fs_squashed_owner_allowed(
                            file_st=priv_file_st,  # type: ignore[arg-type]
                            dir_st=safe_dir_st,  # type: ignore[arg-type]
                            root_norm="/mnt/shared-disk/users/alice/runs",
                            mountinfo_path=str(mountinfo),
                            reader_euid=2000,
                        )
                    )

                # 1e. Non-dropped reader MUST REJECT files inside any non-world-traversable dir (0700 / 0750)
                priv_dir_st = _FakeStat(st_uid=1000, st_mode=stat.S_IFDIR | 0o700, st_dev=nfs_dev)
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=squashed_file_st,  # type: ignore[arg-type]
                        dir_st=safe_dir_st,  # type: ignore[arg-type]
                        traversed_dir_stats=[priv_dir_st, safe_dir_st],  # type: ignore[list-item]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                        reader_euid=2000,
                    )
                )

                # 1f. Reader genuinely dropped to expected_uid CAN read 0600 in 0700 on NFS (kernel enforced DAC)
                priv_file_0600 = _FakeStat(st_uid=65534, st_mode=stat.S_IFREG | 0o600, st_dev=nfs_dev)
                self.assertTrue(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=priv_file_0600,  # type: ignore[arg-type]
                        dir_st=priv_dir_st,  # type: ignore[arg-type]
                        traversed_dir_stats=[priv_dir_st],  # type: ignore[list-item]
                        root_norm="/mnt/shared-disk/users/alice/runs",
                        mountinfo_path=str(mountinfo),
                        reader_euid=2002,
                        expected_uid=2002,
                        dropped_to_expected=True,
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
                        reader_euid=2000,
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
                        reader_euid=2000,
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
                        reader_euid=2000,
                    )
                )

                # 5. Strict temp/cloud-user roots (INCLUDING exact /root/autodl-tmp/rexp-users without trailing slash) MUST BE REJECTED
                for strict_root in (
                    "/tmp",
                    "/tmp/rexp-logs",
                    "/var/tmp/logs",
                    "/scratch/job-1",
                    "/root/autodl-tmp/rexp-users",
                    "/root/autodl-tmp/rexp-users/",
                    "/root/autodl-tmp/rexp-users/alice",
                ):
                    self.assertTrue(_is_strict_uid_log_root(strict_root), msg=f"Expected strict root: {strict_root}")
                    self.assertFalse(
                        _is_network_fs_squashed_owner_allowed(
                            file_st=squashed_file_st,  # type: ignore[arg-type]
                            dir_st=safe_dir_st,  # type: ignore[arg-type]
                            root_norm=strict_root,
                            mountinfo_path=str(mountinfo),
                            reader_euid=2000,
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
                        reader_euid=2000,
                    )
                )

    def test_decompressed_remote_log_tail_subprocess_nfs_oracle_and_strict_root(self) -> None:
        """Decompress _SAFE_REMOTE_LOG_TAIL_PY_Z64 and run it in a real Python subprocess."""
        harness = r"""
import base64, builtins, io, json, os, stat, sys, zlib

cfg = json.loads(sys.argv[1])
z64 = sys.argv[2]
script_argv = sys.argv[3:]
src = zlib.decompress(base64.b64decode(z64)).decode("utf-8")

nfs_dev = (0 << 8) | 47
mountinfo_text = "55 22 0:47 / /mnt/shared-disk rw - nfs4 storage.local:/export rw\n"
payload = b"alpha\nbeta\ngamma\n"

class _S:
    def __init__(self, uid, mode, dev, size=0):
        self.st_uid = uid
        self.st_mode = mode
        self.st_dev = dev
        self.st_size = size

fd_map = {}
next_fd = [1000]
file_pos = {}
root_dir = cfg["root"]
sub_modes = cfg["dir_modes"]
file_mode = cfg["file_mode"]
file_uid = cfg["file_uid"]
euid_val = [cfg["euid"]]

def _fake_open(path, flags, mode=0o777, *, dir_fd=None):
    fd = next_fd[0]
    next_fd[0] += 1
    if dir_fd is None:
        fd_map[fd] = ("dir", 0, _S(file_uid, stat.S_IFDIR | sub_modes[0], nfs_dev))
    elif flags & getattr(os, "O_DIRECTORY", 0):
        _, depth, _ = fd_map[dir_fd]
        nd = min(depth + 1, len(sub_modes) - 1)
        fd_map[fd] = ("dir", nd, _S(file_uid, stat.S_IFDIR | sub_modes[nd], nfs_dev))
    else:
        fd_map[fd] = ("file", -1, _S(file_uid, stat.S_IFREG | file_mode, nfs_dev, len(payload)))
        file_pos[fd] = 0
    return fd

def _fake_fstat(fd):
    return fd_map[fd][2]

def _fake_read(fd, n):
    pos = file_pos.get(fd, 0)
    chunk = payload[pos:pos + n]
    file_pos[fd] = pos + len(chunk)
    return chunk

def _fake_lseek(fd, pos, how):
    file_pos[fd] = pos
    return pos

def _fake_close(fd):
    fd_map.pop(fd, None)
    file_pos.pop(fd, None)

real_open = builtins.open
def _patched_builtin_open(path, *a, **kw):
    if str(path) == "/proc/self/mountinfo":
        return io.StringIO(mountinfo_text)
    return real_open(path, *a, **kw)

os.open = _fake_open
os.fstat = _fake_fstat
os.read = _fake_read
os.lseek = _fake_lseek
os.close = _fake_close
os.O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0x20000)
os.O_DIRECTORY = getattr(os, "O_DIRECTORY", 0x10000)
os.supports_dir_fd = {os.open}
os.geteuid = lambda: euid_val[0]
os.major = lambda d: d >> 8
os.minor = lambda d: d & 0xFF
os.path.realpath = lambda p: p
os.path.islink = lambda p: False
os.setgroups = lambda g: None
os.setgid = lambda g: None
def _fake_setuid(u):
    euid_val[0] = u
os.setuid = _fake_setuid
builtins.open = _patched_builtin_open
sys.argv = ["remote_tail.py"] + script_argv
exec(compile(src, "<_SAFE_REMOTE_LOG_TAIL_PY_Z64>", "exec"), {"__name__": "__main__"})
"""

        def _run_case(
            *,
            root: str,
            target: str,
            expected_uid: int,
            euid: int,
            file_uid: int,
            file_mode: int,
            dir_modes: list[int],
        ) -> subprocess.CompletedProcess[str]:
            cfg_json = json.dumps(
                {
                    "root": root,
                    "euid": euid,
                    "file_uid": file_uid,
                    "file_mode": file_mode,
                    "dir_modes": dir_modes,
                }
            )
            return subprocess.run(
                [
                    sys.executable,
                    "-c",
                    harness,
                    cfg_json,
                    _SAFE_REMOTE_LOG_TAIL_PY_Z64,
                    target,
                    "2",
                    "4096",
                    str(expected_uid),
                    "",
                    "0",
                    root,
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )

        # 1. Valid NFSv4 all_squash: non-root reader (euid=2000) reading 0664 file in 0775 dirs owned by 65534 -> PASS
        ok_res = _run_case(
            root="/mnt/shared-disk/users",
            target="/mnt/shared-disk/users/alice/train.log",
            expected_uid=2002,
            euid=2000,
            file_uid=65534,
            file_mode=0o664,
            dir_modes=[0o755, 0o775],
        )
        self.assertEqual(ok_res.returncode, 0, msg=ok_res.stderr)
        self.assertEqual(ok_res.stdout, "beta\ngamma\n")

        # 2. Victim 0600 file on NFS -> REJECTED (exit 44)
        res_0600 = _run_case(
            root="/mnt/shared-disk/users",
            target="/mnt/shared-disk/users/victim/secret.log",
            expected_uid=2002,
            euid=2000,
            file_uid=65534,
            file_mode=0o600,
            dir_modes=[0o755, 0o775],
        )
        self.assertEqual(res_0600.returncode, 44)
        self.assertIn("REXP_LOG_FORBIDDEN_OWNER", res_0600.stderr)

        # 3. Victim 0700 intermediate directory on NFS -> REJECTED (exit 44)
        res_0700 = _run_case(
            root="/mnt/shared-disk/users",
            target="/mnt/shared-disk/users/victim/sub/train.log",
            expected_uid=2002,
            euid=2000,
            file_uid=65534,
            file_mode=0o664,
            dir_modes=[0o755, 0o700, 0o755],
        )
        self.assertEqual(res_0700.returncode, 44)
        self.assertIn("REXP_LOG_FORBIDDEN_OWNER", res_0700.stderr)

        # 4. Reader's own service-account file (st_uid == euid) -> REJECTED (exit 44)
        res_svc = _run_case(
            root="/mnt/shared-disk/users",
            target="/mnt/shared-disk/users/svc/token.log",
            expected_uid=2002,
            euid=2000,
            file_uid=2000,
            file_mode=0o664,
            dir_modes=[0o755, 0o775],
        )
        self.assertEqual(res_svc.returncode, 44)
        self.assertIn("REXP_LOG_FORBIDDEN_OWNER", res_svc.stderr)

        # 5. Exact /root/autodl-tmp/rexp-users (no trailing slash) -> STRICTLY REJECTED (exit 44)
        res_strict = _run_case(
            root="/root/autodl-tmp/rexp-users",
            target="/root/autodl-tmp/rexp-users/alice/train.log",
            expected_uid=2002,
            euid=2000,
            file_uid=65534,
            file_mode=0o664,
            dir_modes=[0o755, 0o775],
        )
        self.assertEqual(res_strict.returncode, 44)
        self.assertIn("REXP_LOG_FORBIDDEN_OWNER", res_strict.stderr)

    def test_read_local_log_tail_still_reads_regular_file_and_enforces_allowed_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "logs"
            sub = root / "alice"
            sub.mkdir(parents=True)
            log_path = sub / "train.log"
            log_path.write_text("line1\nline2\nline3\n", encoding="utf-8")
            content, count, truncated = read_local_log_tail(str(log_path), 2)
            self.assertEqual(content, "line2\nline3")
            self.assertEqual(count, 2)
            self.assertTrue(truncated)

            # With allowed_root: nested file succeeds, outside file is rejected
            c2, n2, t2 = read_local_log_tail(str(log_path), 2, allowed_root=str(root))
            self.assertEqual(c2, "line2\nline3")
            self.assertEqual(n2, 2)
            self.assertTrue(t2)

            outside = Path(tmp_dir) / "outside.log"
            outside.write_text("secret\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                read_local_log_tail(str(outside), 2, allowed_root=str(root))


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

    def test_pre_drain_recheck_protects_fresh_hardware_fault_caches_once_and_fails_closed(self) -> None:
        stale_nodes = [{"name": "node-b", "gpusTotal": 2, "drainedGpus": [], "allocatedGpuIndices": []}]
        fresh_nodes = [
            {
                "name": "node-b",
                "gpusTotal": 2,
                "allocatedGpuIndices": [],
                "drainedGpus": [
                    {"index": 0, "uuid": "GPU-B0", "reason": "hardware_fault:ecc_page_retired"},
                ],
            }
        ]
        sched = _MutableMockScheduler(nodes=fresh_nodes, jobs=[])
        list_calls = 0

        def _counting_list_nodes() -> list[dict]:
            nonlocal list_calls
            list_calls += 1
            return fresh_nodes

        sched.list_nodes_hook = _counting_list_nodes
        guard = SingleGpuDrainGuard(sched)

        res = guard.reconcile_node(
            "node-b",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-B0",
                    "memUsedMiB": 20000,
                    "memTotalMiB": 24576,
                    "processes": [{"pid": 8001, "user": "alice", "name": "python3", "usedMiB": 20000}],
                },
                {
                    "index": 1,
                    "uuid": "GPU-B1",
                    "memUsedMiB": 20000,
                    "memTotalMiB": 24576,
                    "processes": [{"pid": 8002, "user": "bob", "name": "python3", "usedMiB": 20000}],
                },
            ],
            slurm_nodes=stale_nodes,
            slurm_jobs=[],
        )
        # Cached ONCE per reconcile_node (not O(N_gpus))!
        self.assertEqual(list_calls, 1)
        # GPU 0 fresh hardware_fault MUST NOT be overwritten; GPU 1 drains normally
        self.assertEqual(len(sched.drained_calls), 1)
        self.assertEqual(sched.drained_calls[0][1], 1)
        self.assertTrue(any("protected_drain_recheck:hardware_fault:" in s["reason"] for s in res["skipped"]))
        drained_by_idx = {int(d["index"]): d for d in res["drainedGpus"]}
        self.assertEqual(drained_by_idx[0]["reason"], "hardware_fault:ecc_page_retired")

        # Live recheck failure MUST fail closed (never drain blind)
        sched_err = _MutableMockScheduler(nodes=stale_nodes, jobs=[])

        def _boom() -> list[dict]:
            raise RuntimeError("scontrol timeout")

        sched_err.list_nodes_hook = _boom
        guard_err = SingleGpuDrainGuard(sched_err)
        res_err = guard_err.reconcile_node(
            "node-b",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-B0",
                    "memUsedMiB": 20000,
                    "memTotalMiB": 24576,
                    "processes": [{"pid": 8003, "user": "alice", "name": "python3", "usedMiB": 20000}],
                }
            ],
            slurm_nodes=stale_nodes,
            slurm_jobs=[],
        )
        self.assertEqual(sched_err.drained_calls, [])
        self.assertTrue(any(s.get("reason") == "slurm_recheck_failed" for s in res_err["skipped"]))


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

    def test_multi_external_pid_blocks_recovery_idempotent_recovers_and_blocks_state_b_lend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cfg = PreemptConfig.from_dict(
                {
                    "node_id": "preempt-multi",
                    "slurm_node": "preempt-multi",
                    "runtime_dir": str(tmp / "rt"),
                    "state_db_path": str(tmp / "state.db"),
                    "borrow_log_dir": str(tmp / "logs"),
                    "enabled_gpus": [0],
                    "use_systemd_scope": False,
                    "external_confirm_ticks": 3,
                }
            )
            self.assertEqual(cfg.external_confirm_ticks, 3)
            daemon = PreemptDaemon(cfg)
            self.assertEqual(daemon._external_confirm_ticks, 3)
            try:
                probe = _ScriptedPreemptProbe()
                dead_pid_1 = 999_991
                live_pid_2 = os.getpid()
                probe.procs = [
                    {"gpuIndex": 0, "gpuUuid": "GPU-P0", "pid": dead_pid_1, "name": "ext1", "usedMiB": 2000},
                    {"gpuIndex": 0, "gpuUuid": "GPU-P0", "pid": live_pid_2, "name": "ext2", "usedMiB": 2000},
                ]
                daemon.gpu_probe = probe  # type: ignore[assignment]

                with mock.patch("rexp.preempt.daemon._is_slurm_job_pid", return_value=False):
                    # Needs 3 ticks per config.external_confirm_ticks
                    daemon.poll_once()
                    daemon.poll_once()
                    self.assertEqual(daemon._machines[0].state, GpuPreemptState.IDLE_FREE)
                    daemon.poll_once()
                    self.assertEqual(daemon._machines[0].state, GpuPreemptState.DISABLED)
                    self.assertEqual(daemon._machines[0].disabled_reason, f"external_process:pid={dead_pid_1}")

                    # Even though dead_pid_1 is dead, live_pid_2 is STILL alive in _live_procs -> MUST stay DISABLED!
                    def _alive_only_pid2(p: int | None) -> bool:
                        return p == live_pid_2

                    with mock.patch("rexp.preempt.daemon._pid_alive", side_effect=_alive_only_pid2):
                        reg1 = daemon.register_owner(job_id="job-multi-1", gpu_index=0, uid=2000)
                        self.assertEqual(reg1["state"], GpuPreemptState.DISABLED.value)

                    # Once live_pid_2 also dies, idempotent register_owner MUST recover DISABLED -> OWNER_ACTIVE!
                    with mock.patch("rexp.preempt.daemon._pid_alive", return_value=False):
                        reg2 = daemon.register_owner(job_id="job-multi-1", gpu_index=0, uid=2000)
                        self.assertEqual(reg2["state"], GpuPreemptState.OWNER_ACTIVE.value)

                    # State B lending MUST NOT trigger when ext_pids is non-empty on OWNER_ACTIVE GPU!
                    probe.procs = [
                        {"gpuIndex": 0, "gpuUuid": "GPU-P0", "pid": live_pid_2, "name": "ext2", "usedMiB": 2000},
                    ]
                    fake_decision = SimpleNamespace(
                        should_lend=True,
                        idle_streak_s=120.0,
                        effective_threshold_s=60.0,
                        predicted_idle_s=300.0,
                    )
                    with (
                        mock.patch.object(daemon._trackers[0], "update", return_value=fake_decision),
                        mock.patch.object(daemon, "_try_lend_owner_gpu_locked") as mock_lend,
                    ):
                        daemon.poll_once()
                    mock_lend.assert_not_called()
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

            # 4. Now make SCNet hang again -> SWR cache serves cached sc-1 with stale=True + cachedAgeSeconds + AutoDL fresh!
            release_slow.clear()
            slow_mode["hang"] = True
            slow_mode["version"] = 2
            insts3, states3, _ = plugin._fetch_all_cloud_instances(ctx)
            ids3 = sorted(i["id"] for i in insts3)
            self.assertEqual(ids3, ["ad-1", "sc-1"])
            self.assertTrue(states3["scnet"].get("stale"))
            self.assertIn("cachedAgeSeconds", states3["scnet"])
            self.assertIn("showing cached snapshot", states3["scnet"].get("error", ""))

            # 4b. allow_stale=False MUST NOT serve stale cached snapshot (used by CloudSlurmManager reconciler)
            insts_no_stale, states_no_stale, _ = plugin._fetch_all_cloud_instances(ctx, allow_stale=False)
            self.assertEqual([i["id"] for i in insts_no_stale], ["ad-1"])
            self.assertTrue(states_no_stale["scnet"].get("stale"))
            self.assertNotIn("showing cached snapshot", states_no_stale["scnet"].get("error", ""))

            # 4c. Expired cache TTL (max_stale_s) MUST NOT be served
            with plugin._fetch_lock:
                plugin._provider_cache["scnet"]["ts"] = time.monotonic() - 999.0
            insts_expired, states_expired, _ = plugin._fetch_all_cloud_instances(ctx, allow_stale=True)
            self.assertEqual([i["id"] for i in insts_expired], ["ad-1"])
            self.assertTrue(states_expired["scnet"].get("stale"))
            self.assertNotIn("scnet", plugin._provider_cache)

            # 5. Query filter (?provider=autodl) fetches only autodl
            from rexp.hub.kernel.contracts import AuthContext as _AuthContext

            router = Router()
            plugin.register_routes(router, ctx)
            matched = router.match("GET", "/api/plugins/cloud/instances")
            self.assertIsNotNone(matched)
            handler, _params = matched
            filtered = handler(
                {
                    "query": {"provider": "autodl"},
                    "user": _AuthContext(user_id="tester", name="Tester", role="viewer", strategy="none"),
                }
            )
            self.assertEqual(list(filtered["providers"].keys()), ["autodl"])
            self.assertEqual([i["id"] for i in filtered["instances"]], ["ad-1"])

            # 6. reload_manifest() clears _provider_cache
            with plugin._fetch_lock:
                plugin._provider_cache["autodl"] = {"ts": time.monotonic(), "instances": [], "state": {}, "configured": True}
            plugin.reload_manifest(None)
            self.assertEqual(plugin._provider_cache, {})
        finally:
            release_slow.set()
            plugin.stop()

    def test_cloud_region_errors_do_not_poison_cache_and_is_configured_exception_isolated(self) -> None:
        class _PartialSCNet:
            id = "scnet"

            def is_configured(self) -> bool:
                return True

            def list_instances(self) -> dict:
                return {
                    "configured": True,
                    "instances": [{"id": "sc-partial", "provider": "scnet", "status": "running"}],
                    "regionErrors": {"102": "timeout"},
                }

        class _BrokenIsConfigured:
            id = "autodl"

            def is_configured(self) -> bool:
                raise RuntimeError("corrupt credentials file")

            def list_instances(self) -> dict:
                return {"configured": False, "instances": []}

        class _FakeCtx:
            def __init__(self, providers: dict) -> None:
                self._providers = providers

            def get_provider(self, pid: str):
                return self._providers.get(pid)

            def get_plugin_config(self) -> dict:
                return {}

        ctx = _FakeCtx({"scnet": _PartialSCNet(), "autodl": _BrokenIsConfigured()})
        plugin = CloudModulePlugin(provider_budget_s=1.0)
        try:
            insts, states, _ = plugin._fetch_all_cloud_instances(ctx)
            self.assertEqual([i["id"] for i in insts], ["sc-partial"])
            self.assertIn("regionErrors", states["scnet"])
            # Partial result with regionErrors MUST NOT poison _provider_cache!
            self.assertNotIn("scnet", plugin._provider_cache)
            # Broken is_configured() MUST be isolated into autodl error state
            self.assertIn("corrupt credentials", states["autodl"].get("error", ""))
        finally:
            plugin.stop()

    def test_cloud_slurm_reconcile_skips_stale_error_and_region_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mgr = CloudSlurmManager(
                db_path=str(Path(tmp_dir) / "cloud_slurm.db"),
                enabled=False,
                auto_attach_providers=["autodl", "scnet"],
            )
            try:
                now_ms = int(time.time() * 1000)
                with mgr._db_lock:
                    mgr._conn.execute(
                        """
                        INSERT INTO cloud_slurm_attachments (
                            provider, instance_id, node_name, partition, local_port,
                            ssh_host, ssh_port, ssh_user, gpu_type, gpu_count,
                            status, attached_at_ms, updated_at_ms, created_by
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "autodl",
                            "ad-attached",
                            "cloud-autodl-1",
                            "zone-cloud",
                            16818,
                            "cloud.example",
                            22001,
                            "root",
                            "rtx4090",
                            1,
                            "attached",
                            now_ms - 10_000,
                            now_ms - 10_000,
                            "test",
                        ),
                    )
                    mgr._conn.commit()
                with mgr._auto_attach_lock:
                    mgr._auto_attach_failures[("autodl", "ad-backoff")] = {
                        "count": 2,
                        "next_retry_mono": time.monotonic() + 60.0,
                        "last_error": "transient",
                    }

                with (
                    mock.patch.object(mgr, "detach") as mock_detach,
                    mock.patch.object(mgr, "attach") as mock_attach,
                ):
                    # 1. stale=True with stopped live status + running auto-attach candidate -> ALL skipped!
                    res1 = mgr.reconcile_once(
                        cloud_instances=[
                            {"provider": "autodl", "id": "ad-attached", "status": "stopped"},
                            {
                                "provider": "autodl",
                                "id": "ad-new",
                                "status": "running",
                                "gpuCount": 1,
                                "ssh": {"host": "cloud.example", "port": 22002, "user": "root"},
                            },
                        ],
                        provider_states={"autodl": {"configured": True, "stale": True}},
                    )
                    self.assertTrue(res1["ok"])
                    mock_detach.assert_not_called()
                    mock_attach.assert_not_called()
                    self.assertIn(("autodl", "ad-backoff"), mgr._auto_attach_failures)

                    # 2. regionErrors truthy with missing attached + running candidate -> ALL skipped!
                    res2 = mgr.reconcile_once(
                        cloud_instances=[
                            {
                                "provider": "autodl",
                                "id": "ad-new",
                                "status": "running",
                                "gpuCount": 1,
                                "ssh": {"host": "cloud.example", "port": 22002, "user": "root"},
                            }
                        ],
                        provider_states={"autodl": {"configured": True, "regionErrors": {"r1": "timeout"}}},
                    )
                    self.assertTrue(res2["ok"])
                    mock_detach.assert_not_called()
                    mock_attach.assert_not_called()
                    self.assertIn(("autodl", "ad-backoff"), mgr._auto_attach_failures)
            finally:
                mgr.stop()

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

    def test_scnet_concurrent_regions_hung_cluster_does_not_starve_healthy_clusters(self) -> None:
        release_hung = threading.Event()
        seen_token_timeouts: list[float] = []

        def _mixed_http(url: str, *, method: str = "GET", headers=None, body=None, timeout_s: float = 10.0) -> dict:
            if url.endswith("/tokens"):
                seen_token_timeouts.append(timeout_s)
                return {
                    "code": "0",
                    "data": [
                        {"clusterId": "101", "clusterName": "hung-cluster", "token": "tok-hung"},
                        {"clusterId": "102", "clusterName": "fast-cluster", "token": "tok-fast"},
                    ],
                }
            tok = (headers or {}).get("token", "")
            if "/center" in url:
                if tok == "tok-hung":
                    release_hung.wait(timeout=3.0)
                    return {"code": "0", "data": {"name": "hung", "aiUrls": [{"url": "https://hung.example", "enable": True}]}}
                return {"code": "0", "data": {"name": "fast", "aiUrls": [{"url": "https://fast.example", "enable": True}]}}
            return {
                "code": "0",
                "data": {
                    "total": 1,
                    "records": [
                        {"id": "nb-fast-1", "notebookName": "fast-nb", "notebookStatus": "running", "acceleratorNumber": 1}
                    ],
                },
            }

        prov = SCNetProvider(
            user="u",
            access_key="ak",
            secret_key="sk",
            timeout_s=10.0,
            http_client=_mixed_http,
        )
        try:
            t0 = time.monotonic()
            res = prov.list_instances(total_budget_s=0.35)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.5)
            self.assertTrue(seen_token_timeouts and seen_token_timeouts[0] <= 0.4)
            self.assertEqual([i["id"] for i in res["instances"]], ["nb-fast-1"])
            self.assertIn("101", res.get("regionErrors") or {})
            self.assertNotIn("102", res.get("regionErrors") or {})
        finally:
            release_hung.set()

    def test_http_api_broken_pipe_handled_quietly_without_exception_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            kernel = create_hub_kernel(mock_mode=True, monitoring_mode="on-demand", sqlite_path=":memory:")
            try:
                def _boom(_req: dict) -> dict:
                    raise BrokenPipeError(32, "Broken pipe")

                kernel.router.get("/api/test-broken-pipe", _boom)
                server = make_hub_server(str(Path(tmp_dir) / "hub"), "127.0.0.1", 0, kernel=kernel)
                try:
                    for exc_type in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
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

                    # respond() itself MUST also catch ConnectionError (e.g., disconnect during error response write)
                    handler_cls = server.RequestHandlerClass
                    fake_resp = handler_cls.__new__(handler_cls)
                    fake_resp.server = server
                    fake_resp.command = "GET"
                    fake_resp.path = "/api/healthz"
                    fake_resp.request_version = "HTTP/1.1"
                    fake_resp.close_connection = False
                    fake_resp._headers_sent = False
                    fake_resp.wfile = mock.MagicMock()
                    fake_resp.wfile.write.side_effect = ConnectionAbortedError(10053, "aborted")
                    fake_resp.send_response = mock.MagicMock()
                    fake_resp.send_header = mock.MagicMock()
                    fake_resp.end_headers = mock.MagicMock()
                    fake_resp.respond(500, {"error": "boom"})
                    self.assertTrue(fake_resp.close_connection)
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

    def test_hub_service_prunes_removed_nodes_and_handles_cancelled_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            hub_store = HubStore(Path(tmp_dir) / "hub.db")
            svc = HubService(hub_store)
            try:
                with svc._cache_lock:
                    svc._initialized_nodes.add("removed-node")
                    svc._zero_util_since[("removed-node", 0)] = ("vram", time.monotonic())
                svc.cluster_overview(force_refresh=True)
                self.assertNotIn("removed-node", svc._initialized_nodes)
                self.assertNotIn(("removed-node", 0), svc._zero_util_since)

                # CancelledError from future.result() falls back cleanly to sequential execution
                fake_fut = mock.MagicMock()
                fake_fut.result.side_effect = CancelledError()
                with mock.patch.object(svc._node_pool_executor, "submit", return_value=fake_fut):
                    out = svc._map_nodes(lambda n: n["id"] * 3, [{"id": 2}, {"id": 4}])
                self.assertEqual(out, [6, 12])
            finally:
                svc.close()
                hub_store.close()

    def test_kernel_stop_shuts_down_preemption_and_cloud_executors_and_housekeeping_runs(self) -> None:
        kernel = create_hub_kernel(
            mock_mode=False,
            monitoring_mode="on-demand",
            sqlite_path=":memory:",
            drain_guard_interval_s=0.0,
        )
        try:
            cloud_mod = kernel.plugin_host.modules["cloud"]["plugin"]
            preempt_plug = kernel.plugin_host.preemption_hooks["cuda-checkpoint"]["plugin"]
            cloud_ex = cloud_mod._get_fetch_executor()
            preempt_ex = preempt_plug._get_remote_executor()
            self.assertIsNotNone(cloud_ex)
            self.assertIsNotNone(preempt_ex)
            # Housekeeping background thread is active even when drain_guard_interval_s == 0
            self.assertIsNotNone(kernel._bg_thread)
            self.assertTrue(kernel._bg_thread.is_alive())
            self.assertEqual(kernel._bg_thread.name, "rexp-housekeeping")
        finally:
            kernel.stop()

        self.assertIsNone(cloud_mod._fetch_executor)
        self.assertTrue(cloud_mod._stopped)
        self.assertIsNone(preempt_plug._remote_executor)
        self.assertTrue(preempt_plug._stopped)
        self.assertTrue(getattr(cloud_ex, "_shutdown", False))
        self.assertTrue(getattr(preempt_ex, "_shutdown", False))

    def test_preemption_get_cluster_status_handles_concurrent_stop(self) -> None:
        plugin = CudaCheckpointPreemptionPlugin()
        store = TelemetryStore(sqlite_path=":memory:")
        try:
            store.upsert_node({"id": "n1", "provider": "static", "preemption": {"enabled": True}})
            store.upsert_node({"id": "n2", "provider": "static", "preemption": {"enabled": True}})
            ctx = SimpleNamespace(store=store, registry=None)
            ex = plugin._get_remote_executor()
            self.assertIsNotNone(ex)

            # Case 1: stop() races during f.result() -> CancelledError handled cleanly
            fake_fut = mock.MagicMock()

            def _cancel_on_result():
                plugin.stop()
                raise CancelledError()

            fake_fut.result.side_effect = _cancel_on_result
            with mock.patch.object(ex, "submit", return_value=fake_fut):
                res = plugin.get_cluster_status(ctx, force_refresh=True)
            self.assertTrue(res["enabled"])
            self.assertEqual(res["nodes"], [])

            # Case 2: stop() races during pool.submit() -> RuntimeError handled cleanly
            plugin2 = CudaCheckpointPreemptionPlugin()
            try:
                ex2 = plugin2._get_remote_executor()
                self.assertIsNotNone(ex2)

                def _shutdown_on_submit(*_args, **_kwargs):
                    plugin2.stop()
                    raise RuntimeError("cannot schedule new futures after shutdown")

                with mock.patch.object(ex2, "submit", side_effect=_shutdown_on_submit):
                    res2 = plugin2.get_cluster_status(ctx, force_refresh=True)
                self.assertTrue(res2["enabled"])
                self.assertEqual(res2["nodes"], [])
            finally:
                plugin2.stop()
        finally:
            plugin.stop()
            store.close()

    def test_task_prolog_skips_ld_preload_in_pyxis_enroot_containers(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "tools" / "slurm-preempt" / "task_prolog.sh"
        text = script_path.read_text(encoding="utf-8")
        for var_name in (
            "PYXIS_CONTAINER_IMAGE",
            "SLURM_SPANK__SLURM_SPANK_OPTION_pyxis_container_image",
            "ENROOT_ROOTFS",
        ):
            self.assertIn(var_name, text)
        self.assertIn("export LD_PRELOAD=", text)
        # Ensure export LD_PRELOAD is guarded by container variable checks
        guard_idx = text.index("PYXIS_CONTAINER_IMAGE")
        preload_idx = text.index("export LD_PRELOAD=")
        self.assertLess(guard_idx, preload_idx)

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
