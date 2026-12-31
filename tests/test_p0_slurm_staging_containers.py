"""Comprehensive regression suite for Track 1: Slurm, Enroot+Pyxis Containers, JobWaitBroker, Staging, Contracts, HubClient & Live Hardware Hygiene."""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock
from urllib.parse import quote
import urllib.request

from rexp.hub.client import HubClient
from rexp.hub.job_staging import (
    JobStageStore,
    StageDownloadServer,
    build_staged_job_command,
    pack_local_path_to_tar_gz,
)
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import (
    AuthContext,
    SubmitJobSpec,
    _SAFE_REMOTE_LOG_TAIL_PY_Z64,
    _is_network_fs_squashed_owner_allowed,
    build_safe_remote_log_tail_cmd,
    format_rexp_comment,
    is_container_rexp_comment,
    normalize_squashed_log_roots,
    parse_rexp_comment,
    read_local_log_tail,
)
from rexp.hub.kernel.host import PluginContext, RouteError
from rexp.hub.plugins.modules.jobs import (
    _ENV_PROBE_CACHE,
    _STAGE_STORES_BY_HOST,
    _STAGE_STORES_LOCK,
    JobWaitBroker,
    _resolve_stage_candidate_urls,
    finalize_wait_result,
    get_job_wait_broker,
    get_stage_store,
    invalidate_env_probe_cache,
    resolve_node_env_profile,
)
from rexp.hub.plugins.schedulers.slurm import (
    ContainerSpec,
    MockSlurmSchedulerPlugin,
    SlurmSchedulerPlugin,
    _redacted_spec_dict,
    attach_container_spec,
    build_pyxis_srun_command,
    build_sbatch_argv,
)


def _make_tar_gz_ordered(files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for name, payload in files:
                ti = tarfile.TarInfo(name=name)
                ti.size = len(payload)
                ti.mode = 0o644
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(payload))
    return buf.getvalue()


class TestContractsAndSlurmCrossTrack(unittest.TestCase):
    def test_p0_4_forbidden_env_and_internal_env_separation(self) -> None:
        forbidden_samples = (
            "CUDA_VISIBLE_DEVICES",
            "SLURM_JOB_ID",
            "SBATCH_EXPORT",
            "SRUN_CPUS_PER_TASK",
            "ENROOT_MOUNTS_DIR",
            "PYXIS_MOUNT",
            "REXP_STAGE_TOKEN",
            "REXP_STAGE_URLS",
            "REXP_PREEMPT_MODE",
            "REXP_GATE_LIB",
            "NVIDIA_VISIBLE_DEVICES",
        )
        for bad_key in forbidden_samples:
            with self.subTest(bad_key=bad_key):
                with self.assertRaises(ValueError):
                    SubmitJobSpec(name="bad-env", command="echo hi", extra_env={bad_key: "x"}).validate()

        # Hub internal env is separate from user extra_env, exported by sbatch, and never leaked in redacted dict
        spec = SubmitJobSpec(name="ok-env", command="echo hi", extra_env={"MY_VAR": "1"}).validate()
        spec._internal_env["REXP_STAGE_TOKEN"] = "secret-stage-tok"
        spec._internal_env["REXP_STAGE_URLS"] = "http://198.51.100.10:8800"
        spec.validate()

        eff = spec.effective_env()
        self.assertEqual(eff["MY_VAR"], "1")
        self.assertEqual(eff["REXP_STAGE_TOKEN"], "secret-stage-tok")
        self.assertNotIn("REXP_STAGE_TOKEN", spec.extra_env)
        self.assertNotIn("REXP_STAGE_TOKEN", spec.to_dict()["extraEnv"])

        redacted = _redacted_spec_dict(spec)
        self.assertEqual(redacted["extraEnvKeys"], ["MY_VAR"])
        self.assertNotIn("secret-stage-tok", json.dumps(redacted))

        argv = build_sbatch_argv(spec, default_log_dir="/tmp")
        export_arg = next(a for a in argv if a.startswith("--export="))
        self.assertEqual(export_arg, "--export=ALL,MY_VAR,REXP_STAGE_TOKEN,REXP_STAGE_URLS")

        captured: list[tuple[list[str], dict[str, str] | None]] = []

        def _fake_runner(cmd: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            captured.append((list(cmd), dict(extra_env) if extra_env is not None else None))
            return subprocess.CompletedProcess(cmd, 0, stdout="4242\n", stderr="")

        sched = SlurmSchedulerPlugin(runner=_fake_runner, log_dir="/tmp")
        res = sched.submit_job(spec)
        self.assertEqual(res["jobId"], "4242")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][1]["REXP_STAGE_TOKEN"], "secret-stage-tok")
        self.assertEqual(res["details"]["spec"]["extraEnvKeys"], ["MY_VAR"])
        self.assertNotIn("secret-stage-tok", json.dumps(res))

    def test_format_and_parse_rexp_comment_container_marker(self) -> None:
        self.assertEqual(format_rexp_comment("command"), "rexp:command")
        self.assertEqual(format_rexp_comment("command", "proj-a"), "rexp:command:proj=proj-a")
        self.assertEqual(format_rexp_comment("command", container=True), "rexp:command:container=1")
        self.assertEqual(
            format_rexp_comment("experiment", "proj-b", container=True),
            "rexp:experiment:proj=proj-b:container=1",
        )
        self.assertEqual(parse_rexp_comment("rexp:command:container=1"), ("command", None))
        self.assertEqual(parse_rexp_comment("rexp:experiment:proj=proj-b:container=1"), ("experiment", "proj-b"))
        self.assertTrue(is_container_rexp_comment("rexp:command:container=1"))
        self.assertTrue(is_container_rexp_comment("rexp:command:proj=proj-b:container=1"))
        self.assertFalse(is_container_rexp_comment("rexp:command:proj=proj-b"))

        spec = SubmitJobSpec(name="ct-tag", command="python run.py", project="proj-c")
        argv_plain = build_sbatch_argv(spec, default_log_dir="/tmp")
        self.assertIn("--comment=rexp:command:proj=proj-c", argv_plain)
        attach_container_spec(spec, ContainerSpec(container_image="ubuntu:22.04").validate())
        argv_ct = build_sbatch_argv(spec, default_log_dir="/tmp")
        self.assertIn("--comment=rexp:command:proj=proj-c:container=1", argv_ct)

    def test_slurm_reconfigure_and_resume_gpu_expected_reason_prefix(self) -> None:
        calls: list[list[str]] = []

        def _fake_runner(cmd: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            del extra_env
            calls.append(list(cmd))
            if cmd[:3] == ["scontrol", "show", "node"]:
                payload = {
                    "nodes": [
                        {
                            "name": "node-a",
                            "hostname": "node-a",
                            "state": ["MIXED", "DEGRADED"],
                            "partitions": ["zone-a"],
                            "cpus": 16,
                            "real_memory": 65536,
                            "gres": "gpu:rtx4090:2(S:0)",
                            "gres_drained": "",
                            "gres_detail": [],
                            "tres": "cpu=16,mem=64G,gres/gpu=2",
                            "extra": "",
                            "reason": "",
                        }
                    ]
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        sched = SlurmSchedulerPlugin(runner=_fake_runner, log_dir="/tmp/old-logs")
        sched.reconfigure(
            {
                "logDir": "/tmp/new-logs",
                "extraLogRoots": ["/mnt/shared/logs"],
                "squashedLogRoots": [{"path": "/mnt/shared", "anonUid": 65534}, {"path": "/tmp", "anonUid": 1000}],
                "historyDays": 14,
                "sudoBin": "/usr/bin/sudo",
            },
            auth_strategy="forward-auth",
        )
        self.assertEqual(sched.log_dir, "/tmp/new-logs")
        self.assertEqual(sched.extra_log_roots, ["/mnt/shared/logs"])
        self.assertEqual(sched.squashed_log_roots, [{"path": "/mnt/shared", "anonUid": 65534}])
        self.assertEqual(sched.history_days, 14)
        self.assertTrue(sched.submit_as_user)
        self.assertEqual(sched.sudo_bin, "/usr/bin/sudo")

        # Test resume_gpu expected_reason_prefix guard on SlurmSchedulerPlugin
        with mock.patch.object(
            sched,
            "list_nodes",
            return_value=[
                {
                    "name": "node-a",
                    "drainedGpus": [
                        {"index": 0, "reason": "hardware_fault: xid 79"},
                        {"index": 1, "reason": "manual_exclude: reserved"},
                        {"index": 2, "reason": "external_process: pid=123"},
                        {"index": 3, "reason": "rexp_preempt: cooldown"},
                    ],
                }
            ],
        ):
            calls.clear()
            r_hw = sched.resume_gpu("node-a", 0, expected_reason_prefix="hardware_fault:")
            self.assertFalse(r_hw["ok"])
            self.assertTrue(r_hw["skipped"])
            r_man = sched.resume_gpu("node-a", 1, expected_reason_prefix="manual_exclude:")
            self.assertFalse(r_man["ok"])
            self.assertTrue(r_man["skipped"])
            r_mis = sched.resume_gpu("node-a", 2, expected_reason_prefix="rexp_preempt:")
            self.assertFalse(r_mis["ok"])
            self.assertTrue(r_mis["skipped"])
            self.assertEqual(calls, [])

            r_ok = sched.resume_gpu("node-a", 3, expected_reason_prefix="rexp_preempt:")
            self.assertTrue(r_ok["ok"])
            self.assertEqual(len(calls), 1)
            self.assertIn("Action=Resume", calls[0])

        # Same guard on MockSlurmSchedulerPlugin
        msched = MockSlurmSchedulerPlugin()
        msched.drain_gpu("node-flagship", 0, "hardware_fault: ecc error")
        mr_refused = msched.resume_gpu("node-flagship", 0, expected_reason_prefix="hardware_fault:")
        self.assertFalse(mr_refused["ok"])
        self.assertTrue(mr_refused["skipped"])
        msched.drain_gpu("node-flagship", 1, "rexp_auto: idle")
        mr_ok = msched.resume_gpu("node-flagship", 1, expected_reason_prefix="rexp_auto:")
        self.assertTrue(mr_ok["ok"])


class TestP1LogTailAndSquashedRoots(unittest.TestCase):
    def test_p1_1_squashed_roots_explicit_opt_in_and_allowed_root_required(self) -> None:
        self.assertEqual(
            normalize_squashed_log_roots(
                [
                    {"path": "/mnt/zone-shared/", "anonUid": 65534},
                    {"path": "/mnt/zone-shared", "anonUid": 0},
                    {"path": "/tmp/bad", "anonUid": 65534},
                    {"path": "/mnt/../etc", "anonUid": 65534},
                ]
            ),
            [{"path": "/mnt/zone-shared", "anonUid": 65534}],
        )

        # read_local_log_tail requires allowed_root whenever expected_uids is enforced
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "job.log"
            p.write_text("hello\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                read_local_log_tail(str(p), 10, expected_uids={1000}, allowed_root=None)

        class _FakeStat:
            def __init__(self, *, st_uid: int, st_mode: int, st_dev: int) -> None:
                self.st_uid = st_uid
                self.st_mode = st_mode
                self.st_dev = st_dev

        with tempfile.TemporaryDirectory() as tmp:
            mountinfo = Path(tmp) / "mountinfo"
            mountinfo.write_text("55 22 0:47 / /mnt/shared rw - nfs4 srv:/exp rw\n", encoding="utf-8")
            nfs_dev = (0 << 8) | 47
            dir_st = _FakeStat(st_uid=65534, st_mode=stat.S_IFDIR | 0o755, st_dev=nfs_dev)
            file_st = _FakeStat(st_uid=65534, st_mode=stat.S_IFREG | 0o644, st_dev=nfs_dev)

            with (
                mock.patch.object(os, "major", side_effect=lambda d: d >> 8, create=True),
                mock.patch.object(os, "minor", side_effect=lambda d: d & 0xFF, create=True),
            ):
                # Empty explicit list -> DENIED
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=file_st,  # type: ignore[arg-type]
                        dir_st=dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared/users",
                        mountinfo_path=str(mountinfo),
                        reader_euid=2000,
                        squashed_log_roots=[],
                    )
                )
                # Matching explicit root + anonUid -> ALLOWED
                self.assertTrue(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=file_st,  # type: ignore[arg-type]
                        dir_st=dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared/users",
                        mountinfo_path=str(mountinfo),
                        reader_euid=2000,
                        squashed_log_roots=[{"path": "/mnt/shared", "anonUid": 65534}],
                    )
                )
                # Wrong anonUid -> DENIED
                self.assertFalse(
                    _is_network_fs_squashed_owner_allowed(
                        file_st=file_st,  # type: ignore[arg-type]
                        dir_st=dir_st,  # type: ignore[arg-type]
                        root_norm="/mnt/shared/users",
                        mountinfo_path=str(mountinfo),
                        reader_euid=2000,
                        squashed_log_roots=[{"path": "/mnt/shared", "anonUid": 1000}],
                    )
                )

    def test_p1_1_remote_log_tail_cmd_hardening_and_case_insensitive_ssh(self) -> None:
        cmd = build_safe_remote_log_tail_cmd(
            "/mnt/shared/alice/job.out",
            20,
            allowed_roots=["/mnt/shared"],
            owner_uid=2002,
            require_owner_drop=True,
            squashed_log_roots=[{"path": "/mnt/shared", "anonUid": 65534}],
        )
        self.assertIn("/usr/bin/python3 /usr/local/bin/python3 /bin/python3", cmd)
        self.assertIn("/root/miniconda3/bin/python3", cmd)
        self.assertIn("stat -Lc %u", cmd)
        self.assertNotIn("command -v", cmd)
        self.assertIn('getent passwd "$DU" 2>/dev/null | head -n1 | cut -d: -f4', cmd)
        self.assertIn('if [ "$DG" -eq 0 ]', cmd)
        self.assertIn("--squashed=/mnt/shared=65534", cmd)

        # Decompressed remote helper enforces --squashed= opt-in and case-insensitive .SSH block
        harness = r"""
import base64, builtins, io, json, os, stat, sys, zlib
cfg = json.loads(sys.argv[1])
z64 = sys.argv[2]
script_argv = sys.argv[3:]
src = zlib.decompress(base64.b64decode(z64)).decode("utf-8")
nfs_dev = (0 << 8) | 47
mountinfo_text = "55 22 0:47 / /mnt/shared rw - nfs4 srv:/exp rw\n"
payload = b"ok\n"
class _S:
    def __init__(self, uid, mode, dev, size=0):
        self.st_uid, self.st_mode, self.st_dev, self.st_size = uid, mode, dev, size
fd_map = {}
nxt = [100]
def _open(path, flags, mode=0o777, *, dir_fd=None):
    fd = nxt[0]; nxt[0] += 1
    if dir_fd is None or (flags & getattr(os, "O_DIRECTORY", 0)):
        fd_map[fd] = ("d", _S(cfg["file_uid"], stat.S_IFDIR | 0o755, nfs_dev))
    else:
        fd_map[fd] = ("f", _S(cfg["file_uid"], stat.S_IFREG | 0o644, nfs_dev, len(payload)))
    return fd
os.O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0x20000)
os.O_DIRECTORY = getattr(os, "O_DIRECTORY", 0x10000)
os.geteuid = lambda: cfg["euid"]
os.major = lambda d: d >> 8
os.minor = lambda d: d & 0xFF
os.open = _open
os.supports_dir_fd = {os.open}
os.fstat = lambda fd: fd_map[fd][1]
os.close = lambda fd: fd_map.pop(fd, None)
os.read = lambda fd, n: payload if fd_map.pop(("r", fd), True) else b""
os.lseek = lambda fd, off, w: 0
os.path.realpath = lambda p: p
os.path.islink = lambda p: False
real_open = builtins.open
def _bopen(p, *a, **kw):
    if p == "/proc/self/mountinfo":
        return io.StringIO(mountinfo_text)
    return real_open(p, *a, **kw)
builtins.open = _bopen
sys.argv = ["remote.py", *script_argv]
exec(compile(src, "<remote>", "exec"), {"__name__": "__main__"})
"""
        # Empty --squashed= denies unsquashed root
        res_empty = subprocess.run(
            [
                sys.executable,
                "-c",
                harness,
                json.dumps({"euid": 2000, "file_uid": 65534}),
                _SAFE_REMOTE_LOG_TAIL_PY_Z64,
                "/mnt/shared/alice/job.out",
                "5",
                "4096",
                "2002",
                "",
                "0",
                "--squashed=",
                "/mnt/shared",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res_empty.returncode, 44)
        self.assertIn("REXP_LOG_FORBIDDEN_OWNER", res_empty.stderr)

        # Matching --squashed=/mnt/shared=65534 allows
        res_match = subprocess.run(
            [
                sys.executable,
                "-c",
                harness,
                json.dumps({"euid": 2000, "file_uid": 65534}),
                _SAFE_REMOTE_LOG_TAIL_PY_Z64,
                "/mnt/shared/alice/job.out",
                "5",
                "4096",
                "2002",
                "",
                "0",
                "--squashed=/mnt/shared=65534",
                "/mnt/shared",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res_match.returncode, 0, msg=res_match.stderr)

        # Case-insensitive .SSH blocked
        res_ssh = subprocess.run(
            [
                sys.executable,
                "-c",
                harness,
                json.dumps({"euid": 2002, "file_uid": 2002}),
                _SAFE_REMOTE_LOG_TAIL_PY_Z64,
                "/mnt/shared/alice/.SSH/id_rsa",
                "5",
                "4096",
                "2002",
                "",
                "0",
                "--squashed=",
                "/mnt/shared",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res_ssh.returncode, 44)
        self.assertIn("REXP_LOG_FORBIDDEN_TARGET", res_ssh.stderr)


class TestP1WaitBrokerAndEnvCache(unittest.TestCase):
    def test_p1_9_slot_before_io_iter0_eval_invalidate_detach_and_sacct_retry(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
            broker = get_job_wait_broker(ctx)
            broker.max_per_user = 1
            broker.max_global = 1
            writer = AuthContext(user_id="u-slot", name="alice", role="writer")

            # Exhaust waiter slot and verify /wait fails with 429 BEFORE calling sched.list_jobs()
            list_calls = 0
            sched = kernel.plugin_host.get_active_scheduler()
            orig_list = sched.list_jobs

            def _counting_list():
                nonlocal list_calls
                list_calls += 1
                return orig_list()

            sched.list_jobs = _counting_list  # type: ignore[assignment]
            broker.acquire_slot("u-slot")
            try:
                with self.assertRaises(RouteError) as cm_429:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/wait",
                        body={"jobIds": ["101"], "mode": "all", "timeoutSeconds": 2},
                        user=writer,
                    )
                self.assertEqual(cm_429.exception.status, 429)
                self.assertEqual(list_calls, 0)
            finally:
                broker.release_slot("u-slot")

            # Iter 0 evaluates validated["active_map"] without polling a second time
            # Mark job 101 terminal in squeue snapshot
            sched._jobs["101"]["state"] = "completed"
            sched._jobs["101"]["slurmStates"] = ["COMPLETED"]
            broker.invalidate_cache()
            list_calls = 0
            ok_w, res_w = kernel.router.dispatch(
                "POST",
                "/api/plugins/jobs/wait",
                body={"jobIds": ["101"], "mode": "all", "timeoutSeconds": 5},
                user=AuthContext(user_id="admin", name="admin", role="admin"),
            )
            self.assertTrue(ok_w)
            self.assertFalse(res_w["timedOut"])
            self.assertEqual(list_calls, 1)

            # invalidate_cache detaches _inflight and concurrent force_refresh shares fresh flight
            b2 = JobWaitBroker(cache_ttl_s=30.0)
            started = threading.Event()
            release = threading.Event()
            poll_count = 0

            class _SlowSched:
                def list_jobs(self):
                    nonlocal poll_count
                    poll_count += 1
                    started.set()
                    release.wait(timeout=2.0)
                    return [{"jobId": f"j{poll_count}", "state": "running"}]

            s2 = _SlowSched()
            t1 = threading.Thread(target=lambda: b2.list_active_jobs(s2, force_refresh=True))
            t1.start()
            self.assertTrue(started.wait(timeout=1.0))
            self.assertIsNotNone(b2._inflight)
            b2.invalidate_cache()
            self.assertIsNone(b2._inflight)
            release.set()
            t1.join(timeout=2.0)

            # finalize_wait_result bounded 3-attempt sacct flush retry
            sacct_attempts = 0

            class _DelayedSacctSched:
                def get_sacct_jobs(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
                    nonlocal sacct_attempts
                    sacct_attempts += 1
                    if sacct_attempts < 3:
                        return {}
                    return {
                        jid: {"jobId": jid, "state": "completed", "exitCode": 0, "batchHost": "node-1"}
                        for jid in job_ids
                    }

            fin = finalize_wait_result(
                ctx,
                _DelayedSacctSched(),
                job_ids=["8888"],
                mode="all",
                started_monotonic=time.monotonic(),
                timed_out=False,
                active_map={},
                sacct_retry_delays=(0.01, 0.01),
            )
            self.assertEqual(sacct_attempts, 3)
            self.assertEqual(fin["completed"][0]["state"], "completed")
            self.assertEqual(fin["completed"][0]["exitCode"], 0)
        finally:
            kernel.stop()

    def test_p1_10_containers_refresh_bypasses_cache_and_mutations_invalidate(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
            admin = AuthContext(user_id="admin", name="admin", role="admin")
            probe_calls = 0

            def _fake_ssh_exec(ssh: Any, cmd: str, timeout_s: float = 10.0) -> dict[str, Any]:
                nonlocal probe_calls
                probe_calls += 1
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": f"===REXP_CT===\nPYXIS=1\nENROOT=4.2.1\nSQSH=/mnt/zone-shared/images/p{probe_calls}.sqsh|100|170000000{probe_calls}\n",
                    "stderr": "",
                }

            kernel.store.upsert_node(
                {
                    "id": "node-flagship",
                    "slurmNode": "node-flagship",
                    "provider": "static-ssh",
                    "zone": "zone-a",
                    "ssh": {"host": "198.51.100.11", "user": "ops", "port": 22},
                }
            )
            invalidate_env_probe_cache(ctx)
            with mock.patch.object(kernel.plugin_host.ssh_runner, "exec", side_effect=_fake_ssh_exec):
                # First live refresh populates cache
                _, r1 = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", query={"refresh": "1"}, user=admin)
                self.assertTrue(r1["ok"])
                first_count = probe_calls
                self.assertGreaterEqual(first_count, 1)

                # Second refresh=1 MUST bypass warm cache (force_refresh=True)
                _, r2 = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", query={"refresh": "1"}, user=admin)
                self.assertTrue(r2["ok"])
                self.assertGreater(probe_calls, first_count)

                # Non-refresh call uses warm cache without extra probe
                before_cached = probe_calls
                resolve_node_env_profile(
                    ctx,
                    "node-flagship",
                    {"id": "node-flagship", "ssh": {"host": "198.51.100.11", "user": "ops", "port": 22}},
                    probe_live=True,
                    force_refresh=False,
                )
                self.assertEqual(probe_calls, before_cached)

            # import_container_image invalidates _ENV_PROBE_CACHE
            with mock.patch("rexp.hub.plugins.modules.jobs._configured_container_image_dirs", return_value=["/mnt/zone-shared/images"]):
                _, imp_res = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/containers/import",
                    body={"image": "ubuntu:22.04", "node": "node-flagship"},
                    user=admin,
                )
            self.assertTrue(imp_res["ok"])
            bucket = _ENV_PROBE_CACHE.get(kernel.store)
            self.assertFalse(bucket)
        finally:
            kernel.stop()

    def test_p1_10b_containers_cold_auto_probe_and_swr_ttl_retention(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
            admin = AuthContext(user_id="admin", name="admin", role="admin")
            sched = ctx.get_scheduler()
            # Replace mock nodes with a single bare-metal Linux node WITHOUT static containerRuntime
            sched._nodes = {
                "node-bare-swr": {
                    "name": "node-bare-swr",
                    "hostname": "node-bare-swr",
                    "partitions": ["zone-a"],
                    "state": ["IDLE"],
                    "cpusTotal": 16,
                    "memTotalMb": 65536,
                    "gpusTotal": 1,
                    "gpusAlloc": 0,
                    "gpuType": "rtx4080s",
                }
            }
            kernel.store.upsert_node(
                {
                    "id": "node-bare-swr",
                    "slurmNode": "node-bare-swr",
                    "provider": "static-ssh",
                    "zone": "zone-a",
                    "ssh": {"host": "198.51.100.77", "user": "ops", "port": 22},
                }
            )
            invalidate_env_probe_cache(ctx)

            probe_calls = 0
            probe_mode = {"fail": False}
            bg_done = threading.Event()

            def _fake_ssh_exec(ssh: Any, cmd: str, timeout_s: float = 10.0) -> dict[str, Any]:
                nonlocal probe_calls
                probe_calls += 1
                if probe_calls >= 2:
                    bg_done.set()
                if probe_mode["fail"]:
                    return {"ok": False, "returncode": 255, "stdout": "", "stderr": "ssh blip"}
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": (
                        f"ENROOT_VER:4.2.{probe_calls}\n"
                        "PYXIS:1\n"
                        "IMGDIR:/mnt/zone-shared/images\n"
                        f"SQSH:/mnt/zone-shared/images/swr{probe_calls}.sqsh\t256\t170000000{probe_calls}\n"
                    ),
                    "stderr": "",
                }

            with mock.patch.object(kernel.plugin_host.ssh_runner, "exec", side_effect=_fake_ssh_exec):
                # 1. Cold cache WITHOUT ?refresh=1 auto-probes online bare-metal Linux node once
                _, r_cold = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", user=admin)
                self.assertTrue(r_cold["ok"])
                self.assertTrue(r_cold["available"])
                self.assertEqual(r_cold["supportedNodes"], ["node-bare-swr"])
                self.assertEqual(r_cold["unknownNodes"], [])
                self.assertEqual(probe_calls, 1)

                # 2. Immediate repeat hits fresh cache with ZERO SSH probes
                _, r_warm = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", user=admin)
                self.assertEqual(r_warm["supportedNodes"], ["node-bare-swr"])
                self.assertEqual(probe_calls, 1)

                # 3. Expire soft fresh TTL (simulate >5 min elapsed, still inside 24h SWR window):
                #    Non-refresh GET MUST still return available=True immediately AND trigger async refresh!
                bucket = _ENV_PROBE_CACHE.get(kernel.store)
                self.assertIsNotNone(bucket)
                ts0, ttl0, pay0, stale0 = bucket["node-bare-swr"]
                bucket["node-bare-swr"] = (ts0 - ttl0 - 5.0, ttl0, pay0, stale0)

                _, r_stale = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", user=admin)
                self.assertTrue(r_stale["available"])
                self.assertEqual(r_stale["supportedNodes"], ["node-bare-swr"])
                self.assertEqual(r_stale["unknownNodes"], [])
                self.assertTrue(bg_done.wait(timeout=3.0), "Background SWR refresh did not run")
                # Wait briefly for cache write completion after bg thread returns
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    cur = _ENV_PROBE_CACHE.get(kernel.store, {}).get("node-bare-swr")
                    if cur and cur[2] and cur[2].get("containerRuntime", {}).get("enrootVersion") == "4.2.2":
                        break
                    time.sleep(0.02)
                _, r_after_swr = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", user=admin)
                self.assertTrue(r_after_swr["available"])
                self.assertEqual(r_after_swr["supportedNodes"], ["node-bare-swr"])
                self.assertTrue(any(img["name"] == "swr2.sqsh" for img in r_after_swr["localImages"]))

                # 4. Transient SSH failure on refresh=1 preserves last-known-good positive probe!
                probe_mode["fail"] = True
                _, r_blip = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", query={"refresh": "1"}, user=admin)
                self.assertTrue(r_blip["available"])
                self.assertEqual(r_blip["supportedNodes"], ["node-bare-swr"])
                self.assertEqual(r_blip["unknownNodes"], [])
        finally:
            kernel.stop()

    def test_p1_10c_cross_zone_shared_dir_not_misattributed_and_capabilities_cold_probe(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
            admin = AuthContext(user_id="admin", name="admin", role="admin")
            sched = ctx.get_scheduler()

            # Simulate zone-a (hub local + remote GPU node with shared image) and zone-b (edge node with own /mnt/zone-shared, NO images/)
            sched._nodes = {
                "node-za-hub": {
                    "name": "node-za-hub",
                    "hostname": "node-za-hub",
                    "partitions": ["zone-a*"],
                    "state": ["IDLE"],
                    "cpusTotal": 32,
                    "memTotalMb": 480000,
                    "gpusTotal": 1,
                    "gpusAlloc": 0,
                    "gpuType": "rtx4080s",
                },
                "node-za-gpu": {
                    "name": "node-za-gpu",
                    "hostname": "node-za-gpu",
                    "partitions": ["zone-a*"],
                    "state": ["IDLE"],
                    "cpusTotal": 96,
                    "memTotalMb": 240000,
                    "gpusTotal": 8,
                    "gpusAlloc": 0,
                    "gpuType": "v100",
                },
                "node-zb-edge": {
                    "name": "node-zb-edge",
                    "hostname": "node-zb-edge",
                    "partitions": ["zone-b"],
                    "state": ["IDLE"],
                    "cpusTotal": 16,
                    "memTotalMb": 65536,
                    "gpusTotal": 1,
                    "gpusAlloc": 0,
                    "gpuType": "rtx4070s",
                },
            }
            for nid, zone, host_ip in (
                ("node-za-hub", "zone-a", "198.51.100.1"),
                ("node-za-gpu", "zone-a", "198.51.100.2"),
                ("node-zb-edge", "zone-b", "198.51.100.88"),
            ):
                kernel.store.upsert_node(
                    {
                        "id": nid,
                        "slurmNode": nid,
                        "provider": "static-ssh",
                        "zone": zone,
                        "ssh": {"host": host_ip, "user": "ops", "port": 22},
                    }
                )
            invalidate_env_probe_cache(ctx)

            def _zone_ssh_exec(ssh: Any, cmd: str, timeout_s: float = 10.0) -> dict[str, Any]:
                host = str(ssh.get("host") or "")
                if host == "198.51.100.88":
                    # zone-b edge node has Enroot+Pyxis, but NO /mnt/zone-shared/images/*.sqsh!
                    return {"ok": True, "returncode": 0, "stdout": "ENROOT_VER:4.2.1\nPYXIS:1\n", "stderr": ""}
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": (
                        "ENROOT_VER:4.2.1\n"
                        "PYXIS:1\n"
                        "IMGDIR:/mnt/zone-shared/images\n"
                        "SQSH:/mnt/zone-shared/images/python-3.12-slim.sqsh\t39108608\t1700000001\n"
                    ),
                    "stderr": "",
                }

            fake_ent = mock.MagicMock()
            fake_ent.name = "python-3.12-slim.sqsh"
            fake_ent.stat.return_value = os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, 39108608, 0, 1700000001, 0))
            scandir_cm = mock.MagicMock()
            scandir_cm.__enter__.return_value = iter([fake_ent])
            scandir_cm.__exit__.return_value = False

            with (
                mock.patch.object(kernel.plugin_host.ssh_runner, "exec", side_effect=_zone_ssh_exec),
                mock.patch("rexp.hub.plugins.modules.jobs._configured_container_image_dirs", return_value=["/mnt/zone-shared/images"]),
                mock.patch("rexp.hub.plugins.modules.jobs._is_local_node_name", side_effect=lambda name, _sn: name == "node-za-hub"),
                mock.patch.object(Path, "is_dir", return_value=True),
                mock.patch.object(Path, "is_symlink", return_value=False),
                mock.patch("rexp.hub.plugins.modules.jobs.os.scandir", return_value=scandir_cm),
            ):
                # 1. Cross-zone shared dir scan on zone-a hub MUST NOT attribute python-3.12-slim.sqsh to zone-b!
                _, ct_res = kernel.router.dispatch("GET", "/api/plugins/jobs/containers", query={"refresh": "1"}, user=admin)
                self.assertEqual(ct_res["supportedNodes"], ["node-za-gpu", "node-za-hub", "node-zb-edge"])
                img = next(i for i in ct_res["localImages"] if i["name"] == "python-3.12-slim.sqsh")
                self.assertEqual(sorted(img["nodes"]), ["node-za-gpu", "node-za-hub"])
                self.assertNotIn("node-zb-edge", img["nodes"])

                # 2. On live hubs (warmup enabled), cold-cache GET /capabilities without includeEnv
                #    MUST auto-probe bare-metal nodes so containerSupported is True (never None)!
                invalidate_env_probe_cache(ctx)
                from rexp.hub.plugins.modules.jobs import _ENV_PROBE_WARMUP_ENABLED

                _ENV_PROBE_WARMUP_ENABLED.add(kernel.store)
                try:
                    _, cap_res = kernel.router.dispatch("GET", "/api/plugins/jobs/capabilities", user=admin)
                finally:
                    _ENV_PROBE_WARMUP_ENABLED.discard(kernel.store)
                cap_by_name = {n["name"]: n for n in cap_res["nodes"]}
                for nid in ("node-za-hub", "node-za-gpu", "node-zb-edge"):
                    self.assertTrue(cap_by_name[nid]["containerSupported"], f"{nid} containerSupported should not be None")
                    self.assertEqual(cap_by_name[nid]["containerRuntime"]["enrootVersion"], "4.2.1")
                self.assertEqual(cap_by_name["node-zb-edge"]["containerRuntime"]["localImages"], [])
        finally:
            kernel.stop()

    def test_p1_10d_plugin_host_start_all_invokes_enabled_module_start_hooks(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            started_enabled: list[str] = []
            started_disabled: list[str] = []

            class _EnabledMod:
                id = "test-enabled-mod"
                name = "Enabled Mod"
                version = "0.1.0"
                description = "test"

                def start(self, ctx: Any) -> None:
                    started_enabled.append(getattr(ctx, "plugin_id", ""))

                def register_routes(self, router: Any, ctx: Any) -> None:
                    return None

            class _DisabledMod:
                id = "test-disabled-mod"
                name = "Disabled Mod"
                version = "0.1.0"
                description = "test"

                def start(self, ctx: Any) -> None:
                    started_disabled.append(getattr(ctx, "plugin_id", ""))

                def register_routes(self, router: Any, ctx: Any) -> None:
                    return None

            kernel.plugin_host.register_module(_EnabledMod(), enabled=True)
            kernel.plugin_host.register_module(_DisabledMod(), enabled=False)
            kernel.plugin_host.start_all()
            self.assertEqual(started_enabled, ["test-enabled-mod"])
            self.assertEqual(started_disabled, [])
        finally:
            kernel.stop()


class TestP1ContainerPlacementStagingAndClient(unittest.TestCase):
    def test_p1_11_pyxis_non_bash_multinode_and_deferred_log_rejection(self) -> None:
        c = ContainerSpec(container_image="alpine:3.20").validate()
        cmd_gpu = build_pyxis_srun_command(c, "echo hi", gpu_count=1)
        self.assertIn("--query-gpu=uuid --format=csv,noheader", cmd_gpu)
        self.assertIn('NVIDIA_VISIBLE_DEVICES="$_rexp_nv_devs"', cmd_gpu)
        self.assertIn("-- env -u LD_PRELOAD -u CUDA_VISIBLE_DEVICES sh -c", cmd_gpu)
        self.assertIn("command -v bash", cmd_gpu)
        # Local .sqsh path emits fail-fast readability guard before srun
        c_sqsh = ContainerSpec(container_image="/mnt/zone-shared/images/demo.sqsh").validate()
        cmd_sqsh = build_pyxis_srun_command(c_sqsh, "echo hi", gpu_count=0)
        self.assertIn("[ -r /mnt/zone-shared/images/demo.sqsh ] ||", cmd_sqsh)

        # Multi-node nodelist emits --nodes and --ntasks
        multi_spec = SubmitJobSpec(name="multi", command="echo hi", nodelist=["n1", "n2"]).validate()
        multi_argv = build_sbatch_argv(multi_spec, default_log_dir="/tmp")
        self.assertIn("--nodes=2", multi_argv)
        self.assertIn("--nodelist=n1,n2", multi_argv)
        self.assertIn("--ntasks=2", multi_argv)

        # Explicit output_path or error_path inside deferred stage_target_dir is rejected
        bad_out = SubmitJobSpec(
            name="bad-out",
            command="echo hi",
            stage_id="a" * 64,
            stage_target_dir="/tmp/my_stage_dir",
            output_path="/tmp/my_stage_dir/out.log",
        ).validate()
        with self.assertRaises(ValueError):
            build_sbatch_argv(bad_out, default_log_dir="/tmp")

        bad_err = SubmitJobSpec(
            name="bad-err",
            command="echo hi",
            stage_id="a" * 64,
            stage_target_dir="/tmp/my_stage_dir",
            error_path="/tmp/my_stage_dir/sub/err.log",
        ).validate()
        with self.assertRaises(ValueError):
            build_sbatch_argv(bad_err, default_log_dir="/tmp")

    def test_p1_12_patch_container_guard_import_reservation_remote_delete_and_restart_unpin(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            admin = AuthContext(user_id="admin", name="admin", role="admin")
            writer = AuthContext(user_id="u1", name="alice", role="writer")
            sched = kernel.plugin_host.get_active_scheduler()

            # 1. Pending container job (detected ONLY via :container=1 comment after Hub restart!)
            sched._jobs["7701"] = {
                **dict(sched._jobs["103"]),
                "jobId": "7701",
                "user": "alice",
                "state": "queued",
                "slurmStates": ["PENDING"],
                "partition": "zone-a",
                "comment": "rexp:command:container=1",
                "container": None,
                "command": "echo hi",
                "submitLine": "sbatch --wrap='echo hi'",
            }
            with self.assertRaises(RouteError) as cm_patch:
                kernel.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/7701",
                    body={"nodelist": ["node-win-b"]},
                    user=admin,
                )
            self.assertEqual(cm_patch.exception.status, 400)
            self.assertEqual(cm_patch.exception.code, "CONTAINER_UNSUPPORTED_ON_NODE")

            # 2. import_container_image enforces node reservations + uses mktemp -d + [ ! -L "$_tmp" ]
            ok_res, _ = kernel.router.dispatch(
                "PUT",
                "/api/plugins/jobs/reservations/node-flagship",
                body={"project": "reserved-proj"},
                user=admin,
            )
            self.assertTrue(ok_res)
            with self.assertRaises(RouteError) as cm_imp_res:
                kernel.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/containers/import",
                    body={"image": "ubuntu:22.04", "node": "node-flagship"},
                    user=writer,
                )
            self.assertEqual(cm_imp_res.exception.status, 409)

            ok_imp, imp_doc = kernel.router.dispatch(
                "POST",
                "/api/plugins/jobs/containers/import",
                body={"image": "ubuntu:22.04", "node": "node-flagship", "project": "reserved-proj"},
                user=writer,
            )
            self.assertTrue(ok_imp)
            imp_job = sched.get_job_detail(imp_doc["jobId"])
            self.assertIn("mktemp -d", imp_job["command"])
            self.assertIn('[ -L "$_tmp" ]', imp_job["command"])

            # 3. delete_container_image supports optional remote `node` scope via SSH
            ssh_cmds: list[str] = []
            kernel.store.upsert_node(
                {
                    "id": "node-remote-ct",
                    "slurmNode": "node-remote-ct",
                    "provider": "static-ssh",
                    "zone": "zone-a",
                    "ssh": {"host": "198.51.100.55", "user": "ops", "port": 22},
                }
            )
            with (
                mock.patch.object(
                    kernel.plugin_host.ssh_runner,
                    "exec",
                    side_effect=lambda ssh, cmd, timeout_s=15.0: (
                        ssh_cmds.append(cmd) or {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}
                    ),
                ),
                mock.patch("rexp.hub.plugins.modules.jobs._configured_container_image_dirs", return_value=["/mnt/zone-shared/images"]),
            ):
                ok_del, del_doc = kernel.router.dispatch(
                    "DELETE",
                    "/api/plugins/jobs/containers/images",
                    query={"path": "/mnt/zone-shared/images/demo.sqsh", "node": "node-remote-ct"},
                    user=admin,
                )
            self.assertTrue(ok_del)
            self.assertEqual(del_doc["node"], "node-remote-ct")
            self.assertEqual(len(ssh_cmds), 1)
            self.assertIn("O_NOFOLLOW", ssh_cmds[0])

            # 4. cancel_job unpins stage via get_stage_store(ctx) even after _STAGE_STORES_BY_HOST cache is cleared
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as stage_tmp:
                stage_dir = str(Path(stage_tmp) / "stages")
                kernel.registry.set_plugin_config("modules", "jobs", {"stageDir": stage_dir})
                ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
                st_store = get_stage_store(ctx)
                rec = st_store.stage_files([{"path": "a.py", "content": "print(1)\n"}], created_by="admin")
                st_store.pin_stage_for_job(rec["stageId"], "103")
                # Simulate Hub restart by closing & clearing in-memory stage store cache while keeping disk stageDir
                st_store.close()
                with _STAGE_STORES_LOCK:
                    _STAGE_STORES_BY_HOST.clear()
                ok_c, _ = kernel.router.dispatch("DELETE", "/api/plugins/jobs/103", query={"confirm": "1"}, user=admin)
                self.assertTrue(ok_c)
                fresh_store = get_stage_store(ctx)
                self.assertTrue(fresh_store.delete_stage(rec["stageId"], owner="admin"))
                fresh_store.close()
                with _STAGE_STORES_LOCK:
                    _STAGE_STORES_BY_HOST.clear()
        finally:
            kernel.stop()

    def test_p1_13_staging_symlink_determinism_bootstrap_urls_label_and_client(self) -> None:
        # 1. pack_local_path_to_tar_gz filters symlink targets into .git/.ssh/.env and .gitignore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ok.py").write_text("print(1)\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
            (root / ".ssh").mkdir()
            (root / ".ssh" / "id_rsa").write_text("KEY\n", encoding="utf-8")
            (root / ".gitignore").write_text("ignored_dir/\n*.secret\n", encoding="utf-8")
            (root / "ignored_dir").mkdir()
            (root / "ignored_dir" / "token.txt").write_text("TOK\n", encoding="utf-8")
            (root / "hidden.secret").write_text("S\n", encoding="utf-8")

            links_created = True
            try:
                os.symlink(str(root / ".env"), str(root / "link_env.txt"))
                os.symlink(str(root / ".git" / "config"), str(root / "link_git.txt"))
                os.symlink(str(root / ".ssh" / "id_rsa"), str(root / "link_ssh.txt"))
                os.symlink(str(root / "ignored_dir" / "token.txt"), str(root / "link_ign_dir.txt"))
                os.symlink(str(root / "hidden.secret"), str(root / "link_ign_file.txt"))
            except OSError:
                links_created = False

            _, manifest = pack_local_path_to_tar_gz(root)
            packed_paths = {m["path"] for m in manifest}
            self.assertIn("ok.py", packed_paths)
            self.assertNotIn(".env", packed_paths)
            if links_created:
                self.assertNotIn("link_env.txt", packed_paths)
                self.assertNotIn("link_git.txt", packed_paths)
                self.assertNotIn("link_ssh.txt", packed_paths)
                self.assertNotIn("link_ign_dir.txt", packed_paths)
                self.assertNotIn("link_ign_file.txt", packed_paths)

        # 2. Deterministic sorted repack order -> identical stageId regardless of input tar order
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStageStore(Path(tmp) / "stages")
            try:
                arc1 = _make_tar_gz_ordered([("b.txt", b"beta\n"), ("a.txt", b"alpha\n")])
                arc2 = _make_tar_gz_ordered([("a.txt", b"alpha\n"), ("b.txt", b"beta\n")])
                r1 = store.stage_archive_bytes(arc1, created_by="alice")
                r2 = store.stage_archive_bytes(arc2, created_by="alice")
                self.assertEqual(r1["stageId"], r2["stageId"])

                # 3. StageDownloadServer serves blob via FD + fstat cleanly (GET/HEAD + 404)
                srv = StageDownloadServer(store, host="127.0.0.1", port=0)
                srv.start()
                try:
                    tok = store.issue_download_token(r1["stageId"], ttl_s=60)
                    url = f"{srv.base_url}/api/plugins/jobs/stages/{r1['stageId']}/download"
                    req_head = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"}, method="HEAD")
                    with urllib.request.urlopen(req_head, timeout=5) as resp_h:
                        self.assertEqual(resp_h.status, 200)
                        self.assertGreater(int(resp_h.headers["Content-Length"]), 0)
                    req_get = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"}, method="GET")
                    with urllib.request.urlopen(req_get, timeout=5) as resp_g:
                        data = resp_g.read()
                        self.assertEqual(hashlib.sha256(data).hexdigest(), r1["stageId"])
                finally:
                    srv.stop()
            finally:
                store.close()

        # 4. Bootstrap script saves/restores umask, allows 700/2700, adds GNU tar --no-same-owner --unlink-first
        script = build_staged_job_command(user_command="echo ok", stage_id="b" * 64)
        self.assertIn('_rexp_orig_umask="$(umask)"', script)
        self.assertIn('umask "$_rexp_orig_umask"', script)
        self.assertIn("700|0700|2700", script)
        self.assertIn("--no-same-owner --unlink-first", script)

        # 5. Remote bare-metal node MUST NOT get 127.0.0.1, and real scheduler fails fast when stage_urls is empty
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
            kernel.plugin_host.runtime_host = "127.0.0.1"
            kernel.plugin_host.runtime_port = 8800
            kernel.store.upsert_node(
                {
                    "id": "bare-remote-1",
                    "slurmNode": "bare-remote-1",
                    "provider": "static-ssh",
                    "zone": "zone-a",
                    "ssh": {"host": "198.51.100.22", "user": "ops", "port": 22},
                }
            )
            urls = _resolve_stage_candidate_urls(ctx, nodelist=["bare-remote-1"])
            self.assertEqual(urls, [])

            # Real scheduler fails fast with 400 STAGE_URL_UNAVAILABLE when stage_urls is empty
            real_like_sched = SlurmSchedulerPlugin(
                runner=lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout="1\n", stderr="")
            )
            with mock.patch.object(kernel.plugin_host, "get_active_scheduler", return_value=real_like_sched):
                with self.assertRaises(RouteError) as cm_url:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/submit",
                        body={
                            "name": "remote-no-url",
                            "command": "echo hi",
                            "nodelist": ["bare-remote-1"],
                            "inlineFiles": [{"path": "a.py", "content": "print(1)\n"}],
                        },
                        user=AuthContext(user_id="admin", name="admin", role="admin"),
                    )
                self.assertEqual(cm_url.exception.status, 400)
                self.assertEqual(cm_url.exception.code, "STAGE_URL_UNAVAILABLE")

            # 6. Non-ASCII X-REXP-Stage-Label unquoted cleanly
            with tempfile.TemporaryDirectory() as tmp:
                arc_path = Path(tmp) / "stage.tar.gz"
                arc_path.write_bytes(_make_tar_gz_ordered([("hello.txt", b"hi\n")]))
                encoded_label = quote("训练任务-v1")
                ok_st, st_doc = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/stage",
                    headers={"x-rexp-stage-label": encoded_label},
                    meta={"_raw_archive_path": str(arc_path)},
                    user=AuthContext(user_id="admin", name="admin", role="admin"),
                )
                self.assertTrue(ok_st)
                self.assertEqual(st_doc["label"], "训练任务-v1")
        finally:
            kernel.stop()

        # 7. HubClient reads REXP_HUB_TOKEN with fallback to REXP_API_KEY
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = str(Path(tmp) / "hub-client.json")
            with mock.patch.dict(
                os.environ,
                {"REXP_HUB_CLIENT_CONFIG": cfg_path, "REXP_API_KEY": "rexp_api_fallback"},
                clear=False,
            ):
                os.environ.pop("REXP_HUB_TOKEN", None)
                c1 = HubClient(base_url="http://127.0.0.1:8800")
                self.assertEqual(c1.token, "rexp_api_fallback")
            with mock.patch.dict(
                os.environ,
                {
                    "REXP_HUB_CLIENT_CONFIG": cfg_path,
                    "REXP_HUB_TOKEN": "rexp_primary",
                    "REXP_API_KEY": "rexp_api_fallback",
                },
                clear=False,
            ):
                c2 = HubClient(base_url="http://127.0.0.1:8800")
                self.assertEqual(c2.token, "rexp_primary")


class TestP2LiveHardwareScriptHygiene(unittest.TestCase):
    def test_p2_1_no_hardcoded_hostnames_usernames_or_middle_dots_and_yaml_support(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "tools" / "live_hardware_test.py"
        text = script_path.read_text(encoding="utf-8")
        for forbidden in ("kss", "v100", "edge-88", '"arc"', "'arc'", "--user arc", "\u00b7"):
            self.assertNotIn(forbidden, text, msg=f"Forbidden literal {forbidden!r} found in live_hardware_test.py")
        self.assertIn("REXP_GATE_LIB", text)
        self.assertIn("ENROOT_MOUNTS_DIR", text)
        self.assertIn("/dev/nvidia[0-9]*", text)
        self.assertIn("rm -rf {mcp_stage_dir}/* 2>/dev/null || true", text)
        self.assertNotIn("trap 'rm -rf {mcp_stage_dir}' EXIT", text)

        import importlib.util

        spec = importlib.util.spec_from_file_location("live_hardware_test_mod", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            json_cfg = Path(tmp) / "hub.json"
            json_cfg.write_text(json.dumps({"plugins": {"auth": {"forward-auth": {"sharedSecret": "s1"}}}}), encoding="utf-8")
            self.assertEqual(mod._load_hub_config_file(str(json_cfg))["plugins"]["auth"]["forward-auth"]["sharedSecret"], "s1")

            yaml_cfg = Path(tmp) / "hub.yaml"
            yaml_cfg.write_text("plugins:\n  auth:\n    forward-auth:\n      sharedSecret: s2\n", encoding="utf-8")
            self.assertEqual(mod._load_hub_config_file(str(yaml_cfg))["plugins"]["auth"]["forward-auth"]["sharedSecret"], "s2")

    def test_p2_5_delete_stage_lazily_reconciles_stale_finished_pins_only(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            ctx = PluginContext(kernel.plugin_host, "modules", "jobs")
            from rexp.hub.plugins.modules.jobs import get_stage_store

            stage_store = get_stage_store(ctx)
            admin = AuthContext(user_id="admin", name="admin", role="admin")
            raw_arc = _make_tar_gz_ordered([("run.py", b"print('hi')\n")])
            staged = stage_store.stage_archive_bytes(raw_arc, created_by="admin", label="lazy-reconcile")
            sid = staged["stageId"]

            class _FakeSched:
                def __init__(self) -> None:
                    self.active: list[dict[str, Any]] = []
                    self.sacct: dict[str, dict[str, Any]] = {}

                def is_available(self) -> bool:
                    return True

                def list_jobs(self) -> list[dict[str, Any]]:
                    return list(self.active)

                def get_sacct_jobs(self, job_ids):
                    return {str(j): self.sacct[str(j)] for j in job_ids if str(j) in self.sacct}

            sched = _FakeSched()

            # 1. Pending placeholder pin MUST stay protected (409 STAGE_IN_USE)
            stage_store.pin_stage_for_job(sid, "pending:abc123")
            with mock.patch.object(kernel.plugin_host, "get_active_scheduler", return_value=sched):
                with self.assertRaises(RouteError) as cm_pend:
                    kernel.router.dispatch("DELETE", f"/api/plugins/jobs/stages/{sid}", user=admin)
                self.assertEqual(cm_pend.exception.status, 409)
                self.assertEqual(cm_pend.exception.code, "STAGE_IN_USE")
            stage_store.unpin_job("pending:abc123")

            # 2. Active squeue job MUST stay protected (409)
            stage_store.pin_stage_for_job(sid, "5001")
            sched.active = [{"jobId": "5001", "state": "running"}]
            with mock.patch.object(kernel.plugin_host, "get_active_scheduler", return_value=sched):
                with self.assertRaises(RouteError) as cm_act:
                    kernel.router.dispatch("DELETE", f"/api/plugins/jobs/stages/{sid}", user=admin)
                self.assertEqual(cm_act.exception.status, 409)

            # 3. Freshly completed job within grace window MUST still return 409 (preserving immediate-delete guard)
            now_s = time.time()
            sched.active = []
            sched.sacct = {"5001": {"jobId": "5001", "state": "completed", "endTime": int(now_s) + 1}}
            with mock.patch.object(kernel.plugin_host, "get_active_scheduler", return_value=sched):
                with self.assertRaises(RouteError) as cm_grace:
                    kernel.router.dispatch("DELETE", f"/api/plugins/jobs/stages/{sid}", user=admin)
                self.assertEqual(cm_grace.exception.status, 409)

            # 4. Finished job confirmed completed in sacct past grace window -> lazily unpinned and DELETE succeeds!
            sched.sacct = {"5001": {"jobId": "5001", "state": "completed", "endTime": int(now_s) - 45}}
            with mock.patch.object(kernel.plugin_host, "get_active_scheduler", return_value=sched):
                ok, doc = kernel.router.dispatch("DELETE", f"/api/plugins/jobs/stages/{sid}", user=admin)
                self.assertTrue(ok)
                self.assertTrue(doc["deleted"])
            self.assertEqual(stage_store.list_pinned_jobs(sid), [])

            # 5. Older pin (>30s) absent from squeue even when sacct is empty -> lazily unpinned and DELETE succeeds!
            staged2 = stage_store.stage_archive_bytes(
                _make_tar_gz_ordered([("run2.py", b"print('hi2')\n")]),
                created_by="admin",
                label="lazy-reconcile-no-sacct",
            )
            sid2 = staged2["stageId"]
            stage_store.pin_stage_for_job(sid2, "5002")
            with stage_store._lock:
                stage_store._conn.execute(
                    "UPDATE stage_job_refs SET created_at = ? WHERE stage_id = ? AND job_id = ?",
                    (now_s - 45.0, sid2, "5002"),
                )
                stage_store._conn.commit()
            sched.active = []
            sched.sacct = {}
            with mock.patch.object(kernel.plugin_host, "get_active_scheduler", return_value=sched):
                ok2, doc2 = kernel.router.dispatch("DELETE", f"/api/plugins/jobs/stages/{sid2}", user=admin)
                self.assertTrue(ok2)
                self.assertTrue(doc2["deleted"])
            self.assertEqual(stage_store.list_pinned_jobs(sid2), [])
        finally:
            kernel.stop()

    def test_p1_inline_staging_executable_flag_and_validation(self) -> None:
        from rexp.hub.job_staging import build_deterministic_tar_gz

        # 1. Direct build_deterministic_tar_gz: executable=True defaults mode to 0o755; False/omitted -> 0o644; explicit mode wins
        blob, _manifest = build_deterministic_tar_gz(
            [
                {"path": "run.sh", "content": "#!/bin/sh\necho hi\n", "executable": True},
                {"path": "helper.py", "content": "print(1)\n", "executable": False},
                {"path": "data.txt", "content": "plain\n"},
                {"path": "custom.sh", "content": "#!/bin/sh\n", "executable": True, "mode": "0750"},
            ]
        )
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            modes = {m.name: (m.mode & 0o777) for m in tf.getmembers()}
        self.assertEqual(modes["run.sh"], 0o755)
        self.assertEqual(modes["helper.py"], 0o644)
        self.assertEqual(modes["data.txt"], 0o644)
        self.assertEqual(modes["custom.sh"], 0o750)

        # Executable bit changes deterministic archive hash (no silent cache collision between 0o644 and 0o755)
        blob_non_exec, _ = build_deterministic_tar_gz([{"path": "run.sh", "content": "#!/bin/sh\necho hi\n"}])
        blob_exec, _ = build_deterministic_tar_gz(
            [{"path": "run.sh", "content": "#!/bin/sh\necho hi\n", "executable": True}]
        )
        self.assertNotEqual(blob_non_exec, blob_exec)

        # 2. Non-boolean executable raises ValueError
        for bad_exec in ("true", "yes", 1, 0, ["x"]):
            with self.subTest(bad_exec=bad_exec):
                with self.assertRaises(ValueError):
                    build_deterministic_tar_gz(
                        [{"path": "run.sh", "content": "#!/bin/sh\n", "executable": bad_exec}]
                    )

        # 3. End-to-end HTTP router: POST /api/plugins/jobs/stages & inline stageFiles on submit
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            admin = AuthContext(user_id="admin", name="admin", role="admin")
            ok_st, st_doc = kernel.router.dispatch(
                "POST",
                "/api/plugins/jobs/stage",
                body={
                    "files": [{"path": "entry.sh", "content": "#!/bin/sh\necho ok\n", "executable": True}],
                    "label": "exec-flag-test",
                },
                user=admin,
            )
            self.assertTrue(ok_st)
            stage_id = st_doc["stageId"]
            stage_store = get_stage_store(kernel)
            blob_path = stage_store.get_stage_blob_path(stage_id)
            self.assertIsNotNone(blob_path)
            with tarfile.open(blob_path, mode="r:gz") as tf:
                self.assertEqual(tf.getmember("entry.sh").mode & 0o777, 0o755)

            # Non-bool executable via stage endpoint -> HTTP 400
            with self.assertRaises(RouteError) as cm_stage:
                kernel.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/stage",
                    body={"files": [{"path": "bad.sh", "content": "echo x\n", "executable": "yes"}]},
                    user=admin,
                )
            self.assertEqual(cm_stage.exception.status, 400)

            # Non-bool executable via inlineFiles on submit -> HTTP 400
            with self.assertRaises(RouteError) as cm_sub:
                kernel.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={
                        "name": "bad-exec-inline",
                        "command": "./bad.sh",
                        "cpus": 1,
                        "inlineFiles": [{"path": "bad.sh", "content": "echo x\n", "executable": 1}],
                    },
                    user=admin,
                )
            self.assertEqual(cm_sub.exception.status, 400)
        finally:
            kernel.stop()


if __name__ == "__main__":
    unittest.main()
