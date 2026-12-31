"""Regression tests for real-hardware P0/P1/P2 fixes in `rexp-preemptd` and `preemption.py`.

Covers:
1. [P0] Slurm 26.11 opaque cgroup/v2 Job ID resolution (`slurmstepd.scope/sCSXMB43059Z00/step_batch/user/task_0`)
   via `PPid -> UID=0 slurmstepd: [<job_id>.batch]`, `<step_dir>/slurm/cgroup.procs`, and cached
   `scontrol pidinfo <pid>` fallback, while rejecting spoofed `/proc/<pid>/environ` and non-root ancestors.
2. [P1] `reclaim_gpu` terminating `autoRequeue=False` borrowers (never freezing) and evicting
   `BORROWED_FROM_FREE` borrowers on `trigger="admin_api"` so they never bounce back 2s later,
   while preserving owner-backed freeze/resume semantics.
3. [P1] Rejecting pinned `submit_borrow` to `DISABLED (external_process)` GPUs with `GpuDisabledError`
   -> HTTP 409 `GPU_DISABLED` (including `disabledReason`), while preserving 400 on static `excluded_gpus`.
4. [P2] Resetting `ownerIdleStreakSec` cleanly on `RELEASE_OWNER` and populating live `borrowJob.cudaPids`
   during `poll_once` while a borrow job is `RUNNING`.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from rexp.hub.plugins.modules.preemption import _map_preempt_error
from rexp.preempt import daemon as daemon_mod
from rexp.preempt.daemon import (
    GpuDisabledError,
    PreemptDaemon,
    _SCONTROL_PIDINFO_CACHE,
    _SCONTROL_PIDINFO_CACHE_LOCK,
    _read_proc_slurm_cgroup_job_id,
    _verify_proc_slurm_job_id,
)
from rexp.preempt.models import (
    BorrowJobRecord,
    BorrowJobState,
    GpuPreemptState,
    PreemptConfig,
)
from rexp.preempt.monitor import IdleDecision


def _write_fake_proc(
    proc_root: Path,
    pid: int,
    *,
    uid: int,
    ppid: int,
    comm: str = "python3",
    cmdline: bytes = b"python3\x00train.py\x00",
    cgroup: str = "0::/user.slice/user-1000.slice/session-1.scope\n",
    starttime: int = 123456,
    environ: bytes = b"",
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "status").write_text(
        f"Name:\t{comm}\nState:\tS (sleeping)\nPid:\t{pid}\nPPid:\t{ppid}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n",
        encoding="utf-8",
    )
    (pdir / "comm").write_text(f"{comm}\n", encoding="utf-8")
    (pdir / "cmdline").write_bytes(cmdline)
    (pdir / "cgroup").write_text(cgroup, encoding="utf-8")
    # /proc/<pid>/stat: fields after ') ' where index 0=state, 1=ppid, 19=starttime
    fields = ["S", str(ppid)] + ["0"] * 17 + [str(starttime), "0"]
    (pdir / "stat").write_text(f"{pid} ({comm}) " + " ".join(fields) + "\n", encoding="utf-8")
    if environ:
        (pdir / "environ").write_bytes(environ)


class _StaticGpuProbe:
    def __init__(self, gpus: list[dict], procs: list[dict] | None = None, ok: bool = True) -> None:
        self.gpus = gpus
        self.procs = procs if procs is not None else []
        self.ok = ok

    def probe(self) -> tuple[list[dict], list[dict], bool]:
        return list(self.gpus), list(self.procs), self.ok


class _NoopCheckpoint:
    def __init__(self, available: bool = True) -> None:
        self._available = available
        self.calls: list[tuple[str, int]] = []

    def is_available(self) -> bool:
        return self._available

    def suspend(self, pid: int) -> None:
        self.calls.append(("suspend", int(pid)))

    def resume(self, pid: int) -> None:
        self.calls.append(("resume", int(pid)))

    def get_state(self, pid: int) -> str:
        return "running"

    def unlock(self, pid: int) -> None:
        self.calls.append(("unlock", int(pid)))


class TestSlurm2611CgroupJobResolution(unittest.TestCase):
    def setUp(self) -> None:
        with _SCONTROL_PIDINFO_CACHE_LOCK:
            _SCONTROL_PIDINFO_CACHE.clear()

    def tearDown(self) -> None:
        with _SCONTROL_PIDINFO_CACHE_LOCK:
            _SCONTROL_PIDINFO_CACHE.clear()

    def test_legacy_job_cgroup_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            proc_root = Path(tmp_s) / "proc"
            cg_root = Path(tmp_s) / "cgroup"
            _write_fake_proc(
                proc_root,
                4001,
                uid=1000,
                ppid=1,
                cgroup="0::/system.slice/slurmstepd.scope/job_4242/step_batch\n",
            )
            with mock.patch.object(daemon_mod.subprocess, "run") as mock_run:
                jid = _read_proc_slurm_cgroup_job_id(4001, proc_root=proc_root, cgroup_root=cg_root)
            self.assertEqual(jid, "4242")
            mock_run.assert_not_called()

    def test_slurm2611_opaque_cgroup_resolved_via_ppid_root_slurmstepd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            proc_root = Path(tmp_s) / "proc"
            cg_root = Path(tmp_s) / "cgroup"
            opaque_cg = "0::/system.slice/slurmstepd.scope/sCSXMB43059Z00/step_batch/user/task_0\n"
            _write_fake_proc(
                proc_root,
                5000,
                uid=0,
                ppid=1,
                comm="slurmstepd",
                cmdline=b"slurmstepd: [1072.batch]\x00\x00\x00",
                cgroup="0::/system.slice/slurmstepd.scope/sCSXMB43059Z00/step_batch/slurm\n",
            )
            _write_fake_proc(proc_root, 5001, uid=1000, ppid=5000, comm="bash", cgroup=opaque_cg)
            _write_fake_proc(proc_root, 5002, uid=1000, ppid=5001, comm="python3", cgroup=opaque_cg)

            with mock.patch.object(daemon_mod.subprocess, "run") as mock_run:
                jid = _read_proc_slurm_cgroup_job_id(5002, proc_root=proc_root, cgroup_root=cg_root)
            self.assertEqual(jid, "1072")
            mock_run.assert_not_called()

    def test_slurm2611_ignores_non_root_spoofed_slurmstepd_ancestor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            proc_root = Path(tmp_s) / "proc"
            cg_root = Path(tmp_s) / "cgroup"
            opaque_cg = "0::/system.slice/slurmstepd.scope/sCSXMB43059Z00/step_0/user/task_0\n"
            _write_fake_proc(
                proc_root,
                6000,
                uid=0,
                ppid=1,
                comm="slurmstepd",
                cmdline=b"slurmstepd: [1072.0]\x00",
                cgroup="0::/system.slice/slurmstepd.scope/sCSXMB43059Z00/step_0/slurm\n",
            )
            # Attacker-controlled non-root wrapper trying to spoof slurmstepd for another job ID
            _write_fake_proc(
                proc_root,
                6001,
                uid=1000,
                ppid=6000,
                comm="slurmstepd",
                cmdline=b"slurmstepd: [9999.batch]\x00",
                cgroup=opaque_cg,
            )
            _write_fake_proc(proc_root, 6002, uid=1000, ppid=6001, comm="python3", cgroup=opaque_cg)

            with mock.patch.object(daemon_mod.subprocess, "run") as mock_run:
                jid = _read_proc_slurm_cgroup_job_id(6002, proc_root=proc_root, cgroup_root=cg_root)
            self.assertEqual(jid, "1072")
            mock_run.assert_not_called()

    def test_slurm2611_reparented_process_resolved_via_step_cgroup_procs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            proc_root = Path(tmp_s) / "proc"
            cg_root = Path(tmp_s) / "cgroup"
            opaque_cg = "0::/system.slice/slurmstepd.scope/sCSXMB43059Z00/step_batch/user/task_0\n"
            _write_fake_proc(
                proc_root,
                7000,
                uid=0,
                ppid=1,
                comm="slurmstepd",
                cmdline=b"slurmstepd: [1072.batch]\x00",
            )
            # Reparented to PID 1 so PPid walk reaches init without seeing slurmstepd
            _write_fake_proc(proc_root, 7010, uid=1000, ppid=1, comm="python3", cgroup=opaque_cg)
            step_slurm_dir = cg_root / "system.slice" / "slurmstepd.scope" / "sCSXMB43059Z00" / "step_batch" / "slurm"
            step_slurm_dir.mkdir(parents=True, exist_ok=True)
            (step_slurm_dir / "cgroup.procs").write_text("7000\n", encoding="utf-8")

            with mock.patch.object(daemon_mod.subprocess, "run") as mock_run:
                jid = _read_proc_slurm_cgroup_job_id(7010, proc_root=proc_root, cgroup_root=cg_root)
            self.assertEqual(jid, "1072")
            mock_run.assert_not_called()

    def test_slurm2611_scontrol_pidinfo_fallback_cached_by_pid_and_starttime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            proc_root = Path(tmp_s) / "proc"
            cg_root = Path(tmp_s) / "cgroup"
            opaque_cg = "0::/system.slice/slurmstepd.scope/sCSXMB43059Z00/step_batch/user/task_0\n"
            _write_fake_proc(proc_root, 8010, uid=1000, ppid=1, comm="python3", cgroup=opaque_cg, starttime=55555)

            fake_res_1 = subprocess.CompletedProcess(
                args=["scontrol", "pidinfo", "8010"],
                returncode=0,
                stdout="8010 is part of Slurm JobId=2088\n",
                stderr="",
            )
            fake_res_2 = subprocess.CompletedProcess(
                args=["scontrol", "pidinfo", "8010"],
                returncode=0,
                stdout="Slurm JobId=3099 ends at 2026-12-31T12:00:00\n",
                stderr="",
            )
            with mock.patch.object(daemon_mod.subprocess, "run", side_effect=[fake_res_1, fake_res_2]) as mock_run:
                self.assertEqual(_read_proc_slurm_cgroup_job_id(8010, proc_root=proc_root, cgroup_root=cg_root), "2088")
                # Second call with identical (pid, starttime) hits cache without spawning scontrol
                self.assertEqual(_read_proc_slurm_cgroup_job_id(8010, proc_root=proc_root, cgroup_root=cg_root), "2088")
                self.assertEqual(mock_run.call_count, 1)

                # Simulate PID reuse with new starttime -> must re-query scontrol and evict stale entry
                _write_fake_proc(proc_root, 8010, uid=1000, ppid=1, comm="python3", cgroup=opaque_cg, starttime=99999)
                self.assertEqual(_read_proc_slurm_cgroup_job_id(8010, proc_root=proc_root, cgroup_root=cg_root), "3099")
                self.assertEqual(mock_run.call_count, 2)

    def test_spoofed_environ_rejected_when_host_has_slurm_cgroup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            proc_root = Path(tmp_s) / "proc"
            cg_root = Path(tmp_s) / "cgroup"
            # Rogue process outside slurmstepd.scope forging SLURM_JOB_ID=1072 in environ
            _write_fake_proc(
                proc_root,
                9010,
                uid=1000,
                ppid=1,
                comm="python3",
                cgroup="0::/user.slice/user-1000.slice/session-1.scope\n",
                environ=b"SLURM_JOB_ID=1072\x00",
            )
            with (
                mock.patch.object(
                    daemon_mod,
                    "_read_proc_slurm_cgroup_job_id",
                    side_effect=lambda p: _read_proc_slurm_cgroup_job_id(p, proc_root=proc_root, cgroup_root=cg_root),
                ),
                mock.patch.object(daemon_mod, "_host_has_slurm_cgroup", return_value=True),
                mock.patch.object(daemon_mod, "_read_proc_slurm_job_id", return_value="1072") as mock_env,
                mock.patch.object(daemon_mod.subprocess, "run") as mock_run,
            ):
                verified = _verify_proc_slurm_job_id(9010, expected_job_id="1072")
            self.assertIsNone(verified)
            mock_env.assert_not_called()
            mock_run.assert_not_called()

    def test_poll_once_binds_owner_pid_using_slurm2611_cgroup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg = PreemptConfig(
                node_id="n-slurm2611",
                enabled_gpus=[0],
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                use_systemd_scope=False,
            )
            daemon = PreemptDaemon(cfg)
            try:
                daemon.gpu_probe = _StaticGpuProbe(
                    gpus=[{"index": 0, "util": 0, "memUsedMiB": 2048, "memTotalMiB": 32768, "uuid": "GPU-0"}],
                    procs=[{"gpuIndex": 0, "pid": 5002, "usedMemoryMiB": 2048, "name": "python3"}],
                )
                daemon.register_owner(job_id="1072", gpu_index=0, uid=1000, pid=None)
                self.assertIsNone(daemon._owners[0].pid)

                with (
                    mock.patch.object(daemon_mod, "_read_proc_uid", return_value=1000),
                    mock.patch.object(daemon_mod, "_read_proc_starttime", return_value=77777),
                    mock.patch.object(daemon_mod, "_is_slurm_job_pid", return_value=True),
                    mock.patch.object(daemon_mod, "_verify_proc_slurm_job_id", return_value="1072"),
                ):
                    daemon.poll_once()

                self.assertEqual(daemon._owners[0].pid, 5002)
                self.assertEqual(daemon.get_status()["gpus"][0]["ownerPid"], 5002)
            finally:
                daemon.db.close()


class TestReclaimDisabledAndTelemetryFixes(unittest.TestCase):
    def _make_daemon(self, tmp: Path, *, enabled_gpus: list[int] | None = None, excluded_gpus: list[int] | None = None) -> PreemptDaemon:
        cfg = PreemptConfig(
            node_id="test-node",
            enabled_gpus=enabled_gpus if enabled_gpus is not None else [0],
            excluded_gpus=excluded_gpus if excluded_gpus is not None else [],
            runtime_dir=str(tmp / "run"),
            state_db_path=str(tmp / "state.db"),
            borrow_log_dir=str(tmp / "logs"),
            use_systemd_scope=False,
            allow_root_borrow=True,
            external_confirm_ticks=1,
        )
        daemon = PreemptDaemon(cfg)
        daemon.checkpoint = _NoopCheckpoint(available=True)
        daemon.gpu_probe = _StaticGpuProbe(
            gpus=[{"index": g, "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768, "uuid": f"GPU-{g}"} for g in (enabled_gpus or [0])],
            procs=[],
        )
        return daemon

    def _inject_running_borrower(
        self,
        daemon: PreemptDaemon,
        *,
        borrow_id: str,
        gpu_index: int,
        pid: int,
        auto_requeue: bool,
        with_owner: bool = False,
    ) -> BorrowJobRecord:
        if with_owner:
            daemon.register_owner(job_id="owner-1", gpu_index=gpu_index, uid=1000, pid=90001)
            owner = daemon._owners[gpu_index]
            owner.lent = True
            owner.checkpointed = False
        job = BorrowJobRecord(
            borrow_id=borrow_id,
            name=borrow_id,
            node=daemon.node_id,
            gpu_index=gpu_index,
            state=BorrowJobState.RUNNING,
            command="sleep 60",
            user="tester",
            auto_requeue=auto_requeue,
            pid=pid,
            pgid=pid,
            pid_starttime_ticks=12345,
        )
        with daemon._lock:
            sm = daemon._ensure_gpu_slot_locked(gpu_index)
            sm.state = (
                GpuPreemptState.BORROWED_FROM_OWNER if with_owner else GpuPreemptState.BORROWED_FROM_FREE
            )
            daemon._borrow_jobs[borrow_id] = job
            daemon._active_borrow_by_gpu[gpu_index] = borrow_id
            daemon.db.upsert_borrow_job(job)
        daemon._has_probed = True
        return job

    def test_reclaim_auto_requeue_false_terminates_and_never_freezes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                job = self._inject_running_borrower(
                    daemon,
                    borrow_id="brw-no-req",
                    gpu_index=0,
                    pid=41001,
                    auto_requeue=False,
                    with_owner=False,
                )
                with (
                    mock.patch.object(daemon, "_terminate_borrower_locked") as mock_term,
                    mock.patch.object(daemon, "_freeze_borrower_locked") as mock_freeze,
                    mock.patch.object(daemon_mod, "_pid_matches_starttime", return_value=True),
                ):
                    res = daemon.reclaim_gpu(0, reason="manual_reclaim", trigger="admin_api")

                self.assertTrue(res["reclaimed"])
                self.assertEqual(res["state"], GpuPreemptState.IDLE_FREE.value)
                self.assertEqual(job.state, BorrowJobState.CANCELLED)
                mock_term.assert_called_once()
                mock_freeze.assert_not_called()

                # Subsequent poll_once must keep GPU IDLE_FREE (zero bounce-back!)
                with mock.patch.object(daemon, "_launch_borrower_locked") as mock_launch:
                    daemon.poll_once()
                mock_launch.assert_not_called()
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.IDLE_FREE)
            finally:
                daemon.db.close()

    def test_reclaim_admin_api_on_borrowed_from_free_evicts_even_when_auto_requeue_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                job = self._inject_running_borrower(
                    daemon,
                    borrow_id="brw-free-admin",
                    gpu_index=0,
                    pid=41002,
                    auto_requeue=True,
                    with_owner=False,
                )
                with (
                    mock.patch.object(daemon, "_terminate_borrower_locked") as mock_term,
                    mock.patch.object(daemon, "_freeze_borrower_locked") as mock_freeze,
                    mock.patch.object(daemon_mod, "_pid_matches_starttime", return_value=True),
                ):
                    resp = daemon.handle_control_payload(
                        {"action": "RECLAIM", "gpu_index": 0, "reason": "admin_reclaim", "trigger": "admin_api"}
                    )

                self.assertTrue(resp["ok"])
                self.assertEqual(resp["data"]["state"], GpuPreemptState.IDLE_FREE.value)
                self.assertEqual(job.state, BorrowJobState.CANCELLED)
                mock_term.assert_called_once()
                mock_freeze.assert_not_called()

                # Poll tick 2s later must NOT re-dispatch or resume this evicted borrower
                with (
                    mock.patch.object(daemon, "_launch_borrower_locked") as mock_launch,
                    mock.patch.object(daemon, "_resume_borrower_locked") as mock_resume,
                ):
                    daemon.poll_once()
                mock_launch.assert_not_called()
                mock_resume.assert_not_called()
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.IDLE_FREE)
            finally:
                daemon.db.close()

    def test_reclaim_admin_api_on_borrowed_from_owner_preserves_freeze_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                job = self._inject_running_borrower(
                    daemon,
                    borrow_id="brw-owner-freeze",
                    gpu_index=0,
                    pid=41003,
                    auto_requeue=True,
                    with_owner=True,
                )

                def _fake_freeze(borr: BorrowJobRecord, _g: int, *, trigger: str) -> None:
                    borr.state = BorrowJobState.FROZEN

                with (
                    mock.patch.object(daemon, "_terminate_borrower_locked") as mock_term,
                    mock.patch.object(daemon, "_freeze_borrower_locked", side_effect=_fake_freeze) as mock_freeze,
                    mock.patch.object(daemon_mod, "_pid_matches_starttime", return_value=True),
                    mock.patch.object(daemon_mod, "check_memory_headroom", return_value={"ok": True}),
                ):
                    res = daemon.reclaim_gpu(
                        0,
                        reason="admin_restore_owner",
                        trigger="admin_api",
                        terminate_borrower=False,
                    )

                self.assertTrue(res["reclaimed"])
                self.assertEqual(res["state"], GpuPreemptState.OWNER_ACTIVE.value)
                self.assertEqual(job.state, BorrowJobState.FROZEN)
                mock_freeze.assert_called_once()
                mock_term.assert_not_called()
            finally:
                daemon.db.close()

    def test_claim_next_borrower_skips_frozen_job_with_auto_requeue_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                job = BorrowJobRecord(
                    borrow_id="brw-frozen-noreq",
                    name="brw-frozen-noreq",
                    node=daemon.node_id,
                    gpu_index=0,
                    state=BorrowJobState.FROZEN,
                    command="sleep 60",
                    auto_requeue=False,
                    pid=42001,
                    pid_starttime_ticks=123,
                )
                daemon._borrow_jobs[job.borrow_id] = job
                with mock.patch.object(daemon_mod, "_pid_matches_starttime", return_value=True):
                    claimed, was_frozen = daemon._claim_next_borrower_for_gpu(0)
                    has_waiting = daemon._has_waiting_borrower_locked(0)
                self.assertIsNone(claimed)
                self.assertFalse(was_frozen)
                self.assertFalse(has_waiting)
            finally:
                daemon.db.close()

    def test_submit_borrow_pinned_disabled_external_process_rejected_409_and_excluded_stays_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s), enabled_gpus=[0, 1], excluded_gpus=[1])
            try:
                # Confirm external process on GPU 0 -> transitions to DISABLED (external_process:pid=8888)
                daemon.gpu_probe = _StaticGpuProbe(
                    gpus=[
                        {"index": 0, "util": 40, "memUsedMiB": 4096, "memTotalMiB": 32768, "uuid": "GPU-0"},
                        {"index": 1, "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768, "uuid": "GPU-1"},
                    ],
                    procs=[{"gpuIndex": 0, "pid": 8888, "usedMemoryMiB": 4096, "name": "python3"}],
                )
                with mock.patch.object(daemon_mod, "_is_slurm_job_pid", return_value=False):
                    daemon.poll_once()
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.DISABLED)
                self.assertEqual(daemon._machines[0].disabled_reason, "external_process:pid=8888")

                eligible_ok = {
                    "eligible": True,
                    "cudaCheckpointAvailable": True,
                    "gateLibAvailable": True,
                    "reason": None,
                }
                with mock.patch.object(daemon_mod, "check_platform_eligibility", return_value=eligible_ok):
                    # 1. Pinned submit on DISABLED (external_process) -> GpuDisabledError (zero job persisted)
                    with self.assertRaises(GpuDisabledError) as ctx:
                        daemon.submit_borrow({"name": "pin-ext", "command": "echo hi", "gpuIndex": 0})
                    self.assertEqual(ctx.exception.gpu_index, 0)
                    self.assertEqual(ctx.exception.disabled_reason, "external_process:pid=8888")
                    self.assertEqual(len(daemon._borrow_jobs), 0)

                    # 2. Control socket payload returns structured GPU_DISABLED error
                    ctrl_resp = daemon.handle_control_payload(
                        {"action": "SUBMIT_BORROW", "name": "pin-ext", "command": "echo hi", "gpu_index": 0}
                    )
                    self.assertFalse(ctrl_resp["ok"])
                    self.assertEqual(ctrl_resp["code"], "GPU_DISABLED")
                    self.assertEqual(ctrl_resp["disabledReason"], "external_process:pid=8888")

                    # 3. Hub _map_preempt_error maps direct GpuDisabledError & wrapped remote RuntimeError to HTTP 409
                    route_err_direct = _map_preempt_error(ctx.exception)
                    self.assertEqual(route_err_direct.status, 409)
                    self.assertEqual(route_err_direct.code, "GPU_DISABLED")
                    self.assertEqual(route_err_direct.details.get("disabledReason"), "external_process:pid=8888")

                    remote_exc = RuntimeError(
                        f"Remote preemption call on test-node failed: {ctrl_resp['error']}"
                    )
                    route_err_remote = _map_preempt_error(remote_exc)
                    self.assertEqual(route_err_remote.status, 409)
                    self.assertEqual(route_err_remote.code, "GPU_DISABLED")
                    self.assertEqual(route_err_remote.details.get("disabledReason"), "external_process:pid=8888")

                    # 4. Static excluded GPU preserves ValueError -> HTTP 400 INVALID_PREEMPTION_ARGS
                    with self.assertRaises(ValueError) as excl_ctx:
                        daemon.submit_borrow({"name": "pin-excl", "command": "echo hi", "gpuIndex": 1})
                    route_err_excl = _map_preempt_error(excl_ctx.exception)
                    self.assertEqual(route_err_excl.status, 400)
                    self.assertEqual(route_err_excl.code, "INVALID_PREEMPTION_ARGS")

                    # 5. Explicit allowQueueIfDisabled=True permits queuing even while DISABLED
                    sub_allowed = daemon.submit_borrow(
                        {
                            "name": "pin-allowed",
                            "command": "echo hi",
                            "gpuIndex": 0,
                            "allowQueueIfDisabled": True,
                        }
                    )
                    self.assertEqual(sub_allowed["state"], BorrowJobState.QUEUED.value)
            finally:
                daemon.db.close()

    def test_release_owner_resets_owner_idle_streak_to_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                daemon.register_owner(job_id="job-idle-1", gpu_index=0, uid=1000, pid=os.getpid())
                with daemon._lock:
                    daemon._last_decisions[0] = IdleDecision(
                        should_lend=False,
                        idle_streak_s=42.5,
                        est_swap_s=2.0,
                        base_threshold_s=60.0,
                        effective_threshold_s=60.0,
                        predicted_idle_s=90.0,
                        cooldown_remaining_s=0.0,
                        is_idle_sample=True,
                    )
                st_before = daemon.get_status()
                self.assertAlmostEqual(st_before["gpus"][0]["ownerIdleStreakSec"], 42.5)
                self.assertAlmostEqual(st_before["gpus"][0]["predictedIdleSec"], 90.0)

                rel = daemon.release_owner(0, job_id="job-idle-1", trigger="slurm_epilog")
                self.assertTrue(rel["released"])
                self.assertEqual(rel["state"], GpuPreemptState.IDLE_FREE.value)

                st_after = daemon.get_status()
                self.assertEqual(st_after["gpus"][0]["state"], GpuPreemptState.IDLE_FREE.value)
                self.assertEqual(st_after["gpus"][0]["ownerIdleStreakSec"], 0.0)
                self.assertIsNone(st_after["gpus"][0]["predictedIdleSec"])
                self.assertNotIn(0, daemon._last_decisions)
            finally:
                daemon.db.close()

    def test_poll_once_populates_running_borrow_job_cuda_pids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            daemon = self._make_daemon(Path(tmp_s))
            try:
                job = self._inject_running_borrower(
                    daemon,
                    borrow_id="brw-live-cuda",
                    gpu_index=0,
                    pid=45000,
                    auto_requeue=True,
                    with_owner=False,
                )
                daemon.gpu_probe = _StaticGpuProbe(
                    gpus=[{"index": 0, "util": 75, "memUsedMiB": 8192, "memTotalMiB": 32768, "uuid": "GPU-0"}],
                    procs=[{"gpuIndex": 0, "pid": 45005, "usedMemoryMiB": 8192, "name": "python3"}],
                )
                with (
                    mock.patch.object(daemon, "_reap_single_borrower_locked", return_value=False),
                    mock.patch.object(daemon, "_borrower_tree_pids", return_value=[45000, 45005]),
                    mock.patch.object(daemon_mod, "_pid_matches_starttime", return_value=True),
                    mock.patch.object(daemon_mod, "_read_proc_starttime", return_value=88888),
                ):
                    daemon.poll_once()
                    st = daemon.get_status()

                self.assertEqual(job.cuda_pids, [45005])
                self.assertEqual(job.cuda_pid_starttimes, {45005: 88888})
                bj_api = next(j for j in st["borrowJobs"] if j["borrowId"] == "brw-live-cuda")
                self.assertEqual(bj_api["cudaPids"], [45005])
                self.assertIn(45005, st["gpus"][0]["borrowerPids"])

                # When CUDA child exits while wrapper still running, cudaPids clears cleanly
                daemon.gpu_probe = _StaticGpuProbe(
                    gpus=[{"index": 0, "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768, "uuid": "GPU-0"}],
                    procs=[],
                )
                with (
                    mock.patch.object(daemon, "_reap_single_borrower_locked", return_value=False),
                    mock.patch.object(daemon, "_borrower_tree_pids", return_value=[45000]),
                    mock.patch.object(daemon_mod, "_pid_matches_starttime", return_value=True),
                ):
                    daemon.poll_once()
                self.assertEqual(job.cuda_pids, [])
            finally:
                daemon.db.close()


if __name__ == "__main__":
    unittest.main()
