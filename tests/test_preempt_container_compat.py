"""Container compatibility tests: CAP_SYS_PTRACE drop-to-UID, GPU mapping, and stdlib standalone CLI."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from rexp.preempt.daemon import CheckpointExecutor, PreemptDaemon
from rexp.preempt.guard import CAP_SYS_PTRACE_BIT, has_cap_sys_ptrace, read_pid_uid_gid
from rexp.preempt.models import GpuPreemptState, PreemptConfig
from rexp.preempt.standalone_cli import (
    EXIT_FAILURE,
    EXIT_INVALID_ARGS,
    EXIT_OK,
    EXIT_TIMEOUT,
    EXIT_TRANSPORT,
    _classify_control_error,
    _exit_code_for_error,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_ckpt_stub(tmp: Path) -> tuple[Path, Path]:
    """Create a real executable `cuda-checkpoint` stub recording all argv invocations."""
    log_file = tmp / "ckpt_calls.jsonl"
    py_stub = tmp / "ckpt_stub.py"
    py_stub.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"log_path = Path({str(log_file)!r})\n"
        "args = sys.argv[1:]\n"
        "rec = {'argv': args, 'euid': os.geteuid() if hasattr(os, 'geteuid') else None}\n"
        "with log_path.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(rec) + '\\n')\n"
        "if '--get-state' in args:\n"
        "    print('running')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    if sys.platform == "win32":
        wrapper = tmp / "fake_cuda_ckpt.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{py_stub}" %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp / "fake_cuda_ckpt.sh"
        wrapper.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{py_stub}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
    return wrapper, log_file


class TestContainerCapabilityAndUidGuards(unittest.TestCase):
    def test_cap_sys_ptrace_bit_constant(self) -> None:
        self.assertEqual(CAP_SYS_PTRACE_BIT, 19)

    def test_has_cap_sys_ptrace_real_proc_status_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)

            # Default Docker container CapEff (lacks CAP_SYS_PTRACE bit 19)
            f_no = tmp / "status_container"
            f_no.write_text(
                "Name:\tpython3\n"
                "Uid:\t0\t0\t0\t0\n"
                "CapInh:\t0000000000000000\n"
                "CapPrm:\t00000000a80405fb\n"
                "CapEff:\t00000000a80405fb\n",
                encoding="utf-8",
            )
            self.assertFalse(has_cap_sys_ptrace(f_no))

            # Full privileged root CapEff
            f_full = tmp / "status_full"
            f_full.write_text("CapEff:\t000001ffffffffff\n", encoding="utf-8")
            self.assertTrue(has_cap_sys_ptrace(f_full))

            # Exact single bit 19 (1 << 19 == 0x80000)
            f_exact = tmp / "status_exact"
            f_exact.write_text("CapEff:\t0000000000080000\n", encoding="utf-8")
            self.assertTrue(has_cap_sys_ptrace(f_exact))

            # All-zero capabilities
            f_zero = tmp / "status_zero"
            f_zero.write_text("CapEff:\t0000000000000000\n", encoding="utf-8")
            self.assertFalse(has_cap_sys_ptrace(f_zero))

            # Missing CapEff line / unparseable / nonexistent file -> fail-safe True
            f_missing = tmp / "status_missing_cap"
            f_missing.write_text("Name:\tpython3\nUid:\t0\t0\t0\t0\n", encoding="utf-8")
            self.assertTrue(has_cap_sys_ptrace(f_missing))

            f_bad = tmp / "status_bad_hex"
            f_bad.write_text("CapEff:\tnot-a-hex-mask\n", encoding="utf-8")
            self.assertTrue(has_cap_sys_ptrace(f_bad))

            self.assertTrue(has_cap_sys_ptrace(tmp / "does_not_exist"))

    def test_read_pid_uid_gid_real_proc_status_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            proc_root = Path(tmp_s)

            # Distinct real vs effective UID/GID: must return (effective_uid, effective_gid)
            p_user = proc_root / "12345"
            p_user.mkdir()
            (p_user / "status").write_text(
                "Name:\ttrain.py\n"
                "State:\tS (sleeping)\n"
                "Uid:\t0\t1001\t1001\t1001\n"
                "Gid:\t0\t1002\t1002\t1002\n",
                encoding="utf-8",
            )
            self.assertEqual(read_pid_uid_gid(12345, proc_root=proc_root), (1001, 1002))

            # Root process (0, 0) is valid >= 0
            p_root = proc_root / "1"
            p_root.mkdir()
            (p_root / "status").write_text(
                "Uid:\t0\t0\t0\t0\nGid:\t0\t0\t0\t0\n",
                encoding="utf-8",
            )
            self.assertEqual(read_pid_uid_gid(1, proc_root=proc_root), (0, 0))

            # Missing Gid
            p_no_gid = proc_root / "200"
            p_no_gid.mkdir()
            (p_no_gid / "status").write_text("Uid:\t1000\t1000\t1000\t1000\n", encoding="utf-8")
            self.assertIsNone(read_pid_uid_gid(200, proc_root=proc_root))

            # Malformed / negative values
            p_bad = proc_root / "201"
            p_bad.mkdir()
            (p_bad / "status").write_text("Uid:\t1000\t-5\t1000\t1000\nGid:\t1000\t1000\t1000\t1000\n", encoding="utf-8")
            self.assertIsNone(read_pid_uid_gid(201, proc_root=proc_root))

            p_alpha = proc_root / "202"
            p_alpha.mkdir()
            (p_alpha / "status").write_text("Uid:\t1000\tabc\t1000\t1000\nGid:\t1000\t1000\t1000\t1000\n", encoding="utf-8")
            self.assertIsNone(read_pid_uid_gid(202, proc_root=proc_root))

            # Invalid or absent PIDs
            self.assertIsNone(read_pid_uid_gid(0, proc_root=proc_root))
            self.assertIsNone(read_pid_uid_gid(-10, proc_root=proc_root))
            self.assertIsNone(read_pid_uid_gid(99999, proc_root=proc_root))


class TestCheckpointExecutorSameUidDrop(unittest.TestCase):
    def test_auto_detect_and_explicit_drop_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            stub_bin, _ = _make_ckpt_stub(tmp)

            proc_no_cap = tmp / "proc_no_cap"
            (proc_no_cap / "self").mkdir(parents=True)
            (proc_no_cap / "self" / "status").write_text("CapEff:\t00000000a80405fb\n", encoding="utf-8")

            proc_with_cap = tmp / "proc_with_cap"
            (proc_with_cap / "self").mkdir(parents=True)
            (proc_with_cap / "self" / "status").write_text("CapEff:\t000001ffffffffff\n", encoding="utf-8")

            with mock.patch("os.geteuid", return_value=0, create=True):
                ex_auto_drop = CheckpointExecutor(str(stub_bin), proc_root=proc_no_cap)
                self.assertTrue(ex_auto_drop.drop_to_pid_owner)

                ex_auto_keep = CheckpointExecutor(str(stub_bin), proc_root=proc_with_cap)
                self.assertFalse(ex_auto_keep.drop_to_pid_owner)

                ex_force_false = CheckpointExecutor(
                    str(stub_bin), drop_to_pid_owner=False, proc_root=proc_no_cap
                )
                self.assertFalse(ex_force_false.drop_to_pid_owner)

                ex_force_true = CheckpointExecutor(
                    str(stub_bin), drop_to_pid_owner=True, proc_root=proc_with_cap
                )
                self.assertTrue(ex_force_true.drop_to_pid_owner)

            # Non-root euid never auto-enables drop
            with mock.patch("os.geteuid", return_value=1000, create=True):
                ex_nonroot = CheckpointExecutor(str(stub_bin), proc_root=proc_no_cap)
                self.assertFalse(ex_nonroot.drop_to_pid_owner)

    def test_real_stub_execution_and_same_uid_subprocess_plumbing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            stub_bin, log_file = _make_ckpt_stub(tmp)
            proc_root = tmp / "proc"
            (proc_root / "self").mkdir(parents=True)
            (proc_root / "self" / "status").write_text("CapEff:\t00000000a80405fb\n", encoding="utf-8")
            (proc_root / "4242").mkdir(parents=True)
            (proc_root / "4242" / "status").write_text(
                "Uid:\t1000\t1000\t1000\t1000\nGid:\t1000\t1005\t1005\t1005\n",
                encoding="utf-8",
            )
            (proc_root / "101").mkdir(parents=True)
            (proc_root / "101" / "status").write_text(
                "Uid:\t0\t0\t0\t0\nGid:\t0\t0\t0\t0\n",
                encoding="utf-8",
            )

            # 1. Direct real execution with drop_to_pid_owner=False
            ex_plain = CheckpointExecutor(
                str(stub_bin), lock_timeout_ms=2500, drop_to_pid_owner=False, proc_root=proc_root
            )
            self.assertEqual(ex_plain.get_state(4242), "running")
            ex_plain.suspend(4242)
            ex_plain.resume(4242)

            calls = [json.loads(line)["argv"] for line in log_file.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(
                calls,
                [
                    ["--get-state", "--pid", "4242"],
                    ["--action", "lock", "--pid", "4242", "--timeout", "2500"],
                    ["--action", "checkpoint", "--pid", "4242"],
                    ["--action", "restore", "--pid", "4242"],
                    ["--action", "unlock", "--pid", "4242"],
                ],
            )

            # 2. Verify user/group/extra_groups plumbing across all 5 ops while still running the real stub
            log_file.unlink()
            recorded_identities: list[tuple[list[str], dict[str, object]]] = []
            real_run = subprocess.run

            def _recording_real_run(argv, **kwargs):
                ident = {k: kwargs[k] for k in ("user", "group", "extra_groups") if k in kwargs}
                recorded_identities.append((list(argv), ident))
                clean_kwargs = {k: v for k, v in kwargs.items() if k not in ("user", "group", "extra_groups")}
                return real_run(argv, **clean_kwargs)

            with (
                mock.patch("os.geteuid", return_value=0, create=True),
                mock.patch("rexp.preempt.daemon.subprocess.run", side_effect=_recording_real_run),
            ):
                ex_drop = CheckpointExecutor(str(stub_bin), lock_timeout_ms=3000, proc_root=proc_root)
                self.assertTrue(ex_drop.drop_to_pid_owner)

                self.assertEqual(ex_drop.get_state(4242), "running")
                ex_drop.lock(4242)
                ex_drop.checkpoint(4242)
                ex_drop.restore(4242)
                ex_drop.unlock(4242)
                # Root target PID (uid 0) MUST NOT drop
                self.assertEqual(ex_drop.get_state(101), "running")
                # Missing PID MUST NOT crash or pass user/group
                self.assertEqual(ex_drop.get_state(99999), "running")

            self.assertEqual(len(recorded_identities), 7)
            for idx in range(5):
                self.assertEqual(
                    recorded_identities[idx][1],
                    {"user": 1000, "group": 1005, "extra_groups": []},
                    f"Call {idx} ({recorded_identities[idx][0]}) must pass exact same-UID drop kwargs",
                )
            # Root PID 101 and absent PID 99999 receive empty identity kwargs
            self.assertEqual(recorded_identities[5][1], {})
            self.assertEqual(recorded_identities[6][1], {})

            # Verify the real stub actually executed all 7 times
            real_exec_lines = [
                json.loads(line)["argv"] for line in log_file.read_text(encoding="utf-8").splitlines() if line
            ]
            self.assertEqual(len(real_exec_lines), 7)


class TestSlurmToPhysicalGpuEndToEnd(unittest.TestCase):
    def test_slurm_to_physical_gpu_3_to_0_register_reclaim_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg = PreemptConfig(
                node_id="ctr-gpu3",
                enabled_gpus=[0],
                slurm_to_physical_gpu={3: 0},
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                use_systemd_scope=False,
            )
            daemon = PreemptDaemon(cfg)
            try:
                reg = daemon.register_owner(job_id="777", gpu_index=3, uid=1000)
                self.assertEqual(reg["gpuIndex"], 0)
                self.assertEqual(reg["state"], GpuPreemptState.OWNER_ACTIVE.value)
                shm_path = Path(reg["shmPath"])
                self.assertEqual(shm_path.name, "job_777_gpu3.shm")
                self.assertTrue(shm_path.is_file())
                self.assertIn(0, daemon._owners)
                self.assertNotIn(3, daemon._owners)
                self.assertNotIn(3, daemon._machines)

                # Direct Python call reclaim_gpu(3) resolves Slurm 3 -> physical 0
                rec_direct = daemon.reclaim_gpu(gpu_index=3, reason="direct_check")
                self.assertEqual(rec_direct["gpuIndex"], 0)
                self.assertTrue(rec_direct["reclaimed"])
                self.assertEqual(rec_direct["state"], GpuPreemptState.OWNER_ACTIVE.value)
                self.assertNotIn(3, daemon._machines)

                # Control payload RECLAIM with slurm_prolog trigger resolves 3 -> 0 once
                rec_ctrl = daemon.handle_control_payload(
                    {"action": "RECLAIM", "gpu_index": 3, "reason": "prolog", "trigger": "slurm_prolog"}
                )
                self.assertTrue(rec_ctrl["ok"])
                self.assertEqual(rec_ctrl["data"]["gpuIndex"], 0)
                self.assertTrue(rec_ctrl["data"]["reclaimed"])
                self.assertNotIn(3, daemon._machines)

                # Direct Python call release_owner(3) transitions slot 0 cleanly back to IDLE_FREE
                rel = daemon.release_owner(gpu_index=3, job_id="777")
                self.assertEqual(rel["gpuIndex"], 0)
                self.assertTrue(rel["released"])
                self.assertEqual(rel["state"], GpuPreemptState.IDLE_FREE.value)
                self.assertNotIn(0, daemon._owners)
                self.assertNotIn(3, daemon._machines)
                self.assertFalse(shm_path.exists())
            finally:
                daemon.db.close()

    def test_overlapping_map_no_double_translation_reclaim_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg = PreemptConfig(
                node_id="overlap-map",
                enabled_gpus=[1, 2],
                slurm_to_physical_gpu={0: 1, 1: 2},
                runtime_dir=str(tmp / "run"),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(tmp / "logs"),
                use_systemd_scope=False,
            )
            daemon = PreemptDaemon(cfg)
            try:
                r0 = daemon.register_owner(job_id="j1", gpu_index=0, uid=1000)
                r1 = daemon.register_owner(job_id="j2", gpu_index=1, uid=1000)
                self.assertEqual(r0["gpuIndex"], 1)
                self.assertEqual(r1["gpuIndex"], 2)

                # Non-slurm physical reclaim on GPU 1 must stay physical 1 (not translate 1 -> 2)
                rec_p1 = daemon.handle_control_payload({"action": "RECLAIM", "gpu_index": 1, "trigger": "admin_api"})
                self.assertTrue(rec_p1["ok"])
                self.assertEqual(rec_p1["data"]["gpuIndex"], 1)

                # Slurm reclaim on Slurm GPU 0 translates 0 -> 1 once (not 0 -> 1 -> 2)
                rec_s0 = daemon.handle_control_payload({"action": "RECLAIM", "gpu_index": 0, "trigger": "slurm_prolog"})
                self.assertTrue(rec_s0["ok"])
                self.assertEqual(rec_s0["data"]["gpuIndex"], 1)

                # Non-slurm physical release on GPU 1 releases j1 on slot 1, leaving j2 on slot 2 untouched
                rel_p1 = daemon.handle_control_payload({"action": "RELEASE", "gpu_index": 1, "job_id": "j1"})
                self.assertTrue(rel_p1["ok"])
                self.assertEqual(rel_p1["data"]["gpuIndex"], 1)
                self.assertTrue(rel_p1["data"]["released"])
                self.assertNotIn(1, daemon._owners)
                self.assertIn(2, daemon._owners)

                # Slurm epilog release on Slurm GPU 1 translates 1 -> 2 and releases j2
                rel_s1 = daemon.handle_control_payload(
                    {"action": "RELEASE", "gpu_index": 1, "job_id": "j2", "trigger": "slurm_epilog"}
                )
                self.assertTrue(rel_s1["ok"])
                self.assertEqual(rel_s1["data"]["gpuIndex"], 2)
                self.assertTrue(rel_s1["data"]["released"])
                self.assertNotIn(2, daemon._owners)
            finally:
                daemon.db.close()


class TestStandalonePreemptCli(unittest.TestCase):
    def _run_cli(
        self,
        args: list[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 20.0,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "rexp.preempt.standalone_cli", *args],
            cwd=str(REPO_ROOT),
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def test_zero_heavy_third_party_imports_and_help_lists_all_subcommands(self) -> None:
        src = (REPO_ROOT / "rexp" / "preempt" / "standalone_cli.py").read_text(encoding="utf-8")
        tree = ast.parse(src, feature_version=(3, 10))
        forbidden = {"typer", "rich", "fastapi", "pydantic", "starlette", "uvicorn"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".", 1)[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".", 1)[0], forbidden)

        p = self._run_cli(["preempt", "--help"])
        self.assertEqual(p.returncode, EXIT_OK, p.stderr)
        for subcmd in (
            "daemon",
            "status",
            "reclaim",
            "register-owner",
            "release",
            "submit-borrow",
            "cancel-borrow",
            "borrow-logs",
        ):
            self.assertIn(subcmd, p.stdout)

    def test_invalid_args_and_timeout_exit_2_json(self) -> None:
        cases = [
            (["preempt", "reclaim", "--gpu", "0", "--timeout", "0", "--json"], None),
            (["preempt", "reclaim", "--gpu", "0", "--timeout", "-2.5", "--json"], None),
            (["preempt", "reclaim", "--gpu", "0", "--timeout", "nan", "--json"], None),
            (["preempt", "reclaim", "--gpu", "0", "--timeout", "inf", "--json"], None),
            (["preempt", "reclaim", "--gpu", "0", "--timeout", "not-a-num", "--json"], None),
            (["preempt", "register-owner", "--job-id", "42", "--gpu", "0", "--timeout", "0", "--json"], None),
            (["preempt", "release", "--gpu", "0", "--timeout", "-1", "--json"], None),
            (["preempt", "submit-borrow", "--json"], None),
            (["preempt", "submit-borrow", "--json-stdin", "--json"], "{not-valid-json"),
            (["preempt", "submit-borrow", "--name", "j", "--command", "echo hi", "--env", "NO_EQUALS", "--json"], None),
        ]
        for argv, stdin_val in cases:
            proc = self._run_cli(argv, stdin_text=stdin_val)
            self.assertEqual(proc.returncode, EXIT_INVALID_ARGS, f"argv={argv} stderr={proc.stderr} stdout={proc.stdout}")
            payload = json.loads(proc.stdout.strip())
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["code"], "INVALID_ARGS")

    def test_missing_socket_exit_4_transport_error_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            missing_sock = str(Path(tmp_s) / "nonexistent" / "control.sock")
            for argv in (
                ["preempt", "status", "--socket", missing_sock, "--json"],
                ["status", "--socket", missing_sock, "--json"],
                ["preempt", "reclaim", "--gpu", "0", "--socket", missing_sock, "--json"],
                ["preempt", "release", "--gpu", "0", "--socket", missing_sock, "--json"],
            ):
                proc = self._run_cli(argv)
                self.assertEqual(proc.returncode, EXIT_TRANSPORT, f"argv={argv} out={proc.stdout} err={proc.stderr}")
                payload = json.loads(proc.stdout.strip())
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["code"], "TRANSPORT_ERROR")

    def test_error_classification_and_exit_code_mapping(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        srv_conn, _ = srv.accept()
        try:
            cli.settimeout(0.05)
            try:
                cli.recv(16)
                self.fail("Expected real socket timeout")
            except OSError as exc:
                code = _classify_control_error(exc)
                self.assertEqual(code, "TIMEOUT_ERROR")
                self.assertEqual(_exit_code_for_error(code), EXIT_TIMEOUT)
        finally:
            cli.close()
            srv_conn.close()
            srv.close()

        self.assertEqual(_exit_code_for_error(_classify_control_error(FileNotFoundError("no sock"))), EXIT_TRANSPORT)
        self.assertEqual(
            _exit_code_for_error(_classify_control_error(ConnectionRefusedError("refused"), daemon_alive=False)),
            EXIT_TRANSPORT,
        )
        self.assertEqual(
            _exit_code_for_error(_classify_control_error(ConnectionRefusedError("refused"), daemon_alive=True)),
            EXIT_TIMEOUT,
        )
        self.assertEqual(
            _exit_code_for_error(_classify_control_error(ConnectionRefusedError("refused"))),
            EXIT_TIMEOUT,
        )
        self.assertEqual(_exit_code_for_error("DAEMON_ERROR"), EXIT_FAILURE)

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and sys.platform != "win32", "requires POSIX AF_UNIX")
    def test_posix_end_to_end_cli_against_real_daemon_and_timeout_exit_3(self) -> None:
        import pwd

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            run_dir = tmp / "run"
            log_dir = tmp / "logs"
            fake_ckpt = tmp / "cuda-checkpoint"
            fake_ckpt.write_text("#!/bin/sh\necho running\nexit 0\n", encoding="utf-8")
            fake_ckpt.chmod(0o755)
            fake_gate = tmp / "librexp_gpu_gate.so"
            fake_gate.write_bytes(b"\x7fELF")
            cur_user = pwd.getpwuid(os.getuid()).pw_name
            cfg = PreemptConfig(
                node_id="cli-e2e",
                enabled_gpus=[0],
                slurm_to_physical_gpu={3: 0},
                cuda_checkpoint_bin=str(fake_ckpt),
                gate_lib_path=str(fake_gate),
                runtime_dir=str(run_dir),
                state_db_path=str(tmp / "state.db"),
                borrow_log_dir=str(log_dir),
                use_systemd_scope=False,
                default_borrow_user=cur_user,
                allow_root_borrow=True,
            )
            daemon = PreemptDaemon(cfg)
            daemon.start()
            sock = str(cfg.control_socket_path)
            try:
                # 1. status
                p_st = self._run_cli(["preempt", "status", "--socket", sock, "--json"])
                self.assertEqual(p_st.returncode, EXIT_OK, f"{p_st.stdout}\n{p_st.stderr}")
                st_data = json.loads(p_st.stdout)
                self.assertEqual(st_data["nodeId"], "cli-e2e")

                # 2. register-owner (Slurm GPU 3 -> physical 0)
                p_reg = self._run_cli(
                    [
                        "preempt",
                        "register-owner",
                        "--job-id",
                        "888",
                        "--gpu",
                        "3",
                        "--uid",
                        str(os.getuid()),
                        "--gpu-count",
                        "1",
                        "--nnodes",
                        "1",
                        "--socket",
                        sock,
                        "--json",
                    ]
                )
                self.assertEqual(p_reg.returncode, EXIT_OK, f"{p_reg.stdout}\n{p_reg.stderr}")
                reg_data = json.loads(p_reg.stdout)
                self.assertEqual(reg_data["gpuIndex"], 0)
                self.assertTrue(Path(reg_data["shmPath"]).name == "job_888_gpu3.shm")

                # 3. reclaim
                p_rec = self._run_cli(
                    [
                        "preempt",
                        "reclaim",
                        "--gpu",
                        "3",
                        "--reason",
                        "e2e_test",
                        "--trigger",
                        "slurm_prolog",
                        "--timeout",
                        "10",
                        "--socket",
                        sock,
                        "--json",
                    ]
                )
                self.assertEqual(p_rec.returncode, EXIT_OK, f"{p_rec.stdout}\n{p_rec.stderr}")
                rec_data = json.loads(p_rec.stdout)
                self.assertEqual(rec_data["gpuIndex"], 0)
                self.assertTrue(rec_data["reclaimed"])

                # 4. submit-borrow via --json-stdin (stays QUEUED while owner active)
                submit_body = json.dumps(
                    {
                        "name": "cli-borrow-1",
                        "command": "echo borrow_ok && sleep 30",
                        "gpu_index": 0,
                        "workdir": str(tmp),
                        "user": cur_user,
                        "auto_requeue": False,
                        "env": {"DEMO_KEY": "demo_val"},
                    }
                )
                p_sub = self._run_cli(
                    ["preempt", "submit-borrow", "--socket", sock, "--json", "--json-stdin"],
                    stdin_text=submit_body,
                )
                self.assertEqual(p_sub.returncode, EXIT_OK, f"{p_sub.stdout}\n{p_sub.stderr}")
                sub_data = json.loads(p_sub.stdout)
                borrow_id = sub_data["borrowId"]
                self.assertTrue(borrow_id)

                # 5. borrow-logs
                p_logs = self._run_cli(
                    ["preempt", "borrow-logs", "--lines", "50", "--socket", sock, "--json", "--", borrow_id]
                )
                self.assertEqual(p_logs.returncode, EXIT_OK, p_logs.stderr)
                logs_data = json.loads(p_logs.stdout)
                self.assertEqual(logs_data["borrowId"], borrow_id)

                # 6. cancel-borrow
                p_cancel = self._run_cli(
                    ["preempt", "cancel-borrow", "--socket", sock, "--json", "--", borrow_id]
                )
                self.assertEqual(p_cancel.returncode, EXIT_OK, p_cancel.stderr)
                cancel_data = json.loads(p_cancel.stdout)
                self.assertEqual(cancel_data["state"], "CANCELLED")

                # 7. release
                p_rel = self._run_cli(
                    [
                        "preempt",
                        "release",
                        "--gpu",
                        "3",
                        "--job-id",
                        "888",
                        "--trigger",
                        "slurm_epilog",
                        "--socket",
                        sock,
                        "--json",
                    ]
                )
                self.assertEqual(p_rel.returncode, EXIT_OK, p_rel.stderr)
                rel_data = json.loads(p_rel.stdout)
                self.assertEqual(rel_data["gpuIndex"], 0)
                self.assertTrue(rel_data["released"])
                self.assertEqual(rel_data["state"], "IDLE_FREE")
            finally:
                daemon.stop()

            # 8. Slow AF_UNIX socket -> exit 3 (TIMEOUT_ERROR)
            slow_sock = tmp / "slow.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(slow_sock))
            srv.listen(1)
            stop_slow = threading.Event()

            def _accept_and_stall() -> None:
                try:
                    srv.settimeout(2.0)
                    conn, _ = srv.accept()
                    stop_slow.wait(2.0)
                    conn.close()
                except OSError:
                    pass

            th = threading.Thread(target=_accept_and_stall, daemon=True)
            th.start()
            try:
                p_to = self._run_cli(
                    ["preempt", "reclaim", "--gpu", "0", "--timeout", "0.15", "--socket", str(slow_sock), "--json"]
                )
                self.assertEqual(p_to.returncode, EXIT_TIMEOUT, f"out={p_to.stdout} err={p_to.stderr}")
                to_data = json.loads(p_to.stdout.strip())
                self.assertFalse(to_data["ok"])
                self.assertEqual(to_data["code"], "TIMEOUT_ERROR")
            finally:
                stop_slow.set()
                srv.close()
                th.join(timeout=2.0)

            # 9. Stale socket with confirmed dead PID file -> exit 4 (TRANSPORT_ERROR)
            stale_dir = tmp / "stale"
            stale_dir.mkdir()
            stale_sock = stale_dir / "control.sock"
            dead_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            dead_srv.bind(str(stale_sock))
            dead_srv.close()
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_proc.wait(timeout=5.0)
            (stale_dir / "rexp-preemptd.pid").write_text(f"{dead_proc.pid}\n", encoding="utf-8")

            p_dead = self._run_cli(["preempt", "status", "--socket", str(stale_sock), "--json"])
            self.assertEqual(p_dead.returncode, EXIT_TRANSPORT, f"out={p_dead.stdout} err={p_dead.stderr}")
            dead_data = json.loads(p_dead.stdout.strip())
            self.assertEqual(dead_data["code"], "TRANSPORT_ERROR")

            # 10. Real `standalone_cli preempt daemon --config ... --socket ...` lifecycle
            daemon_dir = tmp / "cli_daemon"
            daemon_dir.mkdir()
            daemon_sock = daemon_dir / "custom_control.sock"
            cfg_yaml = daemon_dir / "preempt.yaml"
            cfg_yaml.write_text(
                f"node_id: cli-daemon-sub\n"
                f"enabled_gpus: [0]\n"
                f"runtime_dir: {str(daemon_dir / 'run')}\n"
                f"state_db_path: {str(daemon_dir / 'state.db')}\n"
                f"borrow_log_dir: {str(daemon_dir / 'logs')}\n"
                f"use_systemd_scope: false\n",
                encoding="utf-8",
            )
            d_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "rexp.preempt.standalone_cli",
                    "preempt",
                    "daemon",
                    "--config",
                    str(cfg_yaml),
                    "--socket",
                    str(daemon_sock),
                ],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not daemon_sock.exists():
                    if d_proc.poll() is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(daemon_sock.exists(), f"daemon socket did not appear; rc={d_proc.poll()}")
                p_live = self._run_cli(["preempt", "status", "--socket", str(daemon_sock), "--json"])
                self.assertEqual(p_live.returncode, EXIT_OK, p_live.stderr)
                self.assertEqual(json.loads(p_live.stdout)["nodeId"], "cli-daemon-sub")
            finally:
                d_proc.send_signal(signal.SIGTERM)
                d_proc.wait(timeout=10.0)


if __name__ == "__main__":
    unittest.main()
