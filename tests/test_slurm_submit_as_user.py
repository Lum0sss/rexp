"""Unit and kernel-level tests for Slurm multi-user submission via `user_node_bindings` and `sudo -n -u`."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.host import RouteError
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.plugins.modules import account_bindings as account_bindings_mod
from rexp.hub.plugins.modules import jobs as jobs_mod
from rexp.hub.plugins.schedulers import slurm as slurm_mod
from rexp.hub.plugins.schedulers.slurm import SlurmSchedulerPlugin, SubmitJobSpec, parse_squeue_json
from rexp.hub.store import HubStore


class _FakePwd:
    """In-memory POSIX `pwd` double so UID/username resolution tests run identically on Windows and Linux."""

    def __init__(self, entries: dict[str, int]) -> None:
        self._by_name = {name: SimpleNamespace(pw_name=name, pw_uid=uid) for name, uid in entries.items()}
        self._by_uid = {uid: SimpleNamespace(pw_name=name, pw_uid=uid) for name, uid in entries.items()}

    def getpwnam(self, name: str) -> SimpleNamespace:
        if name not in self._by_name:
            raise KeyError(name)
        return self._by_name[name]

    def getpwuid(self, uid: int) -> SimpleNamespace:
        if uid not in self._by_uid:
            raise KeyError(uid)
        return self._by_uid[uid]


class SlurmSubmitAsUserUnitTests(unittest.TestCase):
    def test_submit_and_cancel_use_sudo_when_enabled(self) -> None:
        calls: list[tuple[list[str], dict[str, str] | None]] = []

        def runner(argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            calls.append((list(argv), extra_env))
            if "sbatch" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout="4242\n", stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(
                runner=runner,
                log_dir=tmp,
                submit_as_user=True,
                sudo_bin="/usr/bin/sudo",
            )
            spec = SubmitJobSpec.from_dict(
                {
                    "name": "train-bert",
                    "command": "python train.py",
                    "workdir": "/mnt/6t-disk/alice-home/proj",
                    "user": "alice_linux",
                    "extraEnv": {"HF_HUB_OFFLINE": "1", "SECRET_TOKEN": "tok-123"},
                }
            )
            res = sched.submit_job(spec)
            self.assertEqual(res["jobId"], "4242")
            self.assertEqual(res["details"]["submittedAs"], "alice_linux")
            self.assertEqual(res["details"]["stdout"], "/mnt/6t-disk/alice-home/proj/rexp-slurm-4242.out")

            argv, extra_env = calls[0]
            self.assertEqual(
                argv[:5],
                ["/usr/bin/sudo", "-n", "-u", "alice_linux", "--preserve-env=HF_HUB_OFFLINE,SECRET_TOKEN"],
            )
            self.assertEqual(argv[5], "sbatch")
            self.assertIn("--output=/mnt/6t-disk/alice-home/proj/rexp-slurm-%j.out", argv)
            self.assertEqual(extra_env, {"HF_HUB_OFFLINE": "1", "SECRET_TOKEN": "tok-123"})

            sched.cancel_job("4242", user="alice_linux")
            cancel_argv, _ = calls[1]
            self.assertEqual(cancel_argv, ["/usr/bin/sudo", "-n", "-u", "alice_linux", "scancel", "4242"])

    def test_refuses_root_and_invalid_usernames(self) -> None:
        def runner(argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(argv, 0, stdout="1\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(runner=runner, log_dir=tmp, submit_as_user=True)
            for bad_user in ("root", "local-admin", "LOCAL-ADMIN", "ubuntu", "slurm", "munge", "alice;rm"):
                with self.subTest(bad_user=bad_user):
                    with self.assertRaises(ValueError):
                        sched.submit_job(SubmitJobSpec.from_dict({"name": "bad", "command": "id", "user": bad_user}))
                    with self.assertRaises(ValueError):
                        sched.cancel_job("4242", user=bad_user)
            # Even if Hub process itself runs as a protected user (e.g. root/ubuntu), still refuse!
            with mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="ubuntu"):
                with self.assertRaises(ValueError):
                    sched.submit_job(SubmitJobSpec.from_dict({"name": "bad3", "command": "id", "user": "ubuntu"}))
            with mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="root"):
                with self.assertRaises(ValueError):
                    sched.submit_job(SubmitJobSpec.from_dict({"name": "bad4", "command": "id", "user": "root"}))

    def test_parse_squeue_json_handles_nan_inf_bool_and_non_integer_user_id(self) -> None:
        payload = {
            "jobs": [
                {"job_id": 1, "name": "nan-uid", "user_name": "a", "user_id": float("nan"), "job_state": ["RUNNING"]},
                {"job_id": 2, "name": "inf-uid", "user_name": "a", "user_id": float("inf"), "job_state": ["RUNNING"]},
                {"job_id": 3, "name": "ninf-uid", "user_name": "a", "user_id": float("-inf"), "job_state": ["RUNNING"]},
                {"job_id": 4, "name": "frac-uid", "user_name": "a", "user_id": 2102.5, "job_state": ["RUNNING"]},
                {"job_id": 5, "name": "bool-uid", "user_name": "a", "user_id": True, "job_state": ["RUNNING"]},
                {"job_id": 6, "name": "neg-uid", "user_name": "a", "user_id": -1, "job_state": ["RUNNING"]},
                {
                    "job_id": 7,
                    "name": "wrapped-nan",
                    "user_name": "a",
                    "user_id": {"set": True, "infinite": False, "number": float("nan")},
                    "job_state": ["RUNNING"],
                },
                {"job_id": 8, "name": "float-int", "user_name": "a", "user_id": 2102.0, "job_state": ["RUNNING"]},
                {
                    "job_id": 9,
                    "name": "wrapped-int",
                    "user_name": "a",
                    "user_id": {"set": True, "infinite": False, "number": 2105},
                    "job_state": ["RUNNING"],
                },
            ]
        }
        parsed = {j["jobId"]: j["userId"] for j in parse_squeue_json(payload)}
        for bad_id in ("1", "2", "3", "4", "5", "6", "7"):
            self.assertIsNone(parsed[bad_id], f"job {bad_id} should yield userId=None")
        self.assertEqual(parsed["8"], 2102)
        self.assertEqual(parsed["9"], 2105)

    def test_cancel_job_rejects_hub_user_protected_uid_fallback_and_unicode_digits(self) -> None:
        calls: list[list[str]] = []

        def runner(argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        fake_pwd = _FakePwd({"hubowner": 1000, "ubuntu": 1001, "slurm": 999, "rexp_u2102": 2102})
        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(
                runner=runner,
                log_dir=tmp,
                submit_as_user=True,
                sudo_bin="/usr/bin/sudo",
            )
            with (
                mock.patch.object(slurm_mod, "pwd", fake_pwd),
                mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="hubowner"),
            ):
                # UID colliding with Hub service user must raise ValueError (never silently drop sudo!)
                with self.assertRaises(ValueError):
                    sched.cancel_job("5555", user="remote_mallory", detail={"user": "remote_mallory", "uid": 1000})
                # UID colliding with protected Hub account must raise ValueError
                with self.assertRaises(ValueError):
                    sched.cancel_job("5555", user="remote_mallory", detail={"user": "remote_mallory", "uid": 1001})
                # System UID < 1000 must raise ValueError
                with self.assertRaises(ValueError):
                    sched.cancel_job("5555", user="remote_mallory", detail={"user": "remote_mallory", "uid": 999})
                self.assertEqual(calls, [])

                # Unicode digits (Arabic-Indic and superscripts) must NOT be accepted as UID fallback
                sched.cancel_job("5555", user="remote_alice", detail={"user": "remote_alice", "uid": "\u0662\u0661\u0660\u0662"})
                self.assertEqual(calls[-1], ["/usr/bin/sudo", "-n", "-u", "remote_alice", "scancel", "5555"])

                sched.cancel_job("5555", user="remote_alice", detail={"user": "remote_alice", "uid": "\u00b2\u00b9\u2070\u00b2"})
                self.assertEqual(calls[-1], ["/usr/bin/sudo", "-n", "-u", "remote_alice", "scancel", "5555"])

                # ASCII digits still fall back cleanly to safe placeholder rexp_u2102
                sched.cancel_job("5555", user="remote_alice", detail={"user": "remote_alice", "uid": "2102"})
                self.assertEqual(calls[-1], ["/usr/bin/sudo", "-n", "-u", "rexp_u2102", "scancel", "5555"])

    def test_submit_as_user_disabled_preserves_legacy_argv(self) -> None:
        calls: list[list[str]] = []

        def runner(argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="99\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(runner=runner, log_dir=tmp, submit_as_user=False)
            sched.submit_job(SubmitJobSpec.from_dict({"name": "legacy", "command": "id", "user": "alice_linux"}))
            self.assertEqual(calls[0][0], "sbatch")

    def test_cancel_job_falls_back_to_pwd_uid_when_remote_user_not_on_hub(self) -> None:
        squeue_payload = json.dumps(
            {
                "jobs": [
                    {
                        "job_id": 5555,
                        "name": "remote-exp",
                        "user_name": "remote_alice",
                        "user_id": 2102,
                        "job_state": ["RUNNING"],
                    }
                ]
            }
        )
        parsed = parse_squeue_json(json.loads(squeue_payload))
        self.assertEqual(parsed[0]["userId"], 2102)

        calls: list[list[str]] = []

        def runner(argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            calls.append(list(argv))
            if "squeue" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout=squeue_payload, stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        fake_pwd = _FakePwd({"hubowner": 1000, "rexp_u2102": 2102})
        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(
                runner=runner,
                log_dir=tmp,
                submit_as_user=True,
                sudo_bin="/usr/bin/sudo",
            )
            with (
                mock.patch.object(slurm_mod, "pwd", fake_pwd),
                mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="hubowner"),
            ):
                # 1. Auto-fetched detail via get_job_detail() resolves remote_alice -> uid 2102 -> rexp_u2102
                sched.cancel_job("5555")
                scancel_calls = [c for c in calls if "scancel" in c]
                self.assertEqual(scancel_calls[-1], ["/usr/bin/sudo", "-n", "-u", "rexp_u2102", "scancel", "5555"])

                # 2. Explicit user + detail with `uid` field also falls back to pwd.getpwuid(2102)
                sched.cancel_job("5555", user="remote_alice", detail={"user": "remote_alice", "uid": 2102})
                scancel_calls = [c for c in calls if "scancel" in c]
                self.assertEqual(scancel_calls[-1], ["/usr/bin/sudo", "-n", "-u", "rexp_u2102", "scancel", "5555"])


class KernelSlurmMultiUserIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.secret = "proxy-secret-test"
        self.manifest = self.root / "plugins.yaml"
        self.manifest.write_text(
            "\n".join(
                [
                    "auth:",
                    "  strategy: forward-auth",
                    "plugins:",
                    "  auth:",
                    "    forward-auth:",
                    "      enabled: true",
                    "      trustProxyHeaders: true",
                    "      trustedProxies:",
                    "        - 127.0.0.1/32",
                    "      sharedSecretHeader: x-rexp-proxy-secret",
                    f"      sharedSecret: {self.secret}",
                    "      writerGroups:",
                    "        - members",
                    "  schedulers:",
                    "    slurm:",
                    "      enabled: true",
                    "      # Omit submitAsUser: defaults to true automatically under forward-auth",
                ]
            ),
            encoding="utf-8",
        )
        self.hub_store = HubStore(self.root / "hub.db")
        self.kernel = create_hub_kernel(
            sqlite_path=self.root / "kernel.db",
            hub_store=self.hub_store,
            plugins_config_path=self.manifest,
            mock_mode=False,
        )
        self.calls: list[list[str]] = []
        slurm = self.kernel.plugin_host.get_active_scheduler()
        assert isinstance(slurm, SlurmSchedulerPlugin)

        def fake_runner(argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            self.calls.append(list(argv))
            if "sbatch" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout="7788\n", stderr="")
            if "scontrol" in argv or "squeue" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        slurm._runner = fake_runner
        self.hub_store.upsert_user_node_binding(username="alice", node_id="kss", server_username="alice_kss")
        self.hub_store.upsert_user_node_binding(username="bob", node_id="kss", server_username="bob_kss")

    def tearDown(self) -> None:
        self.kernel.stop()
        self.hub_store.close()
        self._tmp.cleanup()

    def _headers(self, user: str, groups: str = "members") -> dict[str, str]:
        return {
            "x-rexp-proxy-secret": self.secret,
            "x-auth-request-user": user,
            "x-auth-request-groups": groups,
        }

    def _call(self, method: str, path: str, user: str, body: dict | None = None) -> tuple[int, dict]:
        from rexp.hub.kernel.host import RouteError

        headers = self._headers(user)
        auth_ctx = self.kernel.plugin_host.authenticate(headers, remote_addr="127.0.0.1")
        try:
            handled, payload = self.kernel.router.dispatch(
                method,
                path,
                headers=headers,
                body=body or {},
                user=auth_ctx,
            )
            self.assertTrue(handled)
            return 200, payload
        except RouteError as exc:
            return exc.status, {"ok": False, "error": exc.message, "errorDetail": {"code": exc.code}}

    def test_forward_auth_resolves_binding_submits_and_enforces_cancel_owner(self) -> None:
        status, body = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "exp1", "command": "python run.py", "workdir": "/mnt/6t-disk/alice-home"},
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(body["details"]["submittedAs"], "alice_kss")
        self.assertEqual(self.calls[0][:4], ["sudo", "-n", "-u", "alice_kss"])
        self.assertEqual(self.calls[0][4], "sbatch")

        # Bob cannot cancel Alice's job
        bob_status, _ = self._call("POST", "/api/plugins/jobs/7788/cancel", "bob", {})
        self.assertEqual(bob_status, 403)

        # Alice can cancel her own job and scancel runs as alice_kss
        alice_status, alice_body = self._call("POST", "/api/plugins/jobs/7788/cancel", "alice", {})
        self.assertEqual(alice_status, 200, alice_body)
        scancel_calls = [c for c in self.calls if "scancel" in c]
        self.assertEqual(scancel_calls, [["sudo", "-n", "-u", "alice_kss", "scancel", "7788"]])

    def test_unbound_ambiguous_and_spoof_rejected(self) -> None:
        # Unbound user
        st_unbound, b_unbound = self._call("POST", "/api/plugins/jobs/submit", "dave", {"name": "exp2", "command": "id"})
        self.assertEqual(st_unbound, 403)
        self.assertEqual(b_unbound["errorDetail"]["code"], "NO_NODE_BINDING")

        # Non-admin user spoofing another OS user
        st_spoof, b_spoof = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "exp3", "command": "id", "user": "bob_kss"},
        )
        self.assertEqual(st_spoof, 403)
        self.assertEqual(b_spoof["errorDetail"]["code"], "FORBIDDEN_USER_SPOOF")

        # Conflicting bindings across nodes require nodelist
        self.hub_store.upsert_user_node_binding(username="alice", node_id="v100", server_username="alice_v100")
        st_ambig, b_ambig = self._call("POST", "/api/plugins/jobs/submit", "alice", {"name": "exp4", "command": "id"})
        self.assertEqual(st_ambig, 400)
        self.assertEqual(b_ambig["errorDetail"]["code"], "AMBIGUOUS_NODE_BINDING")

        # Pinning nodelist resolves cleanly
        st_ok, b_ok = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "exp5", "command": "id", "nodelist": ["v100"]},
        )
        self.assertEqual(st_ok, 200, b_ok)
        self.assertEqual(b_ok["details"]["submittedAs"], "alice_v100")

    def test_admin_probe_uid_and_hub_status(self) -> None:
        # Use a REAL executable ssh shim invoked through real SshRunner.exec() (which returns a dict,
        # never a SimpleNamespace stub) so dict-access regressions can NEVER be masked again.
        shim_dir = self.root / "probe_ssh_bin"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_py = shim_dir / "_fake_id_ssh.py"
        shim_py.write_text(
            "import sys\n"
            "cmd = sys.argv[-1] if len(sys.argv) > 1 else ''\n"
            "if 'bob_kss' in cmd:\n"
            "    sys.stdout.write('2005\\n')\n"
            "    sys.exit(0)\n"
            "if 'ghost_user' in cmd:\n"
            "    sys.stderr.write(\"id: 'ghost_user': no such user\\n\")\n"
            "    sys.exit(1)\n"
            "sys.stderr.write('ssh: connect to host failed\\n')\n"
            "sys.exit(255)\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            shim_bin = shim_dir / "fake_ssh.cmd"
            shim_bin.write_text(f'@echo off\r\n"{sys.executable}" "{shim_py}" %*\r\n', encoding="utf-8")
        else:
            shim_bin = shim_dir / "fake_ssh"
            shim_bin.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{shim_py}" "$@"\n', encoding="utf-8")
            shim_bin.chmod(0o755)

        orig_bin = self.kernel.plugin_host.ssh_runner.binary
        self.kernel.plugin_host.ssh_runner.binary = str(shim_bin)
        self.addCleanup(lambda: setattr(self.kernel.plugin_host.ssh_runner, "binary", orig_bin))

        self.kernel.plugin_host.store.upsert_node(
            {
                "id": "kss",
                "name": "kss",
                "provider": "static-ssh",
                "ssh": {"host": "198.51.100.40", "user": "hubowner"},
            }
        )

        # Non-admin cannot probe
        headers_bob = self._headers("bob", groups="members")
        auth_bob = self.kernel.plugin_host.authenticate(headers_bob, remote_addr="127.0.0.1")
        with self.assertRaises(RouteError) as non_adm_err:
            self.kernel.router.dispatch(
                "POST",
                "/api/plugins/auth/bindings/probe-uid",
                headers=headers_bob,
                body={"nodeId": "kss", "serverUsername": "bob_kss"},
                user=auth_bob,
            )
        self.assertEqual(non_adm_err.exception.status, 403)

        # Admin probes existing remote user via real SshRunner.exec() dict return -> 200 uid=2005
        headers_adm = self._headers("admin_user", groups="admin")
        auth_adm = self.kernel.plugin_host.authenticate(headers_adm, remote_addr="127.0.0.1")
        handled, res = self.kernel.router.dispatch(
            "POST",
            "/api/plugins/auth/bindings/probe-uid",
            headers=headers_adm,
            body={"nodeId": "kss", "serverUsername": "bob_kss"},
            user=auth_adm,
        )
        self.assertTrue(handled)
        self.assertEqual(res["uid"], 2005)
        self.assertEqual(res["source"], "ssh")
        self.assertIn(res["hubStatus"], ("missing", "ok", "conflict", "unknown"))
        if res["hubStatus"] == "missing":
            self.assertIn("useradd -M -s /usr/sbin/nologin -u 2005 rexp_u2005", res["createCommand"])

        # Missing remote user (rc=1 + "no such user") -> 404 NODE_USER_NOT_FOUND
        with self.assertRaises(RouteError) as not_found_err:
            self.kernel.router.dispatch(
                "POST",
                "/api/plugins/auth/bindings/probe-uid",
                headers=headers_adm,
                body={"nodeId": "kss", "serverUsername": "ghost_user"},
                user=auth_adm,
            )
        self.assertEqual(not_found_err.exception.status, 404)
        self.assertEqual(not_found_err.exception.code, "NODE_USER_NOT_FOUND")

        # SSH transport error (rc=255) -> 503 PROBE_FAILED
        with self.assertRaises(RouteError) as ssh_err:
            self.kernel.router.dispatch(
                "POST",
                "/api/plugins/auth/bindings/probe-uid",
                headers=headers_adm,
                body={"nodeId": "kss", "serverUsername": "other_user"},
                user=auth_adm,
            )
        self.assertEqual(ssh_err.exception.status, 503)
        self.assertEqual(ssh_err.exception.code, "PROBE_FAILED")

        # build_snapshot() fallback when store only exposes build_snapshot() (no get_node())
        from rexp.hub.kernel.host import Router

        class _SnapshotOnlyStore:
            def __init__(self, inner) -> None:
                self._inner = inner

            def build_snapshot(self):
                return self._inner.build_snapshot()

        snap_router = Router()
        snap_ctx = SimpleNamespace(
            host=self.kernel.plugin_host,
            store=_SnapshotOnlyStore(self.kernel.plugin_host.store),
            ssh_runner=self.kernel.plugin_host.ssh_runner,
            get_hub_store=lambda: self.hub_store,
            get_plugin_config=lambda: {},
        )
        account_bindings_mod.AccountBindingsModulePlugin().register_routes(snap_router, snap_ctx)
        _, res_snap = snap_router.dispatch(
            "POST",
            "/api/plugins/auth/bindings/probe-uid",
            headers=headers_adm,
            body={"nodeId": "kss", "serverUsername": "bob_kss"},
            user=auth_adm,
        )
        self.assertEqual(res_snap["uid"], 2005)
        self.assertEqual(res_snap["source"], "ssh")

    def _call_with_groups(
        self,
        method: str,
        path: str,
        user: str,
        *,
        groups: str = "members",
        body: dict | None = None,
    ) -> tuple[int, dict]:
        from rexp.hub.kernel.host import RouteError

        headers = self._headers(user, groups=groups)
        auth_ctx = self.kernel.plugin_host.authenticate(headers, remote_addr="127.0.0.1")
        try:
            handled, payload = self.kernel.router.dispatch(
                method,
                path,
                headers=headers,
                body=body or {},
                user=auth_ctx,
            )
            self.assertTrue(handled)
            return 200, payload
        except RouteError as exc:
            return exc.status, {"ok": False, "error": exc.message, "errorDetail": {"code": exc.code}}

    def test_binding_uid_resolves_to_hub_placeholder_and_cancel_works(self) -> None:
        fake_pwd = _FakePwd({"hubowner": 1000, "rexp_u2102": 2102})
        self.hub_store.upsert_user_node_binding(
            username="alice",
            node_id="node-a",
            server_username="alice_remote",
            uid=2102,
        )
        with (
            mock.patch.object(jobs_mod, "pwd", fake_pwd),
            mock.patch.object(slurm_mod, "pwd", fake_pwd),
            mock.patch.object(jobs_mod, "resolve_local_os_user", return_value="hubowner"),
            mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="hubowner"),
        ):
            status, body = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {
                    "name": "exp-uid",
                    "command": "python run.py",
                    "nodelist": ["node-a"],
                    "workdir": "/home/alice_remote/proj",
                },
            )
            self.assertEqual(status, 200, body)
            self.assertEqual(body["details"]["submittedAs"], "rexp_u2102")
            sbatch_calls = [c for c in self.calls if "sbatch" in c]
            self.assertEqual(sbatch_calls[-1][:5], ["sudo", "-n", "-u", "rexp_u2102", "sbatch"])

            # Bob cannot cancel Alice's placeholder-submitted job
            bob_status, _ = self._call("POST", "/api/plugins/jobs/7788/cancel", "bob", {})
            self.assertEqual(bob_status, 403)

            # Alice can cancel her own job and scancel executes as rexp_u2102
            alice_status, alice_body = self._call("POST", "/api/plugins/jobs/7788/cancel", "alice", {})
            self.assertEqual(alice_status, 200, alice_body)
            scancel_calls = [c for c in self.calls if "scancel" in c]
            self.assertEqual(scancel_calls[-1], ["sudo", "-n", "-u", "rexp_u2102", "scancel", "7788"])

    def test_missing_hub_placeholder_returns_409(self) -> None:
        fake_pwd = _FakePwd({"hubowner": 1000})
        self.hub_store.upsert_user_node_binding(
            username="carol",
            node_id="node-a",
            server_username="carol_remote",
            uid=2199,
        )
        with (
            mock.patch.object(jobs_mod, "pwd", fake_pwd),
            mock.patch.object(jobs_mod, "resolve_local_os_user", return_value="hubowner"),
        ):
            status, body = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "carol",
                {"name": "exp-missing", "command": "id"},
            )
            self.assertEqual(status, 409, body)
            self.assertEqual(body["errorDetail"]["code"], "HUB_UID_PLACEHOLDER_MISSING")
            self.assertIn("sudo useradd -M -s /usr/sbin/nologin -u 2199 rexp_u2199", body["error"])

    def test_partition_scoped_binding_resolution_prevents_false_ambiguity(self) -> None:
        fake_pwd = _FakePwd({"hubowner": 1000, "rexp_u2102": 2102, "rexp_u3005": 3005})
        store = self.kernel.plugin_host.store
        store.upsert_node({"id": "node-a1", "name": "node-a1", "provider": "static-ssh", "zone": "zone-a"})
        store.upsert_node({"id": "node-a2", "name": "node-a2", "provider": "static-ssh", "zone": "zone-a"})
        store.upsert_node({"id": "node-c1", "name": "node-c1", "provider": "static-ssh", "zone": "zone-c"})

        # Uniform UID across zone-a (even with differing remote usernames) + distinct account on zone-c
        self.hub_store.upsert_user_node_binding(username="erin", node_id="node-a1", server_username="erin_a1", uid=2102)
        self.hub_store.upsert_user_node_binding(username="erin", node_id="node-a2", server_username="erin_a2", uid=2102)
        self.hub_store.upsert_user_node_binding(username="erin", node_id="node-c1", server_username="erin_c", uid=3005)

        with (
            mock.patch.object(jobs_mod, "pwd", fake_pwd),
            mock.patch.object(slurm_mod, "pwd", fake_pwd),
            mock.patch.object(jobs_mod, "resolve_local_os_user", return_value="hubowner"),
            mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="hubowner"),
        ):
            # Without nodelist or partition, cross-zone bindings are ambiguous
            st_ambig, b_ambig = self._call("POST", "/api/plugins/jobs/submit", "erin", {"name": "exp-a", "command": "id"})
            self.assertEqual(st_ambig, 400, b_ambig)
            self.assertEqual(b_ambig["errorDetail"]["code"], "AMBIGUOUS_NODE_BINDING")

            # Scoping to partition zone-a resolves cleanly to rexp_u2102
            st_za, b_za = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "erin",
                {"name": "exp-za", "command": "id", "partition": "zone-a"},
            )
            self.assertEqual(st_za, 200, b_za)
            self.assertEqual(b_za["details"]["submittedAs"], "rexp_u2102")
            sbatch_calls = [c for c in self.calls if "sbatch" in c]
            self.assertEqual(sbatch_calls[-1][:5], ["sudo", "-n", "-u", "rexp_u2102", "sbatch"])

            # Scoping to partition zone-c resolves cleanly to rexp_u3005
            st_zc, b_zc = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "erin",
                {"name": "exp-zc", "command": "id", "partition": "zone-c"},
            )
            self.assertEqual(st_zc, 200, b_zc)
            self.assertEqual(b_zc["details"]["submittedAs"], "rexp_u3005")

            # Unknown partition falls back cleanly for single-binding users (alice)
            st_fb, b_fb = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {"name": "exp-fb", "command": "id", "partition": "zone-unknown"},
            )
            self.assertEqual(st_fb, 200, b_fb)
            self.assertEqual(b_fb["details"]["submittedAs"], "alice_kss")

    def test_hub_owner_self_binding_ok_while_other_user_hub_uid_conflict_blocked(self) -> None:
        fake_pwd = _FakePwd({"root": 0, "slurm": 999, "hubowner": 1000, "rexp_u2102": 2102})
        self.hub_store.upsert_user_node_binding(
            username="hubowner",
            node_id="node-a",
            server_username="hubowner",
            uid=1000,
        )
        self.hub_store.upsert_user_node_binding(
            username="mallory",
            node_id="node-a",
            server_username="mallory_remote",
            uid=1000,
        )
        from rexp.hub.store import AccountBindingError

        # HubStore.upsert_user_node_binding MUST reject system UIDs < 1000 with 400 INVALID_UID
        with self.assertRaises(AccountBindingError) as low_uid_err:
            self.hub_store.upsert_user_node_binding(
                username="sysuser",
                node_id="node-a",
                server_username="sys_remote",
                uid=500,
            )
        self.assertEqual(low_uid_err.exception.status, 400)
        self.assertEqual(low_uid_err.exception.code, "INVALID_UID")

        # Seed legacy pre-hardening uid=500 row via SQLite to prove jobs.py defense-in-depth still blocks it
        self.hub_store._conn.execute(
            """
            INSERT INTO user_node_bindings(
                username, node_id, node_instance_id, uid, verified_at,
                server_username, auth_provider, linked_legacy_user, updated_at
            ) VALUES (?, ?, '', ?, '2026-01-01T00:00:00Z', ?, 'forward-auth', NULL, '2026-01-01T00:00:00Z')
            """,
            ("sysuser", "node-a", 500, "sys_remote"),
        )
        self.hub_store._conn.commit()

        with (
            mock.patch.object(account_bindings_mod, "pwd", fake_pwd),
            mock.patch.object(jobs_mod, "pwd", fake_pwd),
            mock.patch.object(slurm_mod, "pwd", fake_pwd),
            mock.patch.object(account_bindings_mod, "resolve_local_os_user", return_value="hubowner"),
            mock.patch.object(jobs_mod, "resolve_local_os_user", return_value="hubowner"),
            mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="hubowner"),
        ):
            # Direct _inspect_hub_uid unit assertions: require binding_is_admin=True for Hub owner self-binding
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(
                    1000, "hubowner", binding_username="hubowner", binding_is_admin=True
                )["hubStatus"],
                "ok",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(
                    1000, "hubowner", binding_username="hubowner", binding_is_admin=False
                )["hubStatus"],
                "conflict",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(1000, "hubowner", binding_username="hubowner")["hubStatus"],
                "conflict",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(1000, "mallory_remote", binding_username="mallory")["hubStatus"],
                "conflict",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(1000, "hubowner", binding_username="mallory")["hubStatus"],
                "conflict",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(1000, "mallory_remote")["hubStatus"],
                "conflict",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(
                    None, "hubowner", binding_username="hubowner", binding_is_admin=True
                )["hubStatus"],
                "ok",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(None, "hubowner", binding_username="hubowner")["hubStatus"],
                "conflict",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(None, "hubowner", binding_username="mallory")["hubStatus"],
                "conflict",
            )
            self.assertEqual(
                account_bindings_mod._inspect_hub_uid(999, "slurm", binding_username="mallory")["hubStatus"],
                "conflict",
            )
            # Even with binding_is_admin=True, protected Hub accounts (e.g. ubuntu) are NEVER ok
            with (
                mock.patch.object(account_bindings_mod, "pwd", _FakePwd({"ubuntu": 1000})),
                mock.patch.object(account_bindings_mod, "resolve_local_os_user", return_value="ubuntu"),
            ):
                self.assertEqual(
                    account_bindings_mod._inspect_hub_uid(
                        1000, "ubuntu", binding_username="ubuntu", binding_is_admin=True
                    )["hubStatus"],
                    "conflict",
                )
            # pwd=None branch: reject uid < 1000 and bool uid, only suggest placeholder for uid >= 1000
            with mock.patch.object(account_bindings_mod, "pwd", None):
                low_res = account_bindings_mod._inspect_hub_uid(500, "sys_remote")
                self.assertEqual(low_res["hubStatus"], "conflict")
                self.assertIsNone(low_res["createCommand"])
                bool_res = account_bindings_mod._inspect_hub_uid(True, "bool_remote")  # type: ignore[arg-type]
                self.assertEqual(bool_res["hubStatus"], "unknown")
                self.assertIsNone(bool_res["createCommand"])
                ok_res = account_bindings_mod._inspect_hub_uid(2102, "alice_remote")
                self.assertEqual(ok_res["hubStatus"], "unknown")
                self.assertIn("rexp_u2102", ok_res["createCommand"] or "")

            # Admin bindings listing reports hubStatus=ok for hubowner and hubStatus=conflict for mallory
            st_list, b_list = self._call_with_groups("GET", "/api/plugins/auth/bindings", "hubowner", groups="admin")
            self.assertEqual(st_list, 200, b_list)
            by_user = {item["username"]: item for item in b_list["bindings"]}
            self.assertEqual(by_user["hubowner"]["hubStatus"], "ok")
            self.assertEqual(by_user["hubowner"]["hubLocalUser"], "hubowner")
            self.assertEqual(by_user["mallory"]["hubStatus"], "conflict")
            self.assertEqual(by_user["mallory"]["hubLocalUser"], "hubowner")

            # Non-admin hubowner checking /bindings/me gets conflict (not ok)
            st_me, b_me = self._call("GET", "/api/plugins/auth/bindings/me", "hubowner")
            self.assertEqual(st_me, 200, b_me)
            self.assertEqual(b_me["bindings"][0]["hubStatus"], "conflict")

            # Hub owner (admin) submitting a job runs directly as hubowner without sudo
            st_own, b_own = self._call_with_groups(
                "POST",
                "/api/plugins/jobs/submit",
                "hubowner",
                groups="admin",
                body={"name": "owner-job", "command": "id"},
            )
            self.assertEqual(st_own, 200, b_own)
            sbatch_calls = [c for c in self.calls if "sbatch" in c]
            self.assertEqual(sbatch_calls[-1][0], "sbatch")

            # Non-admin user whose auth_user == current_os_user is REJECTED (403 FORBIDDEN_HUB_UID_CONFLICT)
            st_nonadm_self, b_nonadm_self = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "hubowner",
                {"name": "nonadm-owner", "command": "id"},
            )
            self.assertEqual(st_nonadm_self, 403, b_nonadm_self)
            self.assertEqual(b_nonadm_self["errorDetail"]["code"], "FORBIDDEN_HUB_UID_CONFLICT")

            # Non-admin hubowner also cannot cancel Hub owner's job
            st_nonadm_cancel, _ = self._call("POST", "/api/plugins/jobs/7788/cancel", "hubowner", {})
            self.assertEqual(st_nonadm_cancel, 403)

            # Non-admin user whose UID collides with Hub service user is blocked with 403 FORBIDDEN_HUB_UID_CONFLICT
            st_conflict, b_conflict = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "mallory",
                {"name": "hijack", "command": "id"},
            )
            self.assertEqual(st_conflict, 403, b_conflict)
            self.assertEqual(b_conflict["errorDetail"]["code"], "FORBIDDEN_HUB_UID_CONFLICT")

            # Non-admin user with colliding Hub UID also cannot cancel Hub owner's job
            st_cancel_hijack, _ = self._call("POST", "/api/plugins/jobs/7788/cancel", "mallory", {})
            self.assertEqual(st_cancel_hijack, 403)

            # Non-admin user with system UID (< 1000) is blocked with 403 FORBIDDEN_HUB_UID_CONFLICT
            st_sys, b_sys = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "sysuser",
                {"name": "sys-job", "command": "id"},
            )
            self.assertEqual(st_sys, 403, b_sys)
            self.assertEqual(b_sys["errorDetail"]["code"], "FORBIDDEN_HUB_UID_CONFLICT")

            # Even admin explicit_user cannot target protected/system accounts (slurm, ubuntu, or <1000)
            for bad_target in ("slurm", "ubuntu"):
                st_adm_bad, b_adm_bad = self._call_with_groups(
                    "POST",
                    "/api/plugins/jobs/submit",
                    "hubowner",
                    groups="admin",
                    body={"name": "adm-bad", "command": "id", "user": bad_target},
                )
                self.assertEqual(st_adm_bad, 403, b_adm_bad)
                self.assertEqual(b_adm_bad["errorDetail"]["code"], "FORBIDDEN_HUB_UID_CONFLICT")

            # Binding with uid=None targeting a protected user or <1000 local user is also blocked
            fake_pwd_ext = _FakePwd({"root": 0, "sysacct": 500, "hubowner": 1000, "ubuntu": 1001})
            self.hub_store.upsert_user_node_binding(
                username="nouid_sys",
                node_id="node-a",
                server_username="sysacct",
                uid=None,
            )
            with mock.patch.object(jobs_mod, "pwd", fake_pwd_ext):
                st_nouid_sys, b_nouid_sys = self._call(
                    "POST",
                    "/api/plugins/jobs/submit",
                    "nouid_sys",
                    {"name": "nouid-sys", "command": "id"},
                )
                self.assertEqual(st_nouid_sys, 403, b_nouid_sys)
                self.assertEqual(b_nouid_sys["errorDetail"]["code"], "FORBIDDEN_HUB_UID_CONFLICT")

    def test_known_partition_without_binding_fails_closed_unless_wildcard(self) -> None:
        store = self.kernel.plugin_host.store
        store.upsert_node({"id": "node-a1", "name": "node-a1", "provider": "static-ssh", "zone": "zone-a"})
        store.upsert_node({"id": "node-c1", "name": "node-c1", "provider": "static-ssh", "zone": "zone-c"})

        # alice only has binding on "kss" (not in zone-c) and NO wildcard binding -> fail closed 403!
        st_no, b_no = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "exp-zc-deny", "command": "id", "partition": "zone-c"},
        )
        self.assertEqual(st_no, 403, b_no)
        self.assertEqual(b_no["errorDetail"]["code"], "NO_NODE_BINDING")

        # Adding a wildcard binding allows known partition without explicit per-node binding
        with mock.patch.object(
            jobs_mod,
            "_list_caller_bindings",
            return_value=[
                {"node_id": "kss", "server_username": "alice_kss", "uid": None},
                {"node_id": "*", "server_username": "alice_wild", "uid": None},
            ],
        ):
            st_wc, b_wc = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {"name": "exp-zc-wild", "command": "id", "partition": "zone-c"},
            )
            self.assertEqual(st_wc, 200, b_wc)
            self.assertEqual(b_wc["details"]["submittedAs"], "alice_wild")

        # Unknown partition still falls back to all bindings for bob (who only has kss)
        st_unk, b_unk = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "bob",
            {"name": "exp-unk", "command": "id", "partition": "zone-nonexistent"},
        )
        self.assertEqual(st_unk, 200, b_unk)
        self.assertEqual(b_unk["details"]["submittedAs"], "bob_kss")

    def test_nodelist_camel_case_and_nodes_aliases_cannot_bypass_binding(self) -> None:
        # alice only has binding on "kss", NOT on "node-secret"
        for payload in (
            {"name": "alias1", "command": "id", "nodeList": ["node-secret"]},
            {"name": "alias2", "command": "id", "nodes": "node-secret"},
            {"name": "alias3", "command": "id", "nodelist": None, "nodeList": ["node-secret"]},
            {"name": "alias4", "command": "id", "nodelist": None, "nodeList": None, "nodes": ["node-secret"]},
        ):
            with self.subTest(payload=payload):
                st, body = self._call("POST", "/api/plugins/jobs/submit", "alice", payload)
                self.assertEqual(st, 403, body)
                self.assertEqual(body["errorDetail"]["code"], "NO_NODE_BINDING")

        # Valid bindings resolved cleanly via camelCase `nodeList` and `nodes` aliases
        self.hub_store.upsert_user_node_binding(username="alice", node_id="v100", server_username="alice_v100")
        st_nl, b_nl = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "alias-ok1", "command": "id", "nodeList": ["v100"]},
        )
        self.assertEqual(st_nl, 200, b_nl)
        self.assertEqual(b_nl["details"]["submittedAs"], "alice_v100")

        st_nodes, b_nodes = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "alias-ok2", "command": "id", "nodes": "v100"},
        )
        self.assertEqual(st_nodes, 200, b_nodes)
        self.assertEqual(b_nodes["details"]["submittedAs"], "alice_v100")

    def test_cancel_job_fail_closed_missing_identity_and_hub_uid_collision(self) -> None:
        fake_pwd = _FakePwd({"hubowner": 1000, "alice": 1500, "alice_kss": 2101, "bob_kss": 2102})
        slurm = self.kernel.plugin_host.get_active_scheduler()
        assert isinstance(slurm, SlurmSchedulerPlugin)

        with (
            mock.patch.object(jobs_mod, "pwd", fake_pwd),
            mock.patch.object(slurm_mod, "pwd", fake_pwd),
            mock.patch.object(jobs_mod, "resolve_local_os_user", return_value="hubowner"),
            mock.patch.object(slurm_mod, "resolve_local_os_user", return_value="hubowner"),
        ):
            # 1. Missing identity (no meta, no detail) must FAIL CLOSED with 403 (never invoke scancel!)
            self.calls.clear()
            st_missing, b_missing = self._call("POST", "/api/plugins/jobs/9901/cancel", "alice", {})
            self.assertEqual(st_missing, 403, b_missing)
            self.assertEqual([c for c in self.calls if "scancel" in c], [])

            # 2. Mismatched sources: meta says alice_kss, live detail has Hub service UID 1000 -> 403!
            self.kernel.plugin_host.store.save_job_meta("9902", user="alice_kss")
            with mock.patch.object(
                slurm,
                "get_job_detail",
                return_value={"jobId": "9902", "user": "alice_kss", "userId": 1000},
            ):
                st_hub_uid, b_hub_uid = self._call("POST", "/api/plugins/jobs/9902/cancel", "alice", {})
                self.assertEqual(st_hub_uid, 403, b_hub_uid)
                self.assertEqual([c for c in self.calls if "scancel" in c], [])

            # 3. Mismatched sources: meta says alice_kss, live detail says bob_kss -> 403!
            with mock.patch.object(
                slurm,
                "get_job_detail",
                return_value={"jobId": "9902", "user": "bob_kss", "userId": 2102},
            ):
                st_mismatch, b_mismatch = self._call("POST", "/api/plugins/jobs/9902/cancel", "alice", {})
                self.assertEqual(st_mismatch, 403, b_mismatch)
                self.assertEqual([c for c in self.calls if "scancel" in c], [])

            # 4. Unbound auth_user (`alice`) excluded when caller has explicit binding (`alice_kss`) -> 403!
            with mock.patch.object(
                slurm,
                "get_job_detail",
                return_value={"jobId": "9903", "user": "alice", "userId": 1500},
            ):
                st_unbound_auth, b_unbound_auth = self._call("POST", "/api/plugins/jobs/9903/cancel", "alice", {})
                self.assertEqual(st_unbound_auth, 403, b_unbound_auth)
                self.assertEqual([c for c in self.calls if "scancel" in c], [])

    def test_local_admin_under_forward_auth_is_not_bypassed(self) -> None:
        # Unbound forward-auth user literally named "local-admin" MUST NOT skip binding resolution
        st_no, b_no = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "local-admin",
            {"name": "la-unbound", "command": "id"},
        )
        self.assertEqual(st_no, 403, b_no)
        self.assertEqual(b_no["errorDetail"]["code"], "NO_NODE_BINDING")

        # Cannot spoof another user either
        st_spoof, b_spoof = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "local-admin",
            {"name": "la-spoof", "command": "id", "user": "alice_kss"},
        )
        self.assertEqual(st_spoof, 403, b_spoof)

        # Even admin with user="local-admin" is refused
        st_adm, b_adm = self._call_with_groups(
            "POST",
            "/api/plugins/jobs/submit",
            "local-admin",
            groups="admin",
            body={"name": "la-adm", "command": "id", "user": "local-admin"},
        )
        self.assertEqual(st_adm, 403, b_adm)
        self.assertEqual(b_adm["errorDetail"]["code"], "FORBIDDEN_HUB_UID_CONFLICT")

        # If forward-auth user "local-admin" has a legitimate binding, it submits via sudo as that bound user
        self.hub_store.upsert_user_node_binding(username="local-admin", node_id="kss", server_username="real_user")
        st_ok, b_ok = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "local-admin",
            {"name": "la-bound", "command": "id"},
        )
        self.assertEqual(st_ok, 200, b_ok)
        self.assertEqual(b_ok["details"]["submittedAs"], "real_user")
        sbatch_calls = [c for c in self.calls if "sbatch" in c]
        self.assertEqual(sbatch_calls[-1][:5], ["sudo", "-n", "-u", "real_user", "sbatch"])

    def test_cancel_fail_closed_when_submit_as_user_false_and_submit_allows_output_under_workdir(self) -> None:
        slurm = self.kernel.plugin_host.get_active_scheduler()
        assert isinstance(slurm, SlurmSchedulerPlugin)

        # 1. With submit_as_user=False under forward-auth, non-admin writer MUST NOT cancel a job
        #    whose ownership cannot be verified (missing job_meta AND missing live detail -> 403 FORBIDDEN).
        orig_submit_as_user = slurm.submit_as_user
        slurm.submit_as_user = False
        try:
            self.calls.clear()
            st_deny, b_deny = self._call("POST", "/api/plugins/jobs/8801/cancel", "alice", {})
            self.assertEqual(st_deny, 403, b_deny)
            self.assertEqual(b_deny["errorDetail"]["code"], "FORBIDDEN")
            self.assertEqual([c for c in self.calls if "scancel" in c], [])

            # Admin CAN still cancel unattributed job 8801
            st_adm, b_adm = self._call_with_groups(
                "POST", "/api/plugins/jobs/8801/cancel", "admin_user", groups="admin", body={}
            )
            self.assertEqual(st_adm, 200, b_adm)
            self.assertTrue(any("scancel" in c and "8801" in c for c in self.calls))
        finally:
            slurm.submit_as_user = orig_submit_as_user

        # 2. P0-1 Confused Deputy Slurm Log Sandbox & Cross-User report_job_progress Enforcement
        #    Tested with REAL SlurmSchedulerPlugin + REAL MockSlurmSchedulerPlugin (ZERO stub schedulers!).
        from rexp.hub.plugins.schedulers.slurm import MockSlurmSchedulerPlugin

        hub_db_path = Path(self.hub_store.db_path)
        hub_dir_posix = hub_db_path.parent.as_posix()
        plugins_yaml_posix = self.manifest.as_posix()
        hub_db_posix = hub_db_path.as_posix()

        # 2a. Non-admin writer submitting workdir="/home" or Hub dir + explicit outputPath/errorPath
        #     targeting plugins.yaml / hub.db / /root/.bash_history MUST be rejected with 400 FORBIDDEN_LOG_PATH!
        attack_cases = [
            ("/home", "/home/hubowner/.rexp-hub/plugins.yaml"),
            ("/home/hubowner", "/home/hubowner/.rexp-hub/plugins.yaml"),
            ("/home/hubowner/.rexp-hub", "/home/hubowner/.rexp-hub/hub.db"),
            ("/root", "/root/.bash_history"),
            ("/data/rexp-alice-project", "/data/rexp-alice-project/secret.txt"),
            ("/home", plugins_yaml_posix),
            ("/home", hub_db_posix),
        ]
        for bad_wd, bad_out in attack_cases:
            st_atk, b_atk = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {
                    "name": "confused-deputy",
                    "command": "echo hi",
                    "workdir": bad_wd,
                    "outputPath": bad_out,
                },
            )
            self.assertEqual(st_atk, 400, f"workdir={bad_wd} outputPath={bad_out} -> {st_atk} {b_atk}")
            self.assertIn(b_atk["errorDetail"]["code"], ("FORBIDDEN_LOG_PATH", "INVALID_JOB_SPEC"))

            st_err_atk, b_err_atk = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {
                    "name": "confused-deputy-err",
                    "command": "echo hi",
                    "workdir": bad_wd,
                    "errorPath": bad_out,
                },
            )
            self.assertEqual(st_err_atk, 400, f"workdir={bad_wd} errorPath={bad_out} -> {st_err_atk} {b_err_atk}")
            self.assertIn(b_err_atk["errorDetail"]["code"], ("FORBIDDEN_LOG_PATH", "INVALID_JOB_SPEC"))

        # 2b. Direct SlurmSchedulerPlugin & MockSlurmSchedulerPlugin MUST reject explicit output_path under workdir
        #     when not inside admin-configured allowed_log_roots!
        for sched_inst in (slurm, MockSlurmSchedulerPlugin()):
            spec_bad = SubmitJobSpec.from_dict(
                {
                    "name": "direct-sched-check",
                    "command": "echo hi",
                    "workdir": "/data/rexp-alice-project",
                    "outputPath": "/data/rexp-alice-project/train.out",
                }
            )
            with self.assertRaises(ValueError):
                sched_inst.submit_job(spec_bad)

        # 2c. Unsafe workdir (/home, /root, Hub home) with NO explicit outputPath falls back to /tmp
        #     instead of writing logs into /home or Hub home!
        self.calls.clear()
        st_fb_home, b_fb_home = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "unsafe-wd-home", "command": "echo hi", "workdir": "/home"},
        )
        self.assertEqual(st_fb_home, 200, b_fb_home)
        self.assertTrue(
            str(b_fb_home["details"]["stdout"]).startswith("/tmp/rexp-slurm-"),
            f"Expected /tmp fallback for unsafe workdir=/home, got {b_fb_home['details']['stdout']!r}",
        )

        # Safe user workdir (/home/alice_remote/proj) with submit_as_user=True uses auto-generated log in workdir
        st_safe_wd, b_safe_wd = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "alice",
            {"name": "safe-wd-proj", "command": "echo hi", "workdir": "/home/alice_remote/proj"},
        )
        self.assertEqual(st_safe_wd, 200, b_safe_wd)
        self.assertEqual(
            b_safe_wd["details"]["stdout"],
            f"/home/alice_remote/proj/rexp-slurm-{b_safe_wd['jobId']}.out",
        )

        # 2d. GET /api/plugins/jobs/:id/logs blocks confused-deputy reads even if DB metadata has unsafe paths!
        store = self.kernel.plugin_host.store
        store.save_job_meta("8910", user="alice_kss", workdir=self.root.as_posix(), stdout=plugins_yaml_posix)
        st_log_cfg, b_log_cfg = self._call("GET", "/api/plugins/jobs/8910/logs", "alice")
        self.assertEqual(st_log_cfg, 403, b_log_cfg)
        self.assertEqual(b_log_cfg["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")

        store.save_job_meta("8911", user="alice_kss", workdir=hub_dir_posix, stdout=hub_db_posix)
        st_log_db, b_log_db = self._call("GET", "/api/plugins/jobs/8911/logs", "alice")
        self.assertEqual(st_log_db, 403, b_log_db)
        self.assertEqual(b_log_db["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")

        store.save_job_meta("8912", user="alice_kss", workdir="/root", stdout="/root/.bash_history")
        st_log_root, b_log_root = self._call("GET", "/api/plugins/jobs/8912/logs", "alice")
        self.assertEqual(st_log_root, 403, b_log_root)
        self.assertEqual(b_log_root["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")

        # Safe user workdir on disk OUTSIDE `/tmp` (since `/tmp` is an allowed log root on Linux!):
        # arbitrary filename is BLOCKED (403 FORBIDDEN_LOG_PATH), while exact auto-generated
        # `rexp-slurm-<jobId>.out` is readable by owner alice & admin, and BLOCKED (403 FORBIDDEN) for bob!
        ext_tmp_base = "/var/tmp" if (os.name == "posix" and os.path.isdir("/var/tmp") and os.access("/var/tmp", os.W_OK)) else None
        ext_td = tempfile.TemporaryDirectory(dir=ext_tmp_base, prefix="rexp-alice-wd-")
        self.addCleanup(ext_td.cleanup)
        alice_wd = Path(ext_td.name) / "alice_safe_wd"
        alice_wd.mkdir(parents=True, exist_ok=True)
        (alice_wd / "secret.txt").write_text("ALICE_PRIVATE_SECRET\n", encoding="utf-8")
        (alice_wd / "rexp-slurm-8913.out").write_text("ALICE_AUTO_LOG_LINE\n", encoding="utf-8")

        store.save_job_meta(
            "8914",
            user="alice_kss",
            workdir=alice_wd.as_posix(),
            stdout=(alice_wd / "secret.txt").as_posix(),
        )
        st_log_arb, b_log_arb = self._call("GET", "/api/plugins/jobs/8914/logs", "alice")
        self.assertEqual(st_log_arb, 403, b_log_arb)
        self.assertEqual(b_log_arb["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")

        store.save_job_meta(
            "8913",
            user="alice_kss",
            workdir=alice_wd.as_posix(),
            stdout=(alice_wd / "rexp-slurm-8913.out").as_posix(),
        )
        st_log_alice, b_log_alice = self._call("GET", "/api/plugins/jobs/8913/logs", "alice")
        self.assertEqual(st_log_alice, 200, b_log_alice)
        self.assertIn("ALICE_AUTO_LOG_LINE", b_log_alice["content"])

        st_log_bob, b_log_bob = self._call("GET", "/api/plugins/jobs/8913/logs", "bob")
        self.assertEqual(st_log_bob, 403, b_log_bob)
        self.assertEqual(b_log_bob["errorDetail"]["code"], "FORBIDDEN")

        st_log_adm, b_log_adm = self._call_with_groups("GET", "/api/plugins/jobs/8913/logs", "admin_user", groups="admin")
        self.assertEqual(st_log_adm, 200, b_log_adm)
        self.assertIn("ALICE_AUTO_LOG_LINE", b_log_adm["content"])

        # 2e. Admin-configured extraLogRoots continues allowing explicit POSIX outputPath + real local log read
        extra_dir = self.root / "admin_extra_logs"
        extra_dir.mkdir(parents=True, exist_ok=True)
        extra_local_out = (extra_dir / "train.out").as_posix()
        (extra_dir / "train.out").write_text("ADMIN_EXTRA_ROOT_OK\n", encoding="utf-8")
        orig_extra_roots = list(slurm.extra_log_roots)
        slurm.extra_log_roots = ["/data/admin-shared-logs", extra_dir.as_posix()]
        try:
            st_ex_sub, b_ex_sub = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {
                    "name": "extra-root-job",
                    "command": "echo hi",
                    "outputPath": "/data/admin-shared-logs/train.out",
                },
            )
            self.assertEqual(st_ex_sub, 200, b_ex_sub)
            self.assertEqual(b_ex_sub["details"]["stdout"], "/data/admin-shared-logs/train.out")

            store.save_job_meta("8919", user="alice_kss", stdout=extra_local_out)
            st_ex_log, b_ex_log = self._call("GET", "/api/plugins/jobs/8919/logs", "alice")
            self.assertEqual(st_ex_log, 200, b_ex_log)
            self.assertIn("ADMIN_EXTRA_ROOT_OK", b_ex_log["content"])
        finally:
            slurm.extra_log_roots = orig_extra_roots

        # 2f. Cross-user report_job_progress MUST enforce ownership (bob -> 403, alice -> 200, admin -> 200)
        store.save_job_meta("8920", user="alice_kss")
        st_rep_bob, b_rep_bob = self._call(
            "POST",
            "/api/plugins/jobs/8920/report",
            "bob",
            {"progress": 50, "stage": "hijack"},
        )
        self.assertEqual(st_rep_bob, 403, b_rep_bob)
        self.assertEqual(b_rep_bob["errorDetail"]["code"], "FORBIDDEN")

        # Missing ownership metadata on report_job_progress also fails closed 403 for non-admin
        st_rep_unk, b_rep_unk = self._call(
            "POST",
            "/api/plugins/jobs/8921/report",
            "bob",
            {"progress": 10},
        )
        self.assertEqual(st_rep_unk, 403, b_rep_unk)
        self.assertEqual(b_rep_unk["errorDetail"]["code"], "FORBIDDEN")

        st_rep_alice, b_rep_alice = self._call(
            "POST",
            "/api/plugins/jobs/8920/report",
            "alice",
            {"progress": 75, "stage": "epoch-3"},
        )
        self.assertEqual(st_rep_alice, 200, b_rep_alice)
        self.assertEqual(b_rep_alice["data"]["progress"], 75.0)

        st_rep_adm, b_rep_adm = self._call_with_groups(
            "POST",
            "/api/plugins/jobs/8921/report",
            "admin_user",
            groups="admin",
            body={"progress": 100, "stage": "done"},
        )
        self.assertEqual(st_rep_adm, 200, b_rep_adm)

        # 2g. Linux CI `/tmp` Hub-dir defense-in-depth regression:
        #     EVEN when sched.log_dir == "/tmp" AND Hub dir + plugins.yaml live under `/tmp`,
        #     targeting plugins.yaml or hub.db as outputPath MUST STILL return 400 FORBIDDEN_LOG_PATH!
        orig_log_dir = slurm.log_dir
        orig_cfg_path = self.kernel.registry.config_path
        orig_hub_db_path = self.hub_store.db_path
        try:
            slurm.log_dir = "/tmp"
            self.kernel.registry.config_path = Path("/tmp/rexp-ci-hub-sim/plugins.yaml")
            self.hub_store.db_path = Path("/tmp/rexp-ci-hub-sim/hub/hub.db")
            for tmp_hub_target in (
                "/tmp/rexp-ci-hub-sim/plugins.yaml",
                "/tmp/rexp-ci-hub-sim/hub/hub.db",
                "/tmp/rexp-ci-hub-sim/hub/job-stages/stages.db",
            ):
                st_tmp_hub, b_tmp_hub = self._call(
                    "POST",
                    "/api/plugins/jobs/submit",
                    "alice",
                    {
                        "name": "tmp-hub-escape",
                        "command": "echo hi",
                        "workdir": "/home",
                        "outputPath": tmp_hub_target,
                    },
                )
                self.assertEqual(st_tmp_hub, 400, f"target={tmp_hub_target} -> {st_tmp_hub} {b_tmp_hub}")
                self.assertEqual(b_tmp_hub["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")
        finally:
            slurm.log_dir = orig_log_dir
            self.kernel.registry.config_path = orig_cfg_path
            self.hub_store.db_path = orig_hub_db_path

        # 2h. SubmitJobSpec staging validation (mutually exclusive stageId/inlineFiles, forbidden on interactive)
        fake_sha = "a" * 64
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict(
                {
                    "name": "both-stage",
                    "command": "python run.py",
                    "stageId": fake_sha,
                    "inlineFiles": [{"path": "run.py", "content": "print(1)"}],
                }
            )
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict(
                {
                    "name": "inter-stage",
                    "jobKind": "interactive",
                    "inlineFiles": [{"path": "run.py", "content": "print(1)"}],
                }
            )
        spec_ok = SubmitJobSpec.from_dict(
            {
                "name": "inline-ok",
                "command": "python run.py",
                "stageTargetDir": "/tmp/rexp-stage-test",
                "inlineFiles": [{"path": "run.py", "content": "print('SECRET_SHOULD_NOT_APPEAR')"}],
            }
        )
        d_spec = spec_ok.to_dict()
        self.assertEqual(d_spec["inlineFileCount"], 1)
        self.assertEqual(d_spec["stageTargetDir"], "/tmp/rexp-stage-test")
        self.assertNotIn("inlineFiles", d_spec)
        self.assertNotIn("SECRET_SHOULD_NOT_APPEAR", json.dumps(d_spec))

    def test_p1_5_p1_6_p1_9_p1_10_p2_15_jobs_security_hardening(self) -> None:
        slurm = self.kernel.plugin_host.get_active_scheduler()
        assert isinstance(slurm, SlurmSchedulerPlugin)
        store = self.kernel.plugin_host.store

        # ------------------------------------------------------------------
        # 1. P1-9: Uniform job log ownership check across /tmp, extraLogRoots, and workdir!
        # ------------------------------------------------------------------
        extra_log_dir = self.root / "p19_logs"
        extra_log_dir.mkdir(parents=True, exist_ok=True)
        alice_log = extra_log_dir / "rexp-slurm-8930.out"
        alice_log.write_text("ALICE_PRIVATE_TMP_LOG\n", encoding="utf-8")
        orig_extra = list(slurm.extra_log_roots)
        slurm.extra_log_roots = [extra_log_dir.as_posix()]
        try:
            store.save_job_meta("8930", user="alice_kss", stdout=alice_log.as_posix())
            # Owner alice -> 200
            st_a, b_a = self._call("GET", "/api/plugins/jobs/8930/logs", "alice")
            self.assertEqual(st_a, 200, b_a)
            self.assertIn("ALICE_PRIVATE_TMP_LOG", b_a["content"])
            # Other writer bob -> 403 FORBIDDEN (even though log is inside allowed root!)
            st_b, b_b = self._call("GET", "/api/plugins/jobs/8930/logs", "bob")
            self.assertEqual(st_b, 403, b_b)
            self.assertEqual(b_b["errorDetail"]["code"], "FORBIDDEN")
            # Viewer charlie -> 403 FORBIDDEN
            st_v, b_v = self._call_with_groups("GET", "/api/plugins/jobs/8930/logs", "viewer_u", groups="viewers")
            self.assertEqual(st_v, 403, b_v)
            self.assertEqual(b_v["errorDetail"]["code"], "FORBIDDEN")
            # Admin -> 200
            st_adm, b_adm = self._call_with_groups("GET", "/api/plugins/jobs/8930/logs", "admin_user", groups="admin")
            self.assertEqual(st_adm, 200, b_adm)
            self.assertIn("ALICE_PRIVATE_TMP_LOG", b_adm["content"])
        finally:
            slurm.extra_log_roots = orig_extra

        # ------------------------------------------------------------------
        # 2. P1-10: Dynamic runtime stageDir + telemetry.db + Colab workdir protected even under /tmp!
        # ------------------------------------------------------------------
        custom_stage_dir = "/tmp/rexp-custom-stage-p110"
        custom_colab_dir = "/tmp/rexp-custom-colab-p110"
        orig_log_dir = slurm.log_dir
        orig_tel_db = getattr(store, "sqlite_path", None)
        self.kernel.registry.set_plugin_config("modules", "jobs", {"stageDir": custom_stage_dir}, persist=False)
        self.kernel.registry.set_plugin_config("modules", "colab", {"workDir": custom_colab_dir}, persist=False)
        try:
            slurm.log_dir = "/tmp"
            store.sqlite_path = Path("/tmp/rexp-custom-tel-p110/telemetry.db")
            for forbidden_target in (
                f"{custom_stage_dir}/.stage_hmac_key",
                f"{custom_stage_dir}/stages.db",
                "/tmp/rexp-custom-tel-p110/telemetry.db",
                f"{custom_colab_dir}/session.py",
            ):
                st_sub, b_sub = self._call(
                    "POST",
                    "/api/plugins/jobs/submit",
                    "alice",
                    {"name": "p110-atk", "command": "echo hi", "outputPath": forbidden_target},
                )
                self.assertEqual(st_sub, 400, f"submit target={forbidden_target} -> {st_sub} {b_sub}")
                self.assertEqual(b_sub["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")

                store.save_job_meta("8940", user="alice_kss", stdout=forbidden_target)
                st_rd, b_rd = self._call("GET", "/api/plugins/jobs/8940/logs", "alice")
                self.assertEqual(st_rd, 403, f"log read target={forbidden_target} -> {st_rd} {b_rd}")
                self.assertEqual(b_rd["errorDetail"]["code"], "FORBIDDEN_LOG_PATH")
        finally:
            slurm.log_dir = orig_log_dir
            store.sqlite_path = orig_tel_db
            self.kernel.registry.set_plugin_config("modules", "jobs", {"stageDir": ""}, persist=False)
            self.kernel.registry.set_plugin_config("modules", "colab", {"workDir": ""}, persist=False)

        # ------------------------------------------------------------------
        # 3. P1-5: Multi-owner stage deduplication & 404 (no 403 oracle!) for non-owners over HTTP routes!
        # ------------------------------------------------------------------
        st_a1, b_a1 = self._call(
            "POST",
            "/api/plugins/jobs/stage",
            "alice",
            {"label": "alice-private", "files": [{"path": "run.py", "content": "print('shared-p15')\n"}]},
        )
        self.assertEqual(st_a1, 200, b_a1)
        sid = b_a1["stageId"]
        self.assertEqual(b_a1["createdBy"], "alice")

        # Bob uploads identical files -> deduplicated=True, createdBy='bob', label='bob-private'
        st_b1, b_b1 = self._call(
            "POST",
            "/api/plugins/jobs/stage",
            "bob",
            {"label": "bob-private", "files": [{"path": "run.py", "content": "print('shared-p15')\n"}]},
        )
        self.assertEqual(st_b1, 200, b_b1)
        self.assertTrue(b_b1["deduplicated"])
        self.assertEqual(b_b1["stageId"], sid)
        self.assertEqual(b_b1["createdBy"], "bob")
        self.assertEqual(b_b1["label"], "bob-private")

        # Non-owner charlie gets 404 STAGE_NOT_FOUND (NEVER 403 existence oracle!) on GET, DELETE, and submit!
        st_c_get, b_c_get = self._call("GET", f"/api/plugins/jobs/stages/{sid}", "charlie")
        self.assertEqual(st_c_get, 404, b_c_get)
        self.assertEqual(b_c_get["errorDetail"]["code"], "STAGE_NOT_FOUND")

        st_c_del, b_c_del = self._call("DELETE", f"/api/plugins/jobs/stages/{sid}", "charlie")
        self.assertEqual(st_c_del, 404, b_c_del)
        self.assertEqual(b_c_del["errorDetail"]["code"], "STAGE_NOT_FOUND")

        self.hub_store.upsert_user_node_binding(username="charlie", node_id="kss", server_username="charlie_kss")
        st_c_sub, b_c_sub = self._call(
            "POST",
            "/api/plugins/jobs/submit",
            "charlie",
            {"name": "steal-stage", "command": "python run.py", "stageId": sid},
        )
        self.assertEqual(st_c_sub, 404, b_c_sub)
        self.assertEqual(b_c_sub["errorDetail"]["code"], "STAGE_NOT_FOUND")

        # Alice deletes her ownership -> Bob STILL sees & can access the stage!
        st_a_del, b_a_del = self._call("DELETE", f"/api/plugins/jobs/stages/{sid}", "alice")
        self.assertEqual(st_a_del, 200, b_a_del)
        st_a_gone, _ = self._call("GET", f"/api/plugins/jobs/stages/{sid}", "alice")
        self.assertEqual(st_a_gone, 404)
        st_b_still, b_b_still = self._call("GET", f"/api/plugins/jobs/stages/{sid}", "bob")
        self.assertEqual(st_b_still, 200, b_b_still)
        self.assertEqual(b_b_still["stage"]["createdBy"], "bob")

        # ------------------------------------------------------------------
        # 4. P1-6: Partition/nodelist-aware stage candidate URLs (no 127.0.0.1 leak on non-cloud!)
        # ------------------------------------------------------------------
        self.kernel.registry.set_plugin_config(
            "modules",
            "jobs",
            {"stageBaseUrl": "https://hub.example.org:8800"},
            persist=False,
        )
        self.kernel.registry.set_plugin_config(
            "modules",
            "cloud",
            {"slurmCloud": {"enabled": True, "partition": "zone-cloud", "hubStageForwardPort": 16800, "hubLocalPort": 0}},
            persist=False,
        )
        try:
            non_cloud_urls = jobs_mod._resolve_stage_candidate_urls(self.kernel, partition="zone-a")
            self.assertEqual(non_cloud_urls, ["https://hub.example.org:8800"])
            self.assertFalse(any("127.0.0.1" in u for u in non_cloud_urls))

            cloud_urls = jobs_mod._resolve_stage_candidate_urls(self.kernel, partition="zone-cloud")
            self.assertEqual(cloud_urls[0], "http://127.0.0.1:16800")
            self.assertIn("https://hub.example.org:8800", cloud_urls)

            # Without stageBaseUrl and without bound runtime_port: non-cloud MUST NOT emit hardcoded 127.0.0.1:8765!
            self.kernel.registry.set_plugin_config("modules", "jobs", {"stageBaseUrl": ""}, persist=False)
            unconfigured_urls = jobs_mod._resolve_stage_candidate_urls(self.kernel, partition="zone-a")
            self.assertFalse(any("127.0.0.1:8765" in u for u in unconfigured_urls))
        finally:
            self.kernel.registry.set_plugin_config("modules", "jobs", {"stageBaseUrl": ""}, persist=False)
            self.kernel.registry.set_plugin_config("modules", "cloud", {"slurmCloud": {"enabled": False}}, persist=False)

        # ------------------------------------------------------------------
        # 5. P2-15: submitAsUser=False ignores untrusted body["user"] from non-admin
        #    AND allows caller to report/read logs on their own job running under Hub OS account!
        # ------------------------------------------------------------------
        orig_submit_as_user = slurm.submit_as_user
        slurm.submit_as_user = False
        fake_pwd = _FakePwd({"hubowner": 1000, "alice": 1500, "alice_kss": 2101, "bob": 1501, "bob_kss": 2102})
        orig_get_detail = slurm.get_job_detail
        orig_jobs_pwd = jobs_mod.pwd
        orig_slurm_pwd = slurm_mod.pwd
        orig_jobs_os_user = jobs_mod.resolve_local_os_user
        orig_slurm_os_user = slurm_mod.resolve_local_os_user
        try:
            jobs_mod.pwd = fake_pwd  # type: ignore[assignment]
            slurm_mod.pwd = fake_pwd  # type: ignore[assignment]
            jobs_mod.resolve_local_os_user = lambda: "hubowner"
            slurm_mod.resolve_local_os_user = lambda: "hubowner"

            # Alice passes untrusted `user: "bob"` -> MUST be ignored!
            st_p215, b_p215 = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {"name": "p215-job", "command": "echo ok", "user": "bob"},
            )
            self.assertEqual(st_p215, 200, b_p215)
            jid_p215 = str(b_p215["jobId"])
            saved_meta = store.get_job_meta(jid_p215)
            self.assertIsNotNone(saved_meta)
            assert saved_meta is not None
            self.assertNotEqual(saved_meta.get("user"), "bob")
            self.assertIn(saved_meta.get("user"), ("alice", "alice_kss"))

            # Live Slurm squeue reports the job running under Hub service OS user `hubowner` (uid 1000)
            slurm.get_job_detail = lambda _jid: {
                "jobId": jid_p215,
                "user": "hubowner",
                "userId": 1000,
                "state": "running",
            }
            # Alice CAN report progress on her own running job!
            st_r_a, b_r_a = self._call(
                "POST",
                f"/api/plugins/jobs/{jid_p215}/report",
                "alice",
                {"progress": 42, "stage": "train"},
            )
            self.assertEqual(st_r_a, 200, b_r_a)
            self.assertEqual(b_r_a["data"]["progress"], 42.0)

            # Bob CANNOT report progress on Alice's job!
            st_r_b, b_r_b = self._call(
                "POST",
                f"/api/plugins/jobs/{jid_p215}/report",
                "bob",
                {"progress": 99, "stage": "hijack"},
            )
            self.assertEqual(st_r_b, 403, b_r_b)
            self.assertEqual(b_r_b["errorDetail"]["code"], "FORBIDDEN")
        finally:
            jobs_mod.pwd = orig_jobs_pwd
            slurm_mod.pwd = orig_slurm_pwd
            jobs_mod.resolve_local_os_user = orig_jobs_os_user
            slurm_mod.resolve_local_os_user = orig_slurm_os_user
            slurm.get_job_detail = orig_get_detail
            slurm.submit_as_user = orig_submit_as_user

    def test_p0_4_empty_nodelist_cannot_bypass_candidate_nodes_binding_and_p1_1_patch_binding(self) -> None:
        slurm = self.kernel.plugin_host.get_active_scheduler()
        assert isinstance(slurm, SlurmSchedulerPlugin)
        store = self.kernel.store
        hub_store = self.hub_store
        store.upsert_node({"id": "node-a", "slurmNode": "node-a", "provider": "static-ssh", "zone": "zone-a", "partitions": ["zone-a"]})
        store.upsert_node({"id": "node-a2", "slurmNode": "node-a2", "provider": "static-ssh", "zone": "zone-a", "partitions": ["zone-a"]})
        store.upsert_node({"id": "node-b", "slurmNode": "node-b", "provider": "static-ssh", "zone": "zone-a", "partitions": ["zone-a"]})
        store.upsert_node({"id": "node-flagship", "slurmNode": "node-flagship", "provider": "static-ssh", "zone": "zone-a", "partitions": ["zone-a"]})
        store.upsert_node({"id": "node-unbound-z", "slurmNode": "node-unbound-z", "provider": "static-ssh", "zone": "zone-z", "partitions": ["zone-z"]})

        # Alice is bound on node-a (uid 2102), node-a2 (same uid 2102), node-b (DIFFERENT uid 2103),
        # and has NO binding on node-flagship or zone-z!
        hub_store.upsert_user_node_binding("alice", "node-a", "remote_alice", uid=2102)
        hub_store.upsert_user_node_binding("alice", "node-a2", "remote_alice2", uid=2102)
        hub_store.upsert_user_node_binding("alice", "node-b", "other_alice", uid=2103)

        fake_pwd = _FakePwd({"hubowner": 1000, "rexp_u2102": 2102, "rexp_u2103": 2103})
        from rexp.hub.kernel import ownership as ownership_mod

        orig_own_pwd = ownership_mod.pwd
        orig_jobs_pwd = jobs_mod.pwd
        orig_slurm_pwd = slurm_mod.pwd
        orig_jobs_os = jobs_mod.resolve_local_os_user
        orig_slurm_os = slurm_mod.resolve_local_os_user
        orig_get_detail = slurm.get_job_detail
        orig_list_nodes = slurm.list_nodes
        try:
            ownership_mod.pwd = fake_pwd  # type: ignore[assignment]
            jobs_mod.pwd = fake_pwd  # type: ignore[assignment]
            slurm_mod.pwd = fake_pwd  # type: ignore[assignment]
            jobs_mod.resolve_local_os_user = lambda: "hubowner"
            slurm_mod.resolve_local_os_user = lambda: "hubowner"
            slurm.list_nodes = lambda: [
                {"name": "node-a", "partitions": ["zone-a"], "state": ["IDLE"]},
                {"name": "node-a2", "partitions": ["zone-a"], "state": ["IDLE"]},
                {"name": "node-b", "partitions": ["zone-a"], "state": ["IDLE"]},
                {"name": "node-flagship", "partitions": ["zone-a"], "state": ["IDLE"]},
                {"name": "node-unbound-z", "partitions": ["zone-z"], "state": ["IDLE"]},
            ]

            # 1. P0-4: `{"nodelist": [], "candidate_nodes": ["node-flagship"]}` MUST NOT bypass node binding!
            st_bypass, b_bypass = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {
                    "name": "bypass-attempt",
                    "command": "echo hi",
                    "nodelist": [],
                    "candidate_nodes": ["node-flagship"],
                },
            )
            self.assertEqual(st_bypass, 403, b_bypass)
            self.assertEqual(b_bypass["errorDetail"]["code"], "NO_NODE_BINDING")

            # 2. Submit valid job on node-a (resolves to rexp_u2102)
            st_ok, b_ok = self._call(
                "POST",
                "/api/plugins/jobs/submit",
                "alice",
                {"name": "bound-job", "command": "echo ok", "nodelist": ["node-a"]},
            )
            self.assertEqual(st_ok, 200, b_ok)
            jid = str(b_ok["jobId"])

            # Live Slurm reports the pending job under remote_alice (userId=2102)
            slurm.get_job_detail = lambda _jid: {
                "jobId": jid,
                "user": "remote_alice",
                "userId": 2102,
                "state": "queued",
                "slurmStates": ["PENDING"],
                "partition": "zone-a",
                "requiredNodes": "node-a",
                "excludedNodes": "",
                "startTime": None,
            }

            # 3. P1-1: PATCH to unbound node-flagship -> 403 NO_NODE_BINDING
            st_unb, b_unb = self._call("PATCH", f"/api/plugins/jobs/{jid}", "alice", {"nodelist": ["node-flagship"]})
            self.assertEqual(st_unb, 403, b_unb)
            self.assertEqual(b_unb["errorDetail"]["code"], "NO_NODE_BINDING")

            # 4. P1-1: PATCH to node-b (DIFFERENT UID 2103 vs original 2102) -> 403 NO_NODE_BINDING
            st_diff, b_diff = self._call("PATCH", f"/api/plugins/jobs/{jid}", "alice", {"nodelist": ["node-b"]})
            self.assertEqual(st_diff, 403, b_diff)
            self.assertEqual(b_diff["errorDetail"]["code"], "NO_NODE_BINDING")

            # 5. P1-1: PATCH to unbound partition zone-z -> 403 NO_NODE_BINDING
            st_part, b_part = self._call("PATCH", f"/api/plugins/jobs/{jid}", "alice", {"partition": "zone-z"})
            self.assertEqual(st_part, 403, b_part)
            self.assertEqual(b_part["errorDetail"]["code"], "NO_NODE_BINDING")

            # 6. P1-1: PATCH to node-a2 (matching UID 2102) succeeds AND runs sudo -u rexp_u2102 scontrol update!
            self.calls.clear()
            st_match, b_match = self._call("PATCH", f"/api/plugins/jobs/{jid}", "alice", {"nodelist": ["node-a2"]})
            self.assertEqual(st_match, 200, b_match)
            upd_calls = [c for c in self.calls if "scontrol" in c and "update" in c]
            self.assertTrue(upd_calls, f"Expected scontrol update call, got {self.calls}")
            self.assertEqual(upd_calls[-1][:4], [slurm.sudo_bin, "-n", "-u", "rexp_u2102"])
        finally:
            ownership_mod.pwd = orig_own_pwd
            jobs_mod.pwd = orig_jobs_pwd
            slurm_mod.pwd = orig_slurm_pwd
            jobs_mod.resolve_local_os_user = orig_jobs_os
            slurm_mod.resolve_local_os_user = orig_slurm_os
            slurm.get_job_detail = orig_get_detail
            slurm.list_nodes = orig_list_nodes


if __name__ == "__main__":
    unittest.main()
