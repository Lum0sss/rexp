"""Unit and kernel-level tests for Slurm multi-user submission via `user_node_bindings` and `sudo -n -u`."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.plugins.schedulers.slurm import SlurmSchedulerPlugin, SubmitJobSpec
from rexp.hub.store import HubStore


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
            with self.assertRaises(ValueError):
                sched.submit_job(SubmitJobSpec.from_dict({"name": "bad", "command": "id", "user": "root"}))
            with self.assertRaises(ValueError):
                sched.submit_job(SubmitJobSpec.from_dict({"name": "bad2", "command": "id", "user": "alice;rm"}))

    def test_submit_as_user_disabled_preserves_legacy_argv(self) -> None:
        calls: list[list[str]] = []

        def runner(argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="99\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(runner=runner, log_dir=tmp, submit_as_user=False)
            sched.submit_job(SubmitJobSpec.from_dict({"name": "legacy", "command": "id", "user": "alice_linux"}))
            self.assertEqual(calls[0][0], "sbatch")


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
        from types import SimpleNamespace

        self.kernel.plugin_host.store.upsert_node(
            {
                "id": "kss",
                "name": "kss",
                "provider": "static-ssh",
                "ssh": {"host": "kss", "user": "arc"},
            }
        )
        orig_exec = self.kernel.plugin_host.ssh_runner.exec
        self.kernel.plugin_host.ssh_runner.exec = (  # type: ignore[method-assign]
            lambda _cfg, _cmd, timeout_s=10.0: SimpleNamespace(returncode=0, exit_code=0, stdout="2005\n", stderr="")
        )
        self.addCleanup(lambda: setattr(self.kernel.plugin_host.ssh_runner, "exec", orig_exec))

        # Non-admin cannot probe
        headers_bob = self._headers("bob", groups="members")
        auth_bob = self.kernel.plugin_host.authenticate(headers_bob, remote_addr="127.0.0.1")
        with self.assertRaises(Exception):
            self.kernel.router.dispatch(
                "POST",
                "/api/plugins/auth/bindings/probe-uid",
                headers=headers_bob,
                body={"nodeId": "kss", "serverUsername": "bob_kss"},
                user=auth_bob,
            )

        # Admin can probe and gets hubStatus + createCommand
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


if __name__ == "__main__":
    unittest.main()
