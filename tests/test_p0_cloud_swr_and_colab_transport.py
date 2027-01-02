"""Track 3 tests: Cloud SWR Cache & TOCTOU Guard, CloudSlurmManager Rollback/UUID/Transport,
First-Class Google Colab Slurm Integration, ColabScheduler Lease Safety & P1-17/P2-2/P2-3 fixes.
"""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock

import yaml

from rexp.hub.kernel.contracts import AuthContext
from rexp.hub.kernel.host import RouteError, Router
from rexp.hub.plugins.modules.cloud import CloudModulePlugin
from rexp.hub.plugins.modules.colab import ColabModulePlugin, ColabScheduler
from rexp.hub.plugins.providers.autodl import AutoDLProvider
from rexp.hub.plugins.providers.colab import ColabProvider
from rexp.hub.plugins.providers.mornai import MornAIProvider
from rexp.hub.plugins.providers.scnet import SCNetProvider
from rexp.hub.slurm_cloud import (
    CloudSlurmManager,
    CommandResult,
    DirectTcpTransport,
    JumpHostTransport,
    ProxyCommandTransport,
    build_preempt_container_bundle,
    build_slurm_to_local_gpu_map,
    is_provider_snapshot_unhealthy,
    parse_remote_gpu_devices,
    parse_remote_gpu_uuid_map,
    render_container_preempt_yaml,
    render_proxy_wrapper_script,
    render_remote_preempt_bootstrap_script,
    render_ssh_config_block,
    write_proxy_wrapper_script,
)


def _viewer_user() -> AuthContext:
    return AuthContext(user_id="alice", name="alice", role="viewer", strategy="test")


def _admin_user() -> AuthContext:
    return AuthContext(user_id="admin", name="admin", role="admin", strategy="test")


class _IdleScheduler:
    def is_available(self) -> bool:
        return True

    def list_jobs(self) -> list[dict]:
        return []

    def list_nodes(self) -> list[dict]:
        return []


class _BusyScheduler:
    def __init__(self, node_name: str) -> None:
        self._node_name = node_name

    def is_available(self) -> bool:
        return True

    def list_jobs(self) -> list[dict]:
        return [{"jobId": "999", "state": "running", "nodes": self._node_name}]

    def list_nodes(self) -> list[dict]:
        return [{"name": self._node_name, "state": "allocated"}]


class _FakeTunnelHandle:
    def __init__(self, argv: list[str], pid: int = 44001) -> None:
        self.argv = list(argv)
        self.pid = pid
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def _make_fake_colab_cli(tmp_dir: Path) -> Path:
    cli = tmp_dir / "fake_colab_cli.py"
    cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == 'sessions':\n"
        "    print(json.dumps([{'name': 'sess-1', 'status': 'running', 'gpu': 'T4'}]))\n"
        "    sys.exit(0)\n"
        "if args and args[0] == 'stop':\n"
        "    print('stopped')\n"
        "    sys.exit(0)\n"
        "if args and args[0] == 'ssh':\n"
        "    print('ok')\n"
        "    sys.exit(0)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    if os.name != "nt":
        cli.chmod(0o755)
    return cli


def _make_preempt_artifacts(root: Path) -> tuple[Path, Path, Path]:
    cc = root / "cuda-checkpoint"
    cc.write_bytes(b"\x7fELF-fake-cc")
    gl = root / "librexp_gpu_gate.so"
    gl.write_bytes(b"\x7fELF-fake-gate")
    hooks = root / "hooks"
    hooks.mkdir(parents=True, exist_ok=True)
    for name in ("prolog.sh", "epilog.sh", "task_prolog.sh"):
        (hooks / name).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return cc, gl, hooks


def _build_slurm_manager(
    root: Path,
    *,
    cmd_runner=None,
    tcp_prober=None,
    port_prober=None,
    tunnel_starter=None,
    hub_ctx=None,
    plugin_host=None,
    scheduler=None,
    port_range=(16818, 16830),
    enable_preemption: bool = False,
) -> tuple[CloudSlurmManager, dict]:
    slurm_conf = root / "slurm.conf"
    gres_conf = root / "gres.conf"
    slurm_key = root / "slurm.key"
    ssh_cfg = root / "ssh_config"
    slurm_conf.write_text("ClusterName=rexp\n", encoding="utf-8")
    gres_conf.write_text("", encoding="utf-8")
    slurm_key.write_bytes(b"0123456789abcdef" * 4)

    cc, gl, hooks = _make_preempt_artifacts(root)
    calls: dict = {"cmd": [], "tcp": [], "tunnels": []}

    def _default_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
        calls["cmd"].append((list(argv), input_text))
        joined = " ".join(str(x) for x in argv)
        if "/usr/sbin/slurmd -C" in joined:
            return CommandResult(
                returncode=0,
                stdout=(
                    "NodeName=remote CPUs=8 Boards=1 SocketsPerBoard=1 CoresPerSocket=4 "
                    "ThreadsPerCore=2 RealMemory=32000\n"
                    "---REXP-GPU-DEVS---\n/dev/nvidia0\n"
                ),
            )
        if "test -x /usr/sbin/slurmd" in joined or "command -v slurmd" in joined:
            return CommandResult(returncode=0, stdout="INSTALLED\n")
        return CommandResult(returncode=0, stdout="REXP_PREEMPT_READY=1\n")

    def _default_tcp(host: str, port: int, timeout_s: float = 3.0) -> bool:
        calls["tcp"].append((host, port))
        return False

    def _default_tunnel(argv: list[str]) -> _FakeTunnelHandle:
        h = _FakeTunnelHandle(argv, pid=44100 + len(calls["tunnels"]))
        calls["tunnels"].append(h)
        return h

    mgr = CloudSlurmManager(
        db_path=str(root / "cloud_slurm.db"),
        enabled=True,
        controller_host="ctrl-01",
        controller_ip="127.0.0.1",
        slurm_conf_path=slurm_conf,
        gres_conf_path=gres_conf,
        slurm_key_path=slurm_key,
        ssh_config_path=ssh_cfg,
        port_range=port_range,
        enable_preemption=enable_preemption,
        preempt_cuda_checkpoint_path=cc,
        preempt_gate_lib_path=gl,
        preempt_hooks_dir=hooks,
        cmd_runner=cmd_runner or _default_runner,
        tcp_prober=tcp_prober or _default_tcp,
        port_prober=port_prober or (lambda _ip, _p: True),
        tunnel_starter=tunnel_starter or _default_tunnel,
        tunnel_ready_prober=lambda _h, _p, _t: True,
        hub_ctx=hub_ctx,
        plugin_host=plugin_host,
        scheduler=scheduler or _IdleScheduler(),
    )
    return mgr, calls


class TestP0ColabFirstClassAndTransport(unittest.TestCase):
    def test_proxy_command_transport_wrapper_ssh_config_and_skip_tcp_prober(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transport = ProxyCommandTransport(
                proxy_argv=("/usr/local/bin/colab", "ssh", "--proxy-mode", "-s", "sess-1"),
                env={
                    "HTTP_PROXY": "http://alice:supersecret@proxy.example:8080",
                    "HTTPS_PROXY": "http://alice:supersecret@proxy.example:8080",
                    "XDG_CONFIG_HOME": str(root / "colab-acct-1"),
                },
                hostname="colab-session",
                port=22,
                user="root",
            )
            wrapper = write_proxy_wrapper_script(
                "cloud-colab-default-sess-1",
                transport,
                wrapper_dir=root / "rexp-proxy",
            )
            self.assertTrue(wrapper.is_file())
            script_txt = wrapper.read_text(encoding="utf-8")
            self.assertIn("#!/bin/sh\n", script_txt)
            self.assertIn("export HTTP_PROXY=http://alice:supersecret@proxy.example:8080", script_txt)
            self.assertIn("export XDG_CONFIG_HOME=", script_txt)
            self.assertIn("exec /usr/local/bin/colab ssh --proxy-mode -s sess-1", script_txt)
            if os.name != "nt":
                mode = stat.S_IMODE(wrapper.stat().st_mode)
                self.assertEqual(mode & 0o077, 0, "Wrapper must have zero group/world permissions")
                self.assertNotEqual(mode & 0o100, 0, "Wrapper must be owner-executable")

            stanza = render_ssh_config_block(
                node_name="cloud-colab-default-sess-1",
                transport=transport,
                proxy_wrapper_path=wrapper,
            )
            self.assertIn("Host cloud-colab-default-sess-1", stanza)
            self.assertIn("HostName colab-session", stanza)
            self.assertIn("ProxyCommand ", stanza)
            self.assertIn(wrapper.name, stanza)
            # Secrets & XDG_CONFIG_HOME MUST NEVER appear in ssh_config!
            self.assertNotIn("supersecret", stanza)
            self.assertNotIn("HTTP_PROXY", stanza)
            self.assertNotIn("XDG_CONFIG_HOME", stanza)
            self.assertNotIn("ProxyJump", stanza)

            # DirectTcpTransport & JumpHostTransport render cleanly
            direct_blk = render_ssh_config_block(
                node_name="cloud-autodl-a1",
                transport=DirectTcpTransport(host="203.0.113.10", port=22022, user="root"),
            )
            self.assertIn("HostName 203.0.113.10", direct_blk)
            self.assertNotIn("ProxyJump", direct_blk)

            jump_blk = render_ssh_config_block(
                node_name="cloud-autodl-a2",
                transport=JumpHostTransport(host="203.0.113.11", port=22022, user="root", jump_host="relay-box"),
            )
            self.assertIn("ProxyJump relay-box", jump_blk)

            # End-to-end attach with provider="colab" + ProxyCommandTransport SKIPS _tcp_prober!
            tcp_probed: list[tuple[str, int]] = []
            mgr, _calls = _build_slurm_manager(
                root,
                tcp_prober=lambda h, p, t=3.0: tcp_probed.append((h, p)) or False,
            )
            try:
                res = mgr.attach(
                    provider="colab",
                    instance_id="default:sess-1",
                    gpu_name="Tesla T4",
                    gpu_count=1,
                    transport=transport,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(tcp_probed, [], "ProxyCommandTransport MUST skip _tcp_prober")
                node_name = res["attachment"]["nodeName"]
                expected_wrapper = mgr.ssh_config_path.parent / "rexp-proxy" / f"{node_name}.sh"
                self.assertTrue(expected_wrapper.is_file())
                ssh_cfg_txt = mgr.ssh_config_path.read_text(encoding="utf-8")
                self.assertIn("HostName colab-session", ssh_cfg_txt)
                self.assertIn("ProxyCommand ", ssh_cfg_txt)
                self.assertNotIn("supersecret", ssh_cfg_txt)

                # Detach removes wrapper script & ssh config block cleanly
                det = mgr.detach("colab", "default:sess-1", force=True)
                self.assertTrue(det["ok"])
                self.assertFalse(expected_wrapper.exists())

                # Adopt also accepts provider="colab" cleanly
                adopted = mgr.adopt(
                    provider="colab",
                    instance_id="default:sess-2",
                    node_name="cloud-colab-adopted",
                    local_port=16820,
                    ssh_host="colab-session",
                    gpu_type="t4",
                    gpu_count=1,
                    preemption_enabled=True,
                )
                self.assertTrue(adopted["ok"])
                self.assertEqual(adopted["attachment"]["provider"], "colab")
                self.assertTrue(adopted["attachment"]["preemptionEnabled"])
            finally:
                mgr.stop()

    def test_capability_driven_provider_discovery_custom_provider(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            class _CustomSlurmProvider:
                id = "customgpu"
                capabilities = {"listInstances": True, "slurmAttachable": True}

                def is_configured(self) -> bool:
                    return True

                def provider_status(self) -> dict:
                    return {"id": self.id, "configured": True, "capabilities": dict(self.capabilities)}

                def list_instances(self) -> dict:
                    return {
                        "configured": True,
                        "instances": [
                            {
                                "id": "cg-1",
                                "provider": self.id,
                                "status": "running",
                                "gpuCount": 1,
                                "ssh": {"host": "203.0.113.55", "port": 22, "user": "root"},
                            }
                        ],
                    }

            custom_prov = _CustomSlurmProvider()
            fake_host = type(
                "_FakeHost",
                (),
                {"providers": {"customgpu": {"plugin": custom_prov, "enabled": True}}},
            )()

            class _FakeCtx:
                host = fake_host

                def get_provider(self, pid: str):
                    return custom_prov if pid == "customgpu" else None

                def get_plugin_config(self) -> dict:
                    return {}

            mgr, _calls = _build_slurm_manager(root, hub_ctx=_FakeCtx(), plugin_host=fake_host)
            try:
                res = mgr.attach(
                    provider="customgpu",
                    instance_id="cg-1",
                    ssh_host="203.0.113.55",
                    ssh_port=22,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["attachment"]["provider"], "customgpu")
                with self.assertRaises(ValueError):
                    mgr.attach(
                        provider="not-a-provider",
                        instance_id="x1",
                        ssh_host="203.0.113.55",
                    )
            finally:
                mgr.stop()

            mod = CloudModulePlugin(provider_budget_s=1.0)
            try:
                router = Router()
                mod.register_routes(router, _FakeCtx())
                ok, payload = router.dispatch("GET", "/api/plugins/cloud/providers", user=_viewer_user())
                self.assertTrue(ok)
                pids = [p["id"] for p in payload["providers"]]
                self.assertIn("customgpu", pids)
                self.assertIn("colab", pids)
            finally:
                mod.stop()

    def test_enroot_fstab_and_task_prolog_container_in_preempt_bundle_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cc, gl, hooks = _make_preempt_artifacts(root)
            yaml_text = render_container_preempt_yaml(node_name="cloud-test-enroot", gpu_count=1)
            bundle = build_preempt_container_bundle(
                cuda_checkpoint_path=cc,
                gate_lib_path=gl,
                hooks_dir=hooks,
                preempt_yaml_text=yaml_text,
            )
            with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tf:
                members = {m.name: m for m in tf.getmembers()}
                self.assertIn("lib/task_prolog_container.sh", members)
                self.assertEqual(members["lib/task_prolog_container.sh"].mode, 0o755)
                self.assertIn("etc/50-rexp-task-prolog.fstab", members)
                self.assertEqual(members["etc/50-rexp-task-prolog.fstab"].mode, 0o644)
                fstab_text = tf.extractfile(members["etc/50-rexp-task-prolog.fstab"]).read().decode("utf-8")
                self.assertIn("/usr/local/lib/rexp/task_prolog_container.sh", fstab_text)
                self.assertIn("/usr/local/lib/rexp/task_prolog.sh", fstab_text)

            script = render_remote_preempt_bootstrap_script(
                bundle_b64=base64.b64encode(bundle).decode("ascii")
            )
            self.assertIn("task_prolog_container", script)
            self.assertIn("/etc/enroot/mounts.d/50-rexp-task-prolog.fstab", script)

    def test_colab_oauth_token_env_scoping_and_proxy_redaction_vs_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = _make_fake_colab_cli(root)
            acct_cfg = root / "acct_isolated"
            acct_cfg.mkdir()
            prov = ColabProvider(
                binary=str(cli),
                accounts={
                    "default": {"proxyUrl": "http://u:mysecret@proxy.example:8080"},
                    "withdir": {"configDir": str(acct_cfg), "proxyUrl": "http://u:mysecret@proxy.example:8080"},
                    "secondary": {},
                },
                default_account="default",
            )
            with mock.patch.dict(os.environ, {"COLAB_OAUTH_TOKEN": "tok-env-only"}, clear=False):
                # Default account with NO configDir/oauthConfig inherits env token fallback
                self.assertTrue(prov.is_configured(account="default"))
                self.assertEqual(prov.build_env(account="default").get("COLAB_OAUTH_TOKEN"), "tok-env-only")

                # Account with explicit configDir MUST NOT inherit COLAB_OAUTH_TOKEN fallback
                self.assertFalse(prov.is_configured(account="withdir"))
                self.assertNotIn("COLAB_OAUTH_TOKEN", prov.build_env(account="withdir"))

                # Non-default account without configDir MUST NOT inherit COLAB_OAUTH_TOKEN fallback
                self.assertFalse(prov.is_configured(account="secondary"))
                self.assertNotIn("COLAB_OAUTH_TOKEN", prov.build_env(account="secondary"))

            # ssh_proxy_command(for_display=True) MUST redact credentials; wrapper keeps real creds inside file
            display_cmd = prov.ssh_proxy_command("sess-1", account="default", for_display=True)
            self.assertNotIn("mysecret", display_cmd)
            self.assertIn("http://proxy.example:8080", display_cmd)

            wrapper = prov.write_ssh_proxy_wrapper("default:sess-1", root / "wrap.sh")
            wrapper_txt = wrapper.read_text(encoding="utf-8")
            self.assertIn("http://u:mysecret@proxy.example:8080", wrapper_txt)
            self.assertIn("exec ", wrapper_txt)
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(wrapper.stat().st_mode) & 0o077, 0)

    def test_colab_scheduler_slurm_attached_lease_protects_from_idle_reaper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = _make_fake_colab_cli(root)
            cfg_dir = root / "cfg"
            cfg_dir.mkdir()
            (cfg_dir / "token.json").write_text('{"access_token":"ok"}', encoding="utf-8")
            prov = ColabProvider(binary=str(cli), config_dir=cfg_dir)

            stop_calls: list[tuple[str, str | None]] = []
            prov.stop_session = lambda name, *, account=None: (stop_calls.append((name, account)) or {"ok": True})  # type: ignore[method-assign]

            sched = ColabScheduler(
                prov,
                db_path=root / "colab.db",
                default_idle_timeout_s=1.0,
                auto_start=False,
            )
            try:
                sched.register_pooled_session("sess-slurm", account="default", gpu="T4", idle_timeout_s=1.0)
                sched.register_pooled_session("sess-idle", account="default", gpu="T4", idle_timeout_s=1.0)

                # Mark sess-slurm as slurm_attached
                leased = sched.mark_session_slurm_attached("sess-slurm", account="default")
                self.assertEqual(leased["status"], "slurm_attached")

                # Reap far in the future: sess-idle is reaped, sess-slurm is PROTECTED!
                far_future = int(time.time() * 1000) + 600_000
                reaped = sched.reap_idle_sessions(now_ms=far_future)
                self.assertEqual(reaped, ["sess-idle"])
                self.assertEqual(stop_calls, [("sess-idle", "default")])

                # Release lease -> transitions back to ready, then later reap can stop it
                released = sched.release_session_slurm_attached("sess-slurm", account="default")
                self.assertIsNotNone(released)
                self.assertEqual(released["status"], "ready")
                reaped2 = sched.reap_idle_sessions(now_ms=far_future + 600_000)
                self.assertEqual(reaped2, ["sess-slurm"])
            finally:
                sched.close()

            # Defense-in-depth: even if DB status is still 'ready', CloudSlurmManager active attachment blocks reaping!
            stop_calls.clear()
            mgr, _ = _build_slurm_manager(root, scheduler=_BusyScheduler("cloud-colab-default-sess-guard"))
            try:
                mgr.adopt(
                    provider="colab",
                    instance_id="default:sess-guard",
                    node_name="cloud-colab-default-sess-guard",
                    local_port=16821,
                    ssh_host="colab-session",
                    gpu_type="t4",
                    gpu_count=1,
                )
                sched2 = ColabScheduler(
                    prov,
                    db_path=root / "colab2.db",
                    default_idle_timeout_s=1.0,
                    auto_start=False,
                    slurm_manager_getter=lambda: mgr,
                )
                try:
                    sched2.register_pooled_session("sess-guard", account="default", gpu="T4", idle_timeout_s=1.0)
                    reaped_guard = sched2.reap_idle_sessions(now_ms=int(time.time() * 1000) + 600_000)
                    self.assertEqual(reaped_guard, [])
                    self.assertEqual(stop_calls, [])
                finally:
                    sched2.close()
            finally:
                mgr.stop()


class TestP1CloudSwrCacheToctouAndProviders(unittest.TestCase):
    def test_generation_tagged_singleflight_prevents_reload_repoisoning(self) -> None:
        release_gen0 = threading.Event()
        entered_gen0 = threading.Event()
        call_num = 0

        class _SlowReloadProv:
            id = "autodl"
            capabilities = {"listInstances": True, "slurmAttachable": True}

            def is_configured(self) -> bool:
                return True

            def list_instances(self) -> dict:
                nonlocal call_num
                call_num += 1
                if call_num == 1:
                    entered_gen0.set()
                    release_gen0.wait(timeout=3.0)
                    return {"configured": True, "instances": [{"id": "old-cred-inst", "provider": "autodl", "status": "running"}]}
                return {"configured": True, "instances": [{"id": "new-cred-inst", "provider": "autodl", "status": "running"}]}

        prov = _SlowReloadProv()

        class _Ctx:
            def get_provider(self, pid: str):
                return prov if pid == "autodl" else None

            def get_plugin_config(self) -> dict:
                return {}

        plugin = CloudModulePlugin(provider_budget_s=0.1, fresh_ttl_s=5.0)
        try:
            # Start gen-0 fetch (times out while still running in background)
            _insts, states, _ = plugin._fetch_all_cloud_instances(_Ctx(), provider_ids=("autodl",))
            self.assertTrue(states["autodl"].get("stale"))
            self.assertTrue(entered_gen0.wait(timeout=2.0))

            # reload_manifest() bumps generation & clears cache while gen-0 is STILL in-flight!
            plugin.reload_manifest(None)
            self.assertEqual(plugin._provider_cache, {})

            # Let gen-0 complete -> its _on_done callback MUST NOT re-poison _provider_cache!
            release_gen0.set()
            time.sleep(0.15)
            with plugin._fetch_lock:
                self.assertNotIn("autodl", plugin._provider_cache, "Stale gen-0 future re-poisoned cache after reload_manifest!")

            # Subsequent fetch gets new-cred-inst cleanly
            insts2, states2, _ = plugin._fetch_all_cloud_instances(_Ctx(), provider_ids=("autodl",))
            self.assertEqual([i["id"] for i in insts2], ["new-cred-inst"])
            self.assertIn("snapshotStartedAtMs", states2["autodl"])
        finally:
            release_gen0.set()
            plugin.stop()

    def test_true_swr_fast_path_fresh_hit_and_single_background_refresh(self) -> None:
        calls = 0
        release_bg = threading.Event()
        bg_started = threading.Event()
        block_next = {"flag": False}

        class _CountingProv:
            id = "autodl"
            capabilities = {"listInstances": True, "slurmAttachable": True}

            def is_configured(self) -> bool:
                return True

            def list_instances(self) -> dict:
                nonlocal calls
                calls += 1
                if block_next["flag"]:
                    bg_started.set()
                    release_bg.wait(timeout=3.0)
                return {
                    "configured": True,
                    "instances": [{"id": f"ad-v{calls}", "provider": "autodl", "status": "running"}],
                }

        prov = _CountingProv()

        class _Ctx:
            def get_provider(self, pid: str):
                return prov if pid == "autodl" else None

            def get_plugin_config(self) -> dict:
                return {}

        plugin = CloudModulePlugin(provider_budget_s=1.0, fresh_ttl_s=5.0, max_stale_s=60.0)
        router = Router()
        plugin.register_routes(router, _Ctx())
        try:
            # 1. Cold UI poll -> fetches upstream once (ad-v1)
            ok1, r1 = router.dispatch("GET", "/api/plugins/cloud/instances", query={"provider": "autodl"}, user=_viewer_user())
            self.assertTrue(ok1)
            self.assertEqual(calls, 1)
            self.assertEqual([i["id"] for i in r1["instances"]], ["ad-v1"])

            # 2. Warm UI poll within fresh_ttl_s -> returns sub-millisecond with 0 upstream calls!
            t0 = time.monotonic()
            ok2, r2 = router.dispatch("GET", "/api/plugins/cloud/instances", query={"provider": "autodl"}, user=_viewer_user())
            elapsed = time.monotonic() - t0
            self.assertTrue(ok2)
            self.assertLess(elapsed, 0.1)
            self.assertEqual(calls, 1, "Fresh SWR hit must not hit upstream")
            self.assertTrue(r2["providers"]["autodl"].get("cached"))
            self.assertFalse(r2["providers"]["autodl"].get("stale"))

            # 3. Age cache past fresh_ttl_s (still <= max_stale_s): returns stale IMMEDIATELY & triggers <= 1 bg refresh!
            block_next["flag"] = True
            with plugin._fetch_lock:
                plugin._provider_cache["autodl"]["ts"] = time.monotonic() - 10.0

            ok3, r3 = router.dispatch("GET", "/api/plugins/cloud/instances", query={"provider": "autodl"}, user=_viewer_user())
            ok4, r4 = router.dispatch("GET", "/api/plugins/cloud/instances", query={"provider": "autodl"}, user=_viewer_user())
            self.assertTrue(ok3 and ok4)
            self.assertTrue(bg_started.wait(timeout=2.0))
            self.assertEqual(calls, 2, "Concurrent stale polls must trigger at most ONE background refresh")
            self.assertEqual([i["id"] for i in r3["instances"]], ["ad-v1"])
            self.assertTrue(r3["providers"]["autodl"].get("stale"))
            self.assertTrue(r3["providers"]["autodl"].get("revalidating"))

            # Release background refresh -> next poll serves fresh ad-v2
            release_bg.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with plugin._fetch_lock:
                    if "autodl" not in plugin._inflight_futs:
                        break
                time.sleep(0.02)
            ok5, r5 = router.dispatch("GET", "/api/plugins/cloud/instances", query={"provider": "autodl"}, user=_viewer_user())
            self.assertTrue(ok5)
            self.assertEqual([i["id"] for i in r5["instances"]], ["ad-v2"])
        finally:
            release_bg.set()
            plugin.stop()

    def test_snapshot_started_at_ms_toctou_guard_in_reconcile_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr, _ = _build_slurm_manager(root)
            try:
                res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-toctou-1",
                    ssh_host="203.0.113.20",
                    ssh_port=22,
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                att_ms = int(res["attachment"]["attachedAtMs"])

                # Simulate reconciler joining a single-flight future whose REAL upstream fetch
                # started BEFORE attach (att_ms - 5000), even though reconcile_once() was invoked AFTER attach (att_ms + 5000)!
                rec = mgr.reconcile_once(
                    [],
                    provider_states={
                        "autodl": {
                            "configured": True,
                            "enabled": True,
                            "snapshotStartedAtMs": att_ms - 5000,
                        }
                    },
                    fetch_started_ms=att_ms + 5000,
                )
                self.assertEqual(rec["detached"], [], "TOCTOU guard MUST compare against real snapshotStartedAtMs!")
                self.assertEqual(mgr.get_attachment("autodl", "inst-toctou-1")["status"], "attached")

                # Now snapshotStartedAtMs is AFTER attach -> legitimate detach proceeds
                rec2 = mgr.reconcile_once(
                    [],
                    provider_states={
                        "autodl": {
                            "configured": True,
                            "enabled": True,
                            "snapshotStartedAtMs": att_ms + 5000,
                        }
                    },
                    fetch_started_ms=att_ms + 6000,
                )
                self.assertEqual(len(rec2["detached"]), 1)
            finally:
                mgr.stop()

    def test_cloud_read_routes_require_authenticated(self) -> None:
        class _DummyProv:
            id = "autodl"
            capabilities = {"listInstances": True, "slurmAttachable": True}

            def is_configured(self) -> bool:
                return True

            def provider_status(self) -> dict:
                return {"id": self.id, "configured": True}

            def list_instances(self) -> dict:
                return {"configured": True, "instances": []}

            def get_wallet(self) -> dict:
                return {"configured": True, "balance": 12.5}

            def list_bills(self, **_kw) -> dict:
                return {"configured": True, "bills": []}

            def get_ssh_info(self, instance_id: str) -> dict:
                return {"configured": True, "instanceId": instance_id, "ssh": {"host": "203.0.113.1", "port": 22}}

        prov = _DummyProv()

        class _Ctx:
            def get_provider(self, pid: str):
                return prov if pid == "autodl" else None

            def get_plugin_config(self) -> dict:
                return {}

        plugin = CloudModulePlugin(provider_budget_s=1.0)
        router = Router()
        plugin.register_routes(router, _Ctx())
        read_paths = (
            "/api/plugins/cloud/providers",
            "/api/plugins/cloud/instances",
            "/api/plugins/cloud/autodl/wallet",
            "/api/plugins/cloud/autodl/bills",
            "/api/plugins/cloud/autodl/instances/inst-1/ssh",
        )
        try:
            for path in read_paths:
                with self.assertRaises(RouteError) as cm:
                    router.dispatch("GET", path, user=None)
                self.assertEqual(cm.exception.status, 401, f"{path} must reject unauthenticated requests")

                ok, payload = router.dispatch("GET", path, user=_viewer_user())
                self.assertTrue(ok)
                self.assertIsInstance(payload, dict)
        finally:
            plugin.stop()

    def test_autodl_parallel_tiers_under_shared_budget_and_scnet_reused_pool(self) -> None:
        # 1. AutoDL Standard & Pro queried IN PARALLEL under shared total_budget_s
        def _fake_autodl_http(url: str, *, method: str, headers: dict, body, timeout_s: float) -> dict:
            time.sleep(0.2)
            if "/pro/list" in url:
                return {
                    "code": "Success",
                    "data": {
                        "list": [{"instance_uuid": "pro-1", "status": "initializing", "gpu_count": "N/A"}],
                        "max_page": "N/A",
                    },
                }
            return {
                "code": "Success",
                "data": {
                    "list": [
                        {
                            "uuid": "std-1",
                            "status": "ImagePulling",
                            "req_gpu_amount": "N/A",
                            "payg_price": "",
                        }
                    ],
                    "max_page": "",
                },
            }

        ad = AutoDLProvider(web_token="wt", dev_token="dt", http_client=_fake_autodl_http)
        try:
            t0 = time.monotonic()
            res = ad.list_instances(total_budget_s=2.0)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.38, f"Expected parallel Standard+Pro fetch (<0.38s), took {elapsed:.3f}s")
            by_id = {i["id"]: i for i in res["instances"]}
            self.assertEqual(set(by_id.keys()), {"std-1", "pro-1"})
            self.assertEqual(by_id["std-1"]["gpuCount"], 0)
            self.assertEqual(by_id["std-1"]["hourlyPrice"], 0.0)
            self.assertEqual(by_id["std-1"]["status"], "pulling")
            self.assertEqual(by_id["pro-1"]["gpuCount"], 0)
            self.assertEqual(by_id["pro-1"]["status"], "initializing")
        finally:
            ad.stop()
            self.assertIsNone(ad._tier_pool)

        # 2. SCNet reuses a single bounded instance-level ThreadPoolExecutor across calls + num_or_null + get_ssh_info 502 vs 404
        def _fake_scnet_http(url: str, *, method: str, headers: dict, body, timeout_s: float) -> dict:
            if "/api/user/v3/tokens" in url:
                return {
                    "code": "0",
                    "data": [
                        {"clusterId": "101", "clusterName": "r1", "token": "t1"},
                        {"clusterId": "102", "clusterName": "r2", "token": "t2"},
                    ],
                }
            if "/ac/openapi/v2/center" in url:
                return {
                    "code": "0",
                    "data": {
                        "aiUrls": [{"enable": "true", "url": "https://ai.scnet.example"}],
                        "hpcUrls": [],
                    },
                }
            if "/notebook/list" in url:
                cid = "101" if headers.get("token") == "t1" else "102"
                return {
                    "code": "0",
                    "data": {
                        "total": "N/A",
                        "records": [
                            {
                                "id": f"nb-{cid}",
                                "notebookName": f"nb-{cid}",
                                "notebookStatus": "WAITING",
                                "acceleratorNumber": "N/A",
                            }
                        ],
                    },
                }
            if "/notebook/detail" in url:
                if "nb-all-err" in url:
                    raise RuntimeError("upstream 503")
                return {"code": "0", "data": {}}
            return {"code": "0", "data": {}}

        sc = SCNetProvider(user="u", access_key="ak", secret_key="sk", http_client=_fake_scnet_http)
        try:
            r1 = sc.list_instances(total_budget_s=2.0)
            pool1 = sc._region_pool
            self.assertIsNotNone(pool1)
            r2 = sc.list_instances(total_budget_s=2.0)
            self.assertIs(sc._region_pool, pool1, "SCNetProvider must reuse instance-level pool across calls")
            self.assertEqual(len(r1["instances"]), 2)
            self.assertEqual(r1["instances"][0]["gpuCount"], 0)
            self.assertEqual(r1["instances"][0]["status"], "waiting")

            # Every region errored -> RuntimeError (502), NOT KeyError (404)!
            with self.assertRaises(RuntimeError):
                sc.get_ssh_info("nb-all-err")
            # Regions responded with empty detail -> KeyError (404)
            with self.assertRaises(KeyError):
                sc.get_ssh_info("nb-missing")
        finally:
            sc.stop()
            self.assertIsNone(sc._region_pool)

        # 3. MornAI num_or_null guards
        morn = MornAIProvider(
            token="tok",
            http_client=lambda url, **kw: {
                "ok": True,
                "data": (
                    {"balance": "N/A"}
                    if "/wallet" in url
                    else {
                        "list": [
                            {
                                "id": "m-1",
                                "status": "WAIT",
                                "price": "N/A",
                                "hourlyPrice": "",
                                "gpuCount": "N/A",
                            }
                        ]
                    }
                ),
            },
        )
        mlist = morn.list_instances()
        self.assertEqual(mlist["instances"][0]["gpuCount"], 0)
        self.assertEqual(mlist["instances"][0]["hourlyPrice"], 0.0)
        self.assertEqual(mlist["instances"][0]["status"], "waiting")
        self.assertEqual(morn.get_wallet()["balance"], 0.0)


class TestP1RollbackGpuUuidAdoptAndCancelRace(unittest.TestCase):
    def test_phase_b_port_allocation_before_teardown_preserves_live_node_and_cleans_fresh_attach(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            allow_ports = {"free": False}
            mgr, calls = _build_slurm_manager(
                root,
                port_prober=lambda _ip, _p: allow_ports["free"],
            )
            try:
                # 1. Fresh attach with exhausted ports -> tx.rollback() cleans Phase A ssh_config (zero ghost!)
                with self.assertRaises(RuntimeError):
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-no-port",
                        ssh_host="203.0.113.30",
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )
                self.assertNotIn("cloud-autodl-inst-no-port", mgr.ssh_config_path.read_text(encoding="utf-8"))

                # 2. Now attach succeeds when ports are free
                allow_ports["free"] = True
                ok_res = mgr.attach(
                    provider="autodl",
                    instance_id="inst-live-1",
                    ssh_host="203.0.113.31",
                    gpu_name="RTX 4090",
                    gpu_count=1,
                )
                self.assertTrue(ok_res["ok"])
                live_tunnel = calls["tunnels"][-1]
                self.assertFalse(live_tunnel.stopped)

                # 3. Re-attach fails during port allocation -> MUST NOT stop live_tunnel or delete slurm.conf/ssh_config!
                allow_ports["free"] = False
                with self.assertRaises(RuntimeError):
                    mgr.attach(
                        provider="autodl",
                        instance_id="inst-live-1",
                        ssh_host="203.0.113.32",
                        gpu_name="RTX 4090",
                        gpu_count=1,
                    )
                self.assertFalse(live_tunnel.stopped, "Live tunnel must NOT be torn down before port allocation succeeds!")
                self.assertEqual(mgr.get_attachment("autodl", "inst-live-1")["status"], "attached")
                self.assertIn("203.0.113.31", mgr.ssh_config_path.read_text(encoding="utf-8"))
                self.assertIn("cloud-autodl-inst-live-1", mgr.slurm_conf_path.read_text(encoding="utf-8"))
            finally:
                mgr.stop()

    def test_authoritative_gpu_uuid_and_pci_mapping_resolves_non_contiguous_reversed_minors(self) -> None:
        # Container has /dev/nvidia2 and /dev/nvidia5, where nvidia-smi index 0 is minor 5 (GPU-AAA)
        # and nvidia-smi index 1 is minor 2 (GPU-BBB)!
        probe_out = (
            "NodeName=remote CPUs=8 Boards=1 SocketsPerBoard=1 CoresPerSocket=4 "
            "ThreadsPerCore=2 RealMemory=32000\n"
            "---REXP-GPU-DEVS---\n"
            "/dev/nvidia2\n"
            "/dev/nvidia5\n"
            "---REXP-GPU-SMI---\n"
            "0, GPU-aaaaaaaa-1111-2222-3333-444444444444, 00000000:81:00.0\n"
            "1, GPU-bbbbbbbb-1111-2222-3333-444444444444, 00000000:01:00.0\n"
            "---REXP-GPU-PROC---\n"
            "===/proc/driver/nvidia/gpus/0000:01:00.0/information===\n"
            "Model:           NVIDIA GeForce RTX 4090\n"
            "GPU UUID:        GPU-bbbbbbbb-1111-2222-3333-444444444444\n"
            "Bus Location:    0000:01:00.0\n"
            "Device Minor:    2\n"
            "===/proc/driver/nvidia/gpus/0000:81:00.0/information===\n"
            "Model:           NVIDIA GeForce RTX 4090\n"
            "GPU UUID:        GPU-aaaaaaaa-1111-2222-3333-444444444444\n"
            "Bus Location:    0000:81:00.0\n"
            "Device Minor:    5\n"
        )
        devs = parse_remote_gpu_devices(probe_out)
        self.assertEqual(devs, ["/dev/nvidia2", "/dev/nvidia5"])
        uuid_map = parse_remote_gpu_uuid_map(probe_out)
        self.assertEqual(uuid_map, {5: 0, 2: 1})

        # build_slurm_to_local_gpu_map honors authoritative UUID mapping instead of naive sorted minors!
        resolved = build_slurm_to_local_gpu_map(devs, 2, uuid_minor_to_local=uuid_map)
        self.assertEqual(resolved, {2: 1, 5: 0})

        # PCI Bus ID fallback when GPU UUID is N/A
        pci_only = probe_out.replace("GPU-aaaaaaaa-1111-2222-3333-444444444444", "N/A").replace(
            "GPU-bbbbbbbb-1111-2222-3333-444444444444", "N/A"
        )
        self.assertEqual(parse_remote_gpu_uuid_map(pci_only), {5: 0, 2: 1})

        # Fallback when /proc is unavailable
        self.assertEqual(build_slurm_to_local_gpu_map(devs, 2, uuid_minor_to_local=None), {2: 0, 5: 1})

        # Verify preempt.yaml rendered with authoritative UUID map
        yml = yaml.safe_load(
            render_container_preempt_yaml(
                node_name="cloud-autodl-multi",
                gpu_count=2,
                device_files=devs,
                uuid_minor_to_local=uuid_map,
            )
        )
        self.assertEqual(yml["slurm_to_physical_gpu"], {2: 1, 5: 0})

    def test_slurm_adopt_forwards_enable_preemption_and_reconcile_preserves_transient_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr, _ = _build_slurm_manager(root)
            plugin = CloudModulePlugin(slurm_manager=mgr)

            class _Ctx:
                def get_provider(self, _pid: str):
                    return None

                def get_plugin_config(self) -> dict:
                    return {"slurmCloud": {"enabled": True}}

                store = None

            router = Router()
            plugin.register_routes(router, _Ctx())
            try:
                ok, adopted = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/autodl/instances/inst-adopt-p/slurm-adopt",
                    body={
                        "nodeName": "cloud-autodl-adopt-p",
                        "localPort": 16822,
                        "gpuCount": 1,
                        "gpuType": "rtx4090",
                        "enablePreemption": True,
                    },
                    user=_admin_user(),
                )
                self.assertTrue(ok)
                self.assertTrue(adopted["attachment"]["preemptionEnabled"])

                # Transient statuses initializing / pulling / waiting MUST NOT trigger auto-detach!
                att_ms = int(adopted["attachment"]["attachedAtMs"])
                for transient in ("initializing", "pulling", "waiting"):
                    rec = mgr.reconcile_once(
                        [{"provider": "autodl", "id": "inst-adopt-p", "status": transient}],
                        provider_states={"autodl": {"configured": True, "enabled": True}},
                        fetch_started_ms=att_ms + 5000,
                    )
                    self.assertEqual(rec["detached"], [], f"Transient status {transient!r} must NOT auto-detach")
            finally:
                plugin.stop()
                mgr.stop()

    def test_colab_cancel_job_stop_pooled_session_checks_atomic_rowcount(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = _make_fake_colab_cli(root)
            cfg_dir = root / "cfg"
            cfg_dir.mkdir()
            (cfg_dir / "token.json").write_text('{"access_token":"ok"}', encoding="utf-8")
            prov = ColabProvider(binary=str(cli), config_dir=cfg_dir)

            stop_calls: list[tuple[str, str | None]] = []
            prov.stop_session = lambda name, *, account=None: (stop_calls.append((name, account)) or {"ok": True})  # type: ignore[method-assign]

            sched = ColabScheduler(
                prov,
                db_path=root / "colab_cancel.db",
                auto_start=False,
            )
            try:
                # Seed a running pooled job whose pooled session has already been reassigned to 'busy' by another job
                now = int(time.time() * 1000)
                with sched._db_lock:
                    sched._conn.execute(
                        """
                        INSERT INTO colab_jobs (
                            job_id, name, mode, account, session_name, command, args_json,
                            status, created_at_ms, updated_at_ms, submitted_by
                        ) VALUES ('job-race-1', 'race', 'pooled', 'default', 'sess-shared', 'sleep 60', '[]',
                                  'running', ?, ?, 'alice')
                        """,
                        (now, now),
                    )
                    sched._conn.execute(
                        """
                        INSERT INTO colab_pooled_sessions (
                            account, session_name, status, active_job_id, idle_timeout_s,
                            created_at_ms, last_used_at_ms, created_by
                        ) VALUES ('default', 'sess-shared', 'busy', 'job-other-2', 300.0, ?, ?, 'alice')
                        """,
                        (now, now),
                    )
                    sched._conn.commit()

                # Fake wait_for_job termination quickly by marking cancelled via hook inside _terminate_proc or fast timeout
                # Directly set job to cancelled on a background thread as soon as _cancelled_jobs gets it
                def _finish_job_soon() -> None:
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with sched._state_lock:
                            if "job-race-1" in sched._cancelled_jobs:
                                with sched._db_lock:
                                    sched._conn.execute(
                                        "UPDATE colab_jobs SET status = 'cancelled', updated_at_ms = ? WHERE job_id = 'job-race-1'",
                                        (int(time.time() * 1000),),
                                    )
                                    sched._conn.commit()
                                sched._cond.notify_all()
                                return
                        time.sleep(0.01)

                t = threading.Thread(target=_finish_job_soon, daemon=True)
                t.start()
                res = sched.cancel_job("job-race-1", stop_pooled_session=True, is_admin=True)
                t.join(timeout=2.0)

                self.assertTrue(res["ok"])
                self.assertFalse(res.get("sessionStopped"))
                self.assertEqual(res.get("reason"), "session_reassigned")
                self.assertEqual(stop_calls, [], "MUST NOT stop_session when rowcount == 0 (session reassigned)!")
            finally:
                sched.close()

    def test_e2e_http_colab_slurm_attach_detach_lease_and_uuid_preempt_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = _make_fake_colab_cli(root)
            cfg_dir = root / "colab_cfg"
            cfg_dir.mkdir()
            (cfg_dir / "token.json").write_text('{"access_token":"ok"}', encoding="utf-8")
            colab_prov = ColabProvider(
                binary=str(cli),
                config_dir=cfg_dir,
                proxy_url="http://user:pw-hidden@proxy.example:8080",
            )
            colab_sched = ColabScheduler(colab_prov, db_path=root / "colab_e2e.db", auto_start=False)
            colab_sched.register_pooled_session("sess-1", account="default", gpu="T4", idle_timeout_s=1.0)
            colab_mod = ColabModulePlugin(provider=colab_prov, scheduler=colab_sched)

            captured_preempt_scripts: list[str] = []

            def _e2e_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                joined = " ".join(str(x) for x in argv)
                if "test -x /usr/sbin/slurmd" in joined:
                    return CommandResult(returncode=0, stdout="INSTALLED\n")
                if "/usr/sbin/slurmd -C" in joined:
                    return CommandResult(
                        returncode=0,
                        stdout=(
                            "NodeName=remote CPUs=8 Boards=1 SocketsPerBoard=1 CoresPerSocket=4 "
                            "ThreadsPerCore=2 RealMemory=32000\n"
                            "---REXP-GPU-DEVS---\n/dev/nvidia2\n/dev/nvidia5\n"
                            "---REXP-GPU-SMI---\n"
                            "0, GPU-11111111-aaaa-bbbb-cccc-000000000000, 00000000:81:00.0\n"
                            "1, GPU-22222222-aaaa-bbbb-cccc-000000000000, 00000000:01:00.0\n"
                            "---REXP-GPU-PROC---\n"
                            "===/proc/driver/nvidia/gpus/0000:01:00.0/information===\n"
                            "GPU UUID:        GPU-22222222-aaaa-bbbb-cccc-000000000000\n"
                            "Device Minor:    2\n"
                            "===/proc/driver/nvidia/gpus/0000:81:00.0/information===\n"
                            "GPU UUID:        GPU-11111111-aaaa-bbbb-cccc-000000000000\n"
                            "Device Minor:    5\n"
                        ),
                    )
                if input_text and "__REXP_PREEMPT_BUNDLE_EOF__" in input_text:
                    captured_preempt_scripts.append(input_text)
                    return CommandResult(returncode=0, stdout="REXP_PREEMPT_READY=1\n")
                return CommandResult(returncode=0, stdout="ok\n")

            fake_host = type(
                "_FakeHost",
                (),
                {
                    "providers": {"colab": {"plugin": colab_prov, "enabled": True}},
                    "modules": {"colab": {"plugin": colab_mod, "enabled": True}},
                },
            )()

            class _Ctx:
                host = fake_host
                store = None

                def get_provider(self, pid: str):
                    return colab_prov if pid == "colab" else None

                def get_plugin_config(self) -> dict:
                    return {"slurmCloud": {"enabled": True}}

            tcp_calls: list[tuple[str, int]] = []
            mgr, _ = _build_slurm_manager(
                root,
                cmd_runner=_e2e_runner,
                tcp_prober=lambda h, p, t=3.0: tcp_calls.append((h, p)) or False,
                hub_ctx=_Ctx(),
                plugin_host=fake_host,
                enable_preemption=True,
            )
            cloud_mod = CloudModulePlugin(slurm_manager=mgr)
            router = Router()
            cloud_mod.register_routes(router, _Ctx())
            try:
                ok_att, att_res = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/colab/instances/default:sess-1/slurm-attach",
                    body={"gpuCount": 2, "gpuName": "Tesla T4", "enablePreemption": True},
                    user=_admin_user(),
                )
                self.assertTrue(ok_att)
                self.assertTrue(att_res["ok"])
                self.assertEqual(tcp_calls, [], "HTTP colab slurm-attach must skip _tcp_prober")
                self.assertEqual(len(captured_preempt_scripts), 1)

                # Extract tar.gz bundle from remote preempt bootstrap script and inspect preempt.yaml + enroot fstab!
                script = captured_preempt_scripts[0]
                b64_part = script.split("__REXP_PREEMPT_BUNDLE_EOF__' > \"$_REXP_STAGE/bundle.tar.gz\"\n", 1)[1].split(
                    "\n__REXP_PREEMPT_BUNDLE_EOF__", 1
                )[0]
                bundle_bytes = base64.b64decode("".join(b64_part.split()))
                with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
                    yml = yaml.safe_load(tf.extractfile("etc/preempt.yaml").read().decode("utf-8"))
                    self.assertEqual(yml["slurm_to_physical_gpu"], {2: 1, 5: 0})
                    self.assertIn("etc/50-rexp-task-prolog.fstab", tf.getnames())
                    self.assertIn("lib/task_prolog_container.sh", tf.getnames())

                # ColabScheduler pooled session is now in 'slurm_attached' lease state
                pools = colab_sched.list_pooled_sessions(account="default")
                by_name = {p["name"]: p for p in pools}
                self.assertEqual(by_name["sess-1"]["status"], "slurm_attached")

                # Proxy credentials NEVER appear in ssh_config
                ssh_cfg_txt = mgr.ssh_config_path.read_text(encoding="utf-8")
                self.assertNotIn("pw-hidden", ssh_cfg_txt)
                self.assertIn("HostName colab-session", ssh_cfg_txt)

                # Detach via HTTP releases slurm_attached lease back to 'ready'
                ok_det, det_res = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/colab/instances/default:sess-1/slurm-detach",
                    body={"confirm": True, "force": True},
                    user=_admin_user(),
                )
                self.assertTrue(ok_det)
                self.assertTrue(det_res["ok"])
                pools_after = {p["name"]: p for p in colab_sched.list_pooled_sessions(account="default")}
                self.assertEqual(pools_after["sess-1"]["status"], "ready")
            finally:
                cloud_mod.stop()
                mgr.stop()
                colab_sched.close()

    def test_p1_1_colab_account_errors_unhealthy_and_never_reconcile_missing_detaches(self) -> None:
        # 1. Shared unhealthy helper checks stale, error, regionErrors, and accountErrors
        self.assertFalse(is_provider_snapshot_unhealthy(None))
        self.assertFalse(is_provider_snapshot_unhealthy({"configured": True}))
        self.assertTrue(is_provider_snapshot_unhealthy({"configured": True, "stale": True}))
        self.assertTrue(is_provider_snapshot_unhealthy({"configured": True, "error": "timeout"}))
        self.assertTrue(is_provider_snapshot_unhealthy({"configured": True, "regionErrors": {"r1": "err"}}))
        self.assertTrue(is_provider_snapshot_unhealthy({"configured": True, "accountErrors": {"acct1": "429"}}))

        # 2. ColabProvider.list_instances sets top-level error when accountErrors is non-empty and instances is empty
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = _make_fake_colab_cli(root)
            cfg_dir = root / "colab_cfg"
            cfg_dir.mkdir()
            (cfg_dir / "token.json").write_text('{"access_token":"tok"}', encoding="utf-8")
            prov = ColabProvider(binary=str(cli), config_dir=cfg_dir)

            with mock.patch.object(
                prov,
                "list_sessions",
                return_value={
                    "configured": True,
                    "cliAvailable": True,
                    "provider": "colab",
                    "sessions": [],
                    "accountErrors": {"default": "transient rate limit"},
                },
            ):
                res_empty = prov.list_instances()
                self.assertEqual(res_empty.get("accountErrors"), {"default": "transient rate limit"})
                self.assertIn("default: transient rate limit", str(res_empty.get("error") or ""))

            with mock.patch.object(
                prov,
                "list_sessions",
                return_value={
                    "configured": True,
                    "cliAvailable": True,
                    "provider": "colab",
                    "sessions": [{"account": "a1", "name": "s1", "status": "running", "gpu": "T4"}],
                    "accountErrors": {"a2": "oauth expired"},
                },
            ):
                res_partial = prov.list_instances()
                self.assertEqual(len(res_partial["instances"]), 1)
                self.assertEqual(res_partial.get("accountErrors"), {"a2": "oauth expired"})
                self.assertNotIn("error", res_partial)

            # 3. Live Colab Slurm attachment MUST NOT be detached by reconcile_missing on accountErrors
            mgr, _calls = _build_slurm_manager(root, scheduler=_IdleScheduler())
            try:
                att = mgr.attach(
                    provider="colab",
                    instance_id="default:sess-1",
                    gpu_name="Tesla T4",
                    gpu_count=1,
                    transport=ProxyCommandTransport(
                        proxy_argv=(str(cli), "ssh", "--proxy-mode", "-s", "sess-1"),
                        hostname="colab-session",
                        port=22,
                        user="root",
                    ),
                )
                self.assertTrue(att["ok"])
                self.assertEqual(att["attachment"]["status"], "attached")

                # Partial/transient accountErrors WITHOUT top-level error -> MUST NOT detach
                rec1 = mgr.reconcile_once(
                    [],
                    provider_states={
                        "colab": {
                            "configured": True,
                            "accountErrors": {"default": "transient rpc timeout"},
                        }
                    },
                    fetch_started_ms=int(time.time() * 1000) + 60_000,
                )
                self.assertEqual(rec1["detached"], [])
                self.assertEqual(len(mgr.list_attachments(include_detached=False)), 1)

                # Full failure with both accountErrors and error -> MUST NOT detach
                rec2 = mgr.reconcile_once(
                    [],
                    provider_states={
                        "colab": {
                            "configured": True,
                            "accountErrors": {"default": "transient rpc timeout"},
                            "error": "default: transient rpc timeout",
                        }
                    },
                    fetch_started_ms=int(time.time() * 1000) + 60_000,
                )
                self.assertEqual(rec2["detached"], [])
                self.assertEqual(len(mgr.list_attachments(include_detached=False)), 1)

                # Healthy empty snapshot -> legitimately detaches as reconcile_missing
                rec3 = mgr.reconcile_once(
                    [],
                    provider_states={"colab": {"configured": True}},
                    fetch_started_ms=int(time.time() * 1000) + 60_000,
                )
                self.assertEqual(len(rec3["detached"]), 1)
                self.assertEqual(len(mgr.list_attachments(include_detached=False)), 0)
                det0 = rec3["detached"][0]
                det_reason = det0.get("reason") or (det0.get("attachment") or {}).get("detachReason")
                self.assertEqual(det_reason, "reconcile_missing")
            finally:
                mgr.stop()

    def test_real_colab_cli_sessions_parser_proxy_identity_compat_libs_and_mcp_enum(self) -> None:
        from rexp.hub.plugins.modules.ai_mcp import MCP_TOOL_SPECS, _ALLOWED_CLOUD_PROVIDERS
        from rexp.hub.plugins.providers.colab import parse_colab_sessions_output
        from rexp.hub.slurm_cloud import render_remote_bootstrap_script, upsert_slurm_conf_node

        # 1. Real google-colab-cli `[name] endpoint | Hardware: X | Shape: Y | Variant: Z` format
        raw_out = (
            "[colab] Syncing sessions...\n"
            "[colab-a100-1] m-s-abc123def | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
            "[colab-t4-probe] m-s-t4xyz | Hardware: T4 | Shape: Standard | Variant: GPU | Status: IDLE\n"
            "[colab-tpu-1] m-s-tpu9 | Hardware: v2-8 | Shape: Standard | Variant: TPU\n"
            "[?] m-s-orphan1 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        )
        parsed = parse_colab_sessions_output(raw_out, account="default")
        self.assertEqual([s["name"] for s in parsed], ["colab-a100-1", "colab-t4-probe", "colab-tpu-1", "m-s-orphan1"])
        self.assertEqual(parsed[0]["gpu"], "A100")
        self.assertTrue(parsed[0]["highMem"])
        self.assertEqual(parsed[0]["runtimeId"], "m-s-abc123def")
        self.assertEqual(parsed[0]["status"], "running")
        self.assertEqual(parsed[1]["gpu"], "T4")
        self.assertFalse(parsed[1]["highMem"])
        self.assertEqual(parsed[1]["status"], "running")
        self.assertEqual(parsed[2]["tpu"], "v2-8")
        self.assertIsNone(parsed[2]["gpu"])
        self.assertEqual(parsed[3]["gpu"], "L4")

        empty_out = "[colab] No active sessions found on server.\n"
        self.assertEqual(parse_colab_sessions_output(empty_out, account="default"), [])

        # 2. build_ssh_proxy_spec forwards -i <ssh_key> when supplied; render_ssh_config_block disables known_hosts pinning
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = _make_fake_colab_cli(root)
            cfg_dir = root / "colab_cfg"
            cfg_dir.mkdir()
            (cfg_dir / "token.json").write_text('{"access_token":"ok"}', encoding="utf-8")
            prov = ColabProvider(binary=str(cli), config_dir=cfg_dir, proxy_url="http://127.0.0.1:10808")
            spec_with_key = prov.build_ssh_proxy_spec("colab-a100-1", ssh_key="/etc/rexp/gpuhub_ed25519", force=True)
            self.assertIn("--force", spec_with_key["proxyArgv"])
            self.assertIn("-i", spec_with_key["proxyArgv"])
            idx_i = spec_with_key["proxyArgv"].index("-i")
            self.assertEqual(spec_with_key["proxyArgv"][idx_i + 1], "/etc/rexp/gpuhub_ed25519")
            self.assertEqual(prov.read_timeout_s, 30.0)

            transport = ProxyCommandTransport(
                proxy_argv=tuple(spec_with_key["proxyArgv"]),
                env=dict(spec_with_key["env"]),
                hostname="colab-session",
                port=22,
                user="root",
                ssh_key="/etc/rexp/gpuhub_ed25519",
            )
            wrapper = write_proxy_wrapper_script("colab-a100-1", transport, wrapper_dir=root / "proxy")
            wrapper_txt = wrapper.read_text(encoding="utf-8")
            self.assertIn("sessions.json", wrapper_txt)
            self.assertIn("Refusing colab ssh auto-create", wrapper_txt)
            # Verify ColabProvider.list_instances marks CPU sessions with nonGpuMode=True
            with mock.patch.object(
                prov,
                "list_sessions",
                return_value={
                    "configured": True,
                    "cliAvailable": True,
                    "provider": "colab",
                    "sessions": [
                        {"name": "cpu-1", "account": "default", "status": "running", "gpu": None, "tpu": None, "highMem": False},
                        {"name": "a100-1", "account": "default", "status": "running", "gpu": "A100", "tpu": None, "highMem": False},
                    ],
                },
            ):
                listed_insts = {i["name"]: i for i in prov.list_instances()["instances"]}
                self.assertTrue(listed_insts["cpu-1"]["nonGpuMode"])
                self.assertEqual(listed_insts["cpu-1"]["gpuCount"], 0)
                self.assertFalse(listed_insts["a100-1"]["nonGpuMode"])
                self.assertEqual(listed_insts["a100-1"]["gpuCount"], 1)
            stanza = render_ssh_config_block(
                node_name="colab-a100-1",
                transport=transport,
                proxy_wrapper_path=wrapper,
            )
            self.assertIn("StrictHostKeyChecking no", stanza)
            self.assertIn("UserKnownHostsFile /dev/null", stanza)
            short_stanza = render_ssh_config_block(
                node_name="colab-a100-1",
                transport=transport,
                proxy_wrapper_path="/srv/rexp/proxy/colab-a100-1.sh",
            )
            self.assertIn("ControlMaster auto", short_stanza)
            self.assertIn("ControlPersist no", short_stanza)
            self.assertIn('ControlPath "/srv/rexp/proxy/cm-', short_stanza)

            # SshRunner honors useControlMaster (omits ControlMaster=no and disables host-key pinning)
            from rexp.hub.kernel.ssh_runner import SshRunner
            runner = SshRunner(binary="ssh")
            mux_argv = runner.build_ssh_argv(
                {"alias": "colab-a100-1", "configFile": "/srv/config.hub", "useControlMaster": True},
                "nvidia-smi",
            )
            self.assertNotIn("ControlMaster=no", mux_argv)
            self.assertNotIn("ControlPath=none", mux_argv)
            self.assertIn("StrictHostKeyChecking=no", mux_argv)
            self.assertIn("UserKnownHostsFile=/dev/null", mux_argv)
            self.assertIn("ConnectTimeout=30", mux_argv)

            plain_argv = runner.build_ssh_argv({"alias": "kss"}, "nvidia-smi")
            self.assertIn("ControlMaster=no", plain_argv)
            self.assertIn("StrictHostKeyChecking=accept-new", plain_argv)

        # 6. ColabScheduler idle reaper marks already-gone sessions stopped instead of infinite retry loop
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = _make_fake_colab_cli(root)
            cfg_dir = root / "colab_cfg"
            cfg_dir.mkdir()
            (cfg_dir / "token.json").write_text('{"access_token":"ok"}', encoding="utf-8")
            prov = ColabProvider(binary=str(cli), config_dir=cfg_dir)
            stop_calls: list[str] = []

            def _missing_stop(name: str, *, account: str | None = None):
                stop_calls.append(name)
                raise RuntimeError(f"colab stop failed: [colab] Session '{name}' not found.")

            prov.stop_session = _missing_stop  # type: ignore[method-assign]
            sched = ColabScheduler(prov, db_path=root / "reap_gone.db", auto_start=False)
            try:
                sched.register_pooled_session("ghost-t4", account="default", gpu="T4", idle_timeout_s=1.0)
                reaped1 = sched.reap_idle_sessions(now_ms=int(time.time() * 1000) + 60_000)
                reaped2 = sched.reap_idle_sessions(now_ms=int(time.time() * 1000) + 120_000)
                self.assertEqual(reaped1, ["ghost-t4"])
                self.assertEqual(reaped2, [])
                self.assertEqual(stop_calls, ["ghost-t4"])
            finally:
                sched.close()

            # 3. Sibling slurm-compat-libs.tar.gz auto-uploaded & installed for Ubuntu 24.04 containers
            bundle = root / "slurm-cloud-debs.tar.gz"
            bundle.write_bytes(b"fake-deb-tar")
            compat = root / "slurm-compat-libs.tar.gz"
            compat.write_bytes(b"fake-compat-tar")
            seen_cmds: list[list[str]] = []

            def _compat_runner(argv, *, input_text=None, input_bytes=None, timeout_s=60.0):
                seen_cmds.append(list(argv))
                joined = " ".join(str(x) for x in argv)
                if "echo MISSING" in joined:
                    return CommandResult(returncode=0, stdout="MISSING\n")
                if "mktemp -d" in joined:
                    return CommandResult(returncode=0, stdout="/tmp/rexp-slurm-debs.abc123\n")
                return CommandResult(returncode=0, stdout="ok\n")

            mgr = CloudSlurmManager(
                db_path=root / "compat.db",
                controller_host="ctrl",
                controller_ip="198.51.100.2",
                ssh_config_path=root / "config.hub",
                slurm_conf_path=root / "slurm.conf",
                gres_conf_path=root / "gres.conf",
                slurm_key_path=None,
                deb_bundle_path=bundle,
                use_sudo=False,
                cmd_runner=_compat_runner,
            )
            try:
                mgr._ensure_remote_slurmd("colab-t4-1", connect_timeout_s=30)
            finally:
                mgr.stop()
            scp_calls = [c for c in seen_cmds if c and c[0] == "scp"]
            self.assertEqual(len(scp_calls), 1)
            self.assertIn(str(compat), scp_calls[0])
            install_calls = [c for c in seen_cmds if any("dpkg --force-depends" in str(x) for x in c)]
            self.assertEqual(len(install_calls), 1)
            self.assertIn("rexp-slurm-compat", " ".join(install_calls[0]))

        # 4. AccountingStorageTRES auto-append & bootstrap /opt/bin/nvidia-smi + /tmp 1777
        slurm_in = (
            "AccountingStorageTRES=gres/gpu,gres/gpu:a100\n"
            "PartitionName=zone-cloud Nodes=n1 Default=NO State=UP\n"
        )
        slurm_out = upsert_slurm_conf_node(
            slurm_in,
            node_name="colab-l4-1",
            controller_ip="198.51.100.2",
            local_port=16895,
            topology={"cpus": 8, "sockets": 1, "cores_per_socket": 4, "threads_per_core": 2, "real_memory": 32000},
            partition="zone-cloud",
            gpu_type="l4",
            gpu_count=1,
        )
        self.assertIn("AccountingStorageTRES=gres/gpu,gres/gpu:a100,gres/gpu:l4", slurm_out)
        boot = render_remote_bootstrap_script(
            node_name="colab-l4-1",
            container_cgroup_conf="CgroupPlugin=disabled\n",
            container_slurm_conf="NodeName=colab-l4-1\n",
            container_gres_conf="",
        )
        self.assertIn("chmod 1777 /tmp", boot)
        self.assertIn("/opt/bin/nvidia-smi", boot)
        self.assertIn("/usr/lib64-nvidia", boot)

        # 5. MCP cloud tools include colab
        self.assertIn("colab", _ALLOWED_CLOUD_PROVIDERS)
        by_name = {s["name"]: s for s in MCP_TOOL_SPECS}
        for tname in ("cloud_wallet", "cloud_slurm_attach", "cloud_slurm_detach"):
            enum_vals = by_name[tname]["inputSchema"]["properties"]["provider"]["enum"]
            self.assertIn("colab", enum_vals, f"{tname} missing colab in provider enum")


if __name__ == "__main__":
    unittest.main()
