"""Focused unit & integration regression tests for live-hardware P1/P2 user fixes.

Covers:
1. SCNet HPC queue parser (`queMaxDcuPN`, `queMaxNdcus`, `queMaxWalltime`) + HPC clusters/queues TTL caching.
2. Colab error sanitization (ANSI / Rich box / host paths), `list_sessions()` TTL cache + 20s read timeout,
   and `ColabProvider.get_wallet()` backed by `get_usage()` (`currency: "CCU"`).
3. `cloud_slurm_attach` fail-fast 404 `INSTANCE_NOT_FOUND` (no second `get_ssh_info` round-trip) + warm cache
   reuse + AutoDL `get_wallet()` TTL cache & tightened default timeout.
4. `HubClient.me()` / `overview()` under Personal API Keys (`rexp_*`) & `forward-auth`, zero raw tracebacks in
   `rexp hub` CLI on `HubClientError`, new `rexp hub slurm` CLI subcommands (`capabilities`, `jobs`, `history`,
   `logs`, `cancel`), stdio MCP 32-tool parity (`run_hub_mcp(include_legacy=False)` & `python -m rexp.hub.mcp`).
5. `TelemetryStore` SQLite health report persistence across Hub restarts (`plugin_kv` `health:report:<node_id>`).
6. `zones.py` local NFS export detection (`mountCheckMethod="nfs_export"`, `health="healthy"`) and
   `reset_zone_storage` skipping unnecessary config rewrites when no override exists.
"""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from typer.testing import CliRunner


class TestSCNetHpcQueueParserAndCaching(unittest.TestCase):
    def _make_provider(self, http_fn, **kwargs):
        from rexp.hub.plugins.providers.scnet import SCNetProvider

        prov = SCNetProvider(
            user="u_test",
            access_key="ak_test",
            secret_key="sk_test",
            http_client=http_fn,
            **kwargs,
        )
        # Pre-seed valid regional token & center metadata so tests focus purely on HPC endpoints.
        exp_ms = int(time.time() * 1000) + 3_600_000
        import base64

        payload_b64 = base64.urlsafe_b64encode(json.dumps({"expireTime": exp_ms}).encode()).decode().rstrip("=")
        fake_jwt = f"eyJhbGciOiJIUzI1NiJ9.{payload_b64}.sig"
        prov._tokens_cache = [{"clusterId": "11181", "clusterName": "KSHD", "token": fake_jwt}]
        prov._centers_cache = {
            "11181": {
                "clusterId": "11181",
                "clusterName": "KSHD",
                "hpcUrl": "https://hpc.example.test",
                "efileUrl": "https://efile.example.test",
                "clusterUserName": "u_test",
                "_at": time.time(),
            }
        }
        return prov

    def test_scnet_live_queue_keys_and_fallbacks(self) -> None:
        calls: list[str] = []

        def fake_http(url, *, method="GET", headers=None, body=None, timeout_s=10.0):
            calls.append(url)
            return {
                "code": "0",
                "data": [
                    {
                        "queName": "kshdnormal",
                        "queFreeNodes": "4",
                        "queNodes": "16",
                        "queMaxNcpus": "64",
                        "queMaxDcuPN": "8",
                        "queMaxNdcus": "-1",
                        "queMaxWalltime": "259200",
                    },
                    {
                        "queName": "fallback-ndcus",
                        "queMaxNcpus": "-1",
                        "queMaxNdcus": "16",
                        "queMaxWallTime": "72:00:00",
                    },
                    {
                        "queName": "sentinel-primary-fallback",
                        "queMaxNcpus": "nan",
                        "maxCpus": "64",
                        "queMaxDcuPN": "-1",
                        "queMaxNdcus": "16",
                        "queMaxWalltime": "-1",
                        "queMaxWallTime": "72:00:00",
                    },
                    {
                        "queName": "non-finite-values",
                        "queFreeNodes": "inf",
                        "queNodes": "-inf",
                        "queMaxDcuPN": "0",
                        "queMaxWalltime": "00:30:00",
                    },
                    {
                        "queName": "unlimited-sentinel",
                        "queMaxNcpus": -1,
                        "queMaxNdcus": "-1",
                        "queMaxWalltime": "-1",
                    },
                    {
                        "queName": "legacy-keys",
                        "queMaxDcu": 4,
                        "maxWallTime": "12:00:00",
                    },
                ],
            }

        prov = self._make_provider(fake_http, hpc_queues_cache_ttl_s=30.0)
        res = prov.list_hpc_queues("11181", "jm01")
        self.assertTrue(res["configured"])
        queues = {q["name"]: q for q in res["queues"]}
        self.assertEqual(queues["kshdnormal"]["maxDcu"], "8")
        self.assertEqual(queues["kshdnormal"]["maxWallTime"], "259200")
        self.assertIsNone(queues["fallback-ndcus"]["maxCpus"])
        self.assertEqual(queues["fallback-ndcus"]["maxDcu"], "16")
        self.assertEqual(queues["fallback-ndcus"]["maxWallTime"], "72:00:00")
        self.assertEqual(queues["sentinel-primary-fallback"]["maxCpus"], "64")
        self.assertEqual(queues["sentinel-primary-fallback"]["maxDcu"], "16")
        self.assertEqual(queues["sentinel-primary-fallback"]["maxWallTime"], "72:00:00")
        self.assertIsNone(queues["non-finite-values"]["freeNodes"])
        self.assertIsNone(queues["non-finite-values"]["totalNodes"])
        self.assertEqual(queues["non-finite-values"]["maxDcu"], "0")
        self.assertEqual(queues["non-finite-values"]["maxWallTime"], "00:30:00")
        self.assertIsNone(queues["unlimited-sentinel"]["maxCpus"])
        self.assertIsNone(queues["unlimited-sentinel"]["maxDcu"])
        self.assertIsNone(queues["unlimited-sentinel"]["maxWallTime"])
        self.assertEqual(queues["legacy-keys"]["maxDcu"], 4)
        self.assertEqual(queues["legacy-keys"]["maxWallTime"], "12:00:00")
        self.assertEqual(len(calls), 1)

        # Second call served from TTL cache without hitting upstream again
        res_cached = prov.list_hpc_queues("11181", "jm01")
        self.assertEqual(len(calls), 1)
        self.assertEqual(res_cached["queues"][0]["maxDcu"], "8")

        # force_refresh=True bypasses cache
        prov.list_hpc_queues("11181", "jm01", force_refresh=True)
        self.assertEqual(len(calls), 2)

    def test_scnet_hpc_clusters_ttl_cache_and_force_refresh(self) -> None:
        calls: list[str] = []

        def fake_http(url, *, method="GET", headers=None, body=None, timeout_s=10.0):
            calls.append(url)
            return {
                "code": "0",
                "data": [{"id": "jm-bw1", "text": "BW1000", "jobManagerType": "SLURM"}],
            }

        prov = self._make_provider(fake_http, hpc_clusters_cache_ttl_s=60.0)
        r1 = prov.list_hpc_clusters("11181")
        r2 = prov.list_hpc_clusters("11181")
        self.assertEqual(len(calls), 1)
        self.assertEqual(r1["clusters"][0]["jobManagerId"], "jm-bw1")
        self.assertEqual(r2["clusters"][0]["jobManagerId"], "jm-bw1")

        prov.list_hpc_clusters("11181", force_refresh=True)
        self.assertEqual(len(calls), 2)


class TestColabSanitizationCacheAndWallet(unittest.TestCase):
    def _create_fake_colab_cli(self, tmp_dir: Path, script_body: str) -> tuple[Path, Path]:
        cli_path = tmp_dir / "fake_colab.py"
        cli_path.write_text(script_body, encoding="utf-8")
        cfg_dir = tmp_dir / "colab_cfg"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "token.json").write_text('{"access_token": "dummy"}', encoding="utf-8")
        return cli_path, cfg_dir

    def test_sanitize_colab_error_strips_rich_ansi_and_host_paths(self) -> None:
        from rexp.hub.plugins.providers.colab import sanitize_colab_error

        raw_stderr = (
            "\x1b[31m╭───────────────────── Traceback (most recent call last) ──────────────────────╮\x1b[0m\n"
            "│ /mnt/data/.venv/lib/python3.11/site-packages/colab_cli/auth.py:42 in refresh │\n"
            "│                                                                              │\n"
            "│   39   def refresh():                                                        │\n"
            "│ ❱ 42       raise RefreshError('Token has been expired or revoked.')          │\n"
            "╰──────────────────────────────────────────────────────────────────────────────╯\n"
            "\x1b[1;31mgoogle.auth.exceptions.RefreshError\x1b[0m: Token has been expired or revoked in "
            "/home/alice/.venv/lib/python3.11/site-packages/google/auth/transport.py\n"
        )
        with self.assertLogs("rexp.hub.providers.colab", level="WARNING") as cm:
            sanitized = sanitize_colab_error(raw_stderr, returncode=1, context="sessions:default")
        self.assertNotIn("\x1b", sanitized)
        for forbidden in ("╭", "│", "╰", "─", "❱", "/mnt/", "/home/", "site-packages"):
            self.assertNotIn(forbidden, sanitized)
        self.assertNotIn("\n", sanitized)
        self.assertIn("RefreshError", sanitized)
        self.assertIn("Token has been expired or revoked", sanitized)
        self.assertTrue(any("Colab CLI error" in line for line in cm.output))

    def test_sanitize_colab_error_scrubs_oauth_bearer_and_json_secrets(self) -> None:
        from rexp.hub.plugins.providers.colab import sanitize_colab_error

        raw_stderr = (
            "HTTP 401 Authorization: Bearer secret_bearer_token_999999 "
            "tok=ya29.a0AfH6SMC_super_secret_access "
            "ref=1//0g_super_secret_refresh_token "
            "access_token=inline_acc_123&refresh_token=inline_ref_456&client_secret=inline_cs_789 "
            '{"access_token": "json_acc_111", "refresh_token": "json_ref_222", "client_secret": "json_cs_333"}\n'
            "RefreshError: OAuth failed with Bearer header_tok_888888 and ya29.inline_tok_777 "
            'and {"client_secret": "json_cs_444"} and refresh_token=1//0g_tail_refresh_555\n'
        )
        with self.assertLogs("rexp.hub.providers.colab", level="WARNING") as cm:
            sanitized = sanitize_colab_error(raw_stderr, returncode=1, context="sessions:default")
        joined_logs = "\n".join(cm.output)
        for secret in (
            "secret_bearer_token_999999",
            "ya29.a0AfH6SMC_super_secret_access",
            "1//0g_super_secret_refresh_token",
            "inline_acc_123",
            "inline_ref_456",
            "inline_cs_789",
            "json_acc_111",
            "json_ref_222",
            "json_cs_333",
            "header_tok_888888",
            "ya29.inline_tok_777",
            "json_cs_444",
            "1//0g_tail_refresh_555",
        ):
            self.assertNotIn(secret, sanitized, f"Leaked secret in sanitized output: {secret}")
            self.assertNotIn(secret, joined_logs, f"Leaked secret in warning log: {secret}")
        self.assertIn("RefreshError", sanitized)

    def test_colab_sessions_sanitizes_errors_uses_20s_read_timeout_and_caches(self) -> None:
        from rexp.hub.plugins.providers.colab import ColabProvider

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            count_file = tmp / "invocations.txt"
            script = (
                "import sys, pathlib, json\n"
                f"cf = pathlib.Path({str(count_file)!r})\n"
                "n = int(cf.read_text()) + 1 if cf.exists() else 1\n"
                "cf.write_text(str(n))\n"
                "if 'sessions' in sys.argv:\n"
                "    if n == 1:\n"
                "        sys.stderr.write('\\x1b[31m╭─── Traceback (most recent call last) ───╮\\n'\n"
                "                         '│ /mnt/secret/.venv/lib/site-packages/x.py:1 │\\n'\n"
                "                         '╰──────────────────────────────────────────╯\\n'\n"
                "                         'RefreshError: invalid_grant ya29.leaked_tok_123 Token expired\\n')\n"
                "        sys.exit(1)\n"
                "    print(json.dumps([{'name': 'sess-1', 'gpu': 'T4', 'status': 'running'}]))\n"
                "    sys.exit(0)\n"
                "if 'usage' in sys.argv:\n"
                "    if n == 4:\n"
                "        sys.stderr.write('AuthError: temporary wallet error Bearer tok_secret_987654\\n')\n"
                "        sys.exit(1)\n"
                "    print('{\"ccuBalance\": 88.5, \"burnRatePerHour\": 1.96, \"tier\": \"Pro\"}')\n"
                "    sys.exit(0)\n"
            )
            cli_path, cfg_dir = self._create_fake_colab_cli(tmp, script)
            prov = ColabProvider(
                binary=str(cli_path),
                config_dir=cfg_dir,
                sessions_cache_ttl_s=30.0,
                wallet_cache_ttl_s=30.0,
            )
            self.assertEqual(prov.read_timeout_s, 20.0)

            # 1. Error response is sanitized AND NOT cached!
            res_err = prov.list_sessions()
            self.assertTrue(res_err["configured"])
            err = res_err["accountErrors"]["default"]
            self.assertIn("RefreshError", err)
            self.assertNotIn("/mnt/", err)
            self.assertNotIn("╭", err)
            self.assertNotIn("ya29.leaked_tok_123", err)
            self.assertEqual(int(count_file.read_text()), 1)

            # 2. Next call retries immediately (because error was not cached) and succeeds!
            res_ok = prov.list_sessions()
            self.assertNotIn("accountErrors", res_ok)
            self.assertEqual(len(res_ok["sessions"]), 1)
            self.assertEqual(int(count_file.read_text()), 2)

            # 3. Healthy response IS cached for both list_sessions() and list_instances()
            res_cached = prov.list_sessions()
            self.assertEqual(len(res_cached["sessions"]), 1)
            inst_cached = prov.list_instances()
            self.assertEqual(len(inst_cached["instances"]), 1)
            self.assertEqual(int(count_file.read_text()), 2)

            # 4. list_instances(force_refresh=True) bypasses cache -> 3rd invocation
            prov.list_instances(force_refresh=True)
            self.assertEqual(int(count_file.read_text()), 3)

            # 5. Wallet error is NOT cached! (4th invocation fails)
            w_err = prov.get_wallet()
            self.assertIn("default", w_err["accountErrors"])
            self.assertNotIn("tok_secret_987654", w_err["accountErrors"]["default"])
            self.assertEqual(int(count_file.read_text()), 4)

            # 6. Next get_wallet() retries immediately and succeeds (5th invocation) -> cached!
            w1 = prov.get_wallet()
            self.assertTrue(w1["configured"])
            self.assertEqual(w1["currency"], "CCU")
            self.assertAlmostEqual(w1["balance"], 88.5, places=2)
            self.assertEqual(w1["tier"], "Pro")
            self.assertEqual(int(count_file.read_text()), 5)

            w2 = prov.get_wallet()
            self.assertEqual(w2["balance"], w1["balance"])
            self.assertEqual(int(count_file.read_text()), 5)

            prov.get_wallet(force_refresh=True)
            self.assertEqual(int(count_file.read_text()), 6)

    def test_colab_list_active_sessions_sanitizes_cli_errors_and_refresh_forwards(self) -> None:
        from rexp.hub.kernel.contracts import AuthContext
        from rexp.hub.kernel.host import PluginContext, Router
        from rexp.hub.plugins.modules.cloud import CloudModulePlugin
        from rexp.hub.plugins.providers.colab import ColabProvider

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            script = (
                "import sys\n"
                "sys.stderr.write('\\x1b[31m╭── Traceback ──╮\\n'\n"
                "                 '│ /mnt/private/.venv/lib/site-packages/a.py:9 │\\n'\n"
                "                 '╰───────────────╯\\n'\n"
                "                 'AuthError: bad Bearer secret_tok_abcdef12345 and 1//0g_ref_secret\\n')\n"
                "sys.exit(1)\n"
            )
            cli_path, cfg_dir = self._create_fake_colab_cli(tmp, script)
            prov = ColabProvider(binary=str(cli_path), config_dir=cfg_dir)
            with self.assertRaises(RuntimeError) as cm:
                prov.list_active_sessions_for_account()
            msg = str(cm.exception)
            self.assertIn("AuthError", msg)
            for forbidden in ("\x1b", "╭", "/mnt/private", "site-packages", "secret_tok_abcdef12345", "1//0g_ref_secret"):
                self.assertNotIn(forbidden, msg)

        # Verify CloudModulePlugin `?refresh=1` forwards `force_refresh=True` to prov.list_instances
        seen_refresh_flags: list[bool] = []

        class _FakeColabRefresh:
            id = "colab"
            capabilities = {"slurmAttachable": True}

            def is_configured(self) -> bool:
                return True

            def list_instances(self, *, total_budget_s: float | None = None, force_refresh: bool = False):
                _ = total_budget_s
                seen_refresh_flags.append(bool(force_refresh))
                return {"configured": True, "provider": "colab", "instances": []}

        fake_colab = _FakeColabRefresh()
        router = Router()
        mod = CloudModulePlugin(fresh_ttl_s=30.0)
        ctx = mock.MagicMock(spec=PluginContext)
        ctx.host = mock.MagicMock()
        ctx.host.providers = {"colab": {"plugin": fake_colab}}
        ctx.host.is_module_enabled.return_value = True
        ctx.get_provider.side_effect = lambda pid: fake_colab if pid == "colab" else None
        ctx.get_plugin_config.return_value = {}
        ctx.event_bus = None
        mod.register_routes(router, ctx)
        viewer = AuthContext(user_id="alice", name="alice", role="viewer", strategy="test")

        # Initial fetch (no refresh) -> force_refresh=False
        router.dispatch("GET", "/api/plugins/cloud/instances", query={"provider": "colab"}, user=viewer)
        # Explicit refresh=1 -> force_refresh=True
        router.dispatch("GET", "/api/plugins/cloud/instances", query={"provider": "colab", "refresh": "1"}, user=viewer)
        self.assertEqual(seen_refresh_flags, [False, True])

    def test_colab_wallet_route_and_sanitized_usage_error(self) -> None:
        from rexp.hub.kernel.contracts import AuthContext
        from rexp.hub.kernel.host import PluginContext, Router
        from rexp.hub.plugins.modules.cloud import CloudModulePlugin
        from rexp.hub.plugins.providers.colab import ColabProvider

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            script = (
                "import sys\n"
                "sys.stderr.write('╭─ Error ─╮\\n│ /home/host/.venv/lib/site-packages/c.py │\\n╰─────────╯\\n'\n"
                "                 'AuthError: OAuth refresh failed\\n')\n"
                "sys.exit(1)\n"
            )
            cli_path, cfg_dir = self._create_fake_colab_cli(tmp, script)
            prov = ColabProvider(binary=str(cli_path), config_dir=cfg_dir)

            router = Router()
            mod = CloudModulePlugin()
            ctx = mock.MagicMock(spec=PluginContext)
            ctx.host = mock.MagicMock()
            ctx.host.providers = {"colab": {"plugin": prov}}
            ctx.host.is_module_enabled.return_value = True
            ctx.get_provider.side_effect = lambda pid: prov if pid == "colab" else None
            ctx.get_plugin_config.return_value = {}
            ctx.event_bus = None
            mod.register_routes(router, ctx)

            viewer = AuthContext(user_id="alice", name="alice", role="viewer", strategy="test")
            matched, payload = router.dispatch("GET", "/api/plugins/cloud/colab/wallet", user=viewer)
            self.assertTrue(matched)
            self.assertTrue(payload["configured"])
            self.assertEqual(payload["currency"], "CCU")
            self.assertIsNone(payload["balance"])
            self.assertIn("default", payload["accountErrors"])
            err = payload["accountErrors"]["default"]
            self.assertIn("OAuth refresh failed", err)
            self.assertNotIn("/home/", err)
            self.assertNotIn("╭", err)


class TestCloudSlurmAttachFailFastAndAutoDLCache(unittest.TestCase):
    def test_cloud_slurm_attach_fails_fast_404_without_calling_get_ssh_info(self) -> None:
        from rexp.hub.kernel.contracts import AuthContext
        from rexp.hub.kernel.host import PluginContext, RouteError, Router
        from rexp.hub.plugins.modules.cloud import CloudModulePlugin

        class _FakeAutoDL:
            id = "autodl"
            capabilities = {"slurmAttachable": True, "billing": True}

            def __init__(self):
                self.list_calls = 0
                self.ssh_calls = 0

            def is_configured(self) -> bool:
                return True

            def list_instances(self):
                self.list_calls += 1
                return {
                    "configured": True,
                    "provider": "autodl",
                    "instances": [
                        {
                            "id": "inst-real-1",
                            "status": "running",
                            "gpuName": "RTX 4090",
                            "gpuCount": 1,
                            "ssh": {"host": "127.0.0.1", "port": 2222, "user": "root"},
                        }
                    ],
                }

            def get_ssh_info(self, inst_id: str):
                self.ssh_calls += 1
                raise AssertionError("get_ssh_info must NOT be called when list_instances authoritatively shows missing instance")

        fake_prov = _FakeAutoDL()
        fake_mgr = mock.MagicMock()
        fake_mgr.enabled = True
        fake_mgr.attach.return_value = {"ok": True, "nodeName": "cloud-real-1"}
        mod = CloudModulePlugin(slurm_manager=fake_mgr, fresh_ttl_s=30.0)
        router = Router()

        ctx = mock.MagicMock(spec=PluginContext)
        ctx.host = mock.MagicMock()
        ctx.host.providers = {"autodl": {"plugin": fake_prov}}
        ctx.host.is_module_enabled.return_value = True
        ctx.get_provider.side_effect = lambda pid: fake_prov if pid == "autodl" else None
        ctx.get_plugin_config.return_value = {}
        ctx.event_bus = None
        ctx.store = mock.MagicMock()
        mod.register_routes(router, ctx)

        admin = AuthContext(user_id="admin", name="admin", role="admin", strategy="test")
        with self.assertRaises(RouteError) as cm:
            router.dispatch(
                "POST",
                "/api/plugins/cloud/autodl/instances/nonexistent-999/slurm-attach",
                body={},
                user=admin,
            )
        self.assertEqual(cm.exception.status, 404)
        self.assertEqual(cm.exception.code, "INSTANCE_NOT_FOUND")
        self.assertEqual(fake_prov.list_calls, 1)
        self.assertEqual(fake_prov.ssh_calls, 0)

        # Positive warm-cache hit: attaching existing inst-real-1 within fresh TTL reuses _provider_cache (0 extra list calls!)
        matched_ok, payload_ok = router.dispatch(
            "POST",
            "/api/plugins/cloud/autodl/instances/inst-real-1/slurm-attach",
            body={},
            user=admin,
        )
        self.assertTrue(matched_ok)
        self.assertTrue(payload_ok["ok"])
        self.assertEqual(fake_prov.list_calls, 1)
        self.assertEqual(fake_prov.ssh_calls, 0)

    def test_cloud_slurm_attach_bypasses_warm_cache_when_cached_instance_not_attach_ready(self) -> None:
        from rexp.hub.kernel.contracts import AuthContext
        from rexp.hub.kernel.host import PluginContext, Router
        from rexp.hub.plugins.modules.cloud import CloudModulePlugin

        class _StatefulProvider:
            id = "autodl"
            capabilities = {"slurmAttachable": True}

            def __init__(self):
                self.live_calls: list[bool] = []
                self.live_instances: list[dict] = []

            def is_configured(self) -> bool:
                return True

            def list_instances(self, *, force_refresh: bool = False):
                self.live_calls.append(bool(force_refresh))
                return {
                    "configured": True,
                    "provider": "autodl",
                    "instances": list(self.live_instances),
                }

        prov = _StatefulProvider()
        fake_mgr = mock.MagicMock()
        fake_mgr.enabled = True
        fake_mgr.attach.return_value = {"ok": True, "nodeName": "cloud-fresh-1"}
        mod = CloudModulePlugin(slurm_manager=fake_mgr, fresh_ttl_s=60.0)
        router = Router()

        ctx = mock.MagicMock(spec=PluginContext)
        ctx.host = mock.MagicMock()
        ctx.host.providers = {"autodl": {"plugin": prov}}
        ctx.host.is_module_enabled.return_value = True
        ctx.get_provider.side_effect = lambda pid: prov if pid == "autodl" else None
        ctx.get_plugin_config.return_value = {}
        ctx.event_bus = None
        ctx.store = mock.MagicMock()
        mod.register_routes(router, ctx)
        admin = AuthContext(user_id="admin", name="admin", role="admin", strategy="test")

        # Live provider reports a freshly running GPU instance with SSH host
        prov.live_instances = [
            {
                "id": "inst-1",
                "status": "running",
                "nonGpuMode": False,
                "gpuName": "RTX 4090",
                "gpuCount": 1,
                "ssh": {"host": "198.51.100.55", "port": 2222, "user": "root"},
            }
        ]

        # Seed warm cache with 3 non-ready snapshots: stopped, non-GPU, and missing ssh.host
        for stale_snapshot in (
            {"id": "inst-1", "status": "stopped", "gpuName": "RTX 4090", "gpuCount": 1, "ssh": {"host": "198.51.100.55"}},
            {"id": "inst-1", "status": "running", "nonGpuMode": True, "gpuName": "RTX 4090", "gpuCount": 1, "ssh": {"host": "198.51.100.55"}},
            {"id": "inst-1", "status": "running", "gpuName": "RTX 4090", "gpuCount": 1, "ssh": {}},
        ):
            mod._provider_cache["autodl"] = {
                "ts": time.monotonic(),
                "snapshotStartedAtMs": int(time.time() * 1000),
                "instances": [stale_snapshot],
                "state": {"configured": True, "enabled": True},
                "configured": True,
            }
            calls_before = len(prov.live_calls)
            matched, payload = router.dispatch(
                "POST",
                "/api/plugins/cloud/autodl/instances/inst-1/slurm-attach",
                body={},
                user=admin,
            )
            self.assertTrue(matched)
            self.assertTrue(payload["ok"])
            self.assertEqual(len(prov.live_calls), calls_before + 1)
            self.assertTrue(prov.live_calls[-1])

    def test_autodl_wallet_ttl_cache_timeout_and_refresh(self) -> None:
        from rexp.hub.plugins.providers.autodl import AutoDLProvider

        calls: list[str] = []

        def fake_http(url, *, method="GET", headers=None, body=None, timeout_s=12.0):
            calls.append(url)
            if url.endswith("/api/v1/wallet"):
                return {"code": "Success", "data": {"assets": 125000}}
            return {"code": "Success", "data": {}}

        prov = AutoDLProvider(web_token="tok_web", http_client=fake_http, wallet_cache_ttl_s=30.0)
        self.assertEqual(prov.timeout_s, 12.0)

        w1 = prov.get_wallet()
        self.assertEqual(w1["balance"], 125.0)
        self.assertEqual(len(calls), 1)

        # Cached hit
        w2 = prov.get_wallet()
        self.assertEqual(w2["balance"], 125.0)
        self.assertEqual(len(calls), 1)

        # force_refresh bypasses cache
        prov.get_wallet(force_refresh=True)
        self.assertEqual(len(calls), 2)

        # power_action invalidates wallet cache
        prov.power_action("inst-1", "off", tier="standard")
        prov.get_wallet()
        self.assertEqual(len(calls), 4)


class TestHubClientCliAndMcpParity(unittest.TestCase):
    def setUp(self) -> None:
        self.requests_seen: list[tuple[str, str, str | None]] = []
        self.patch_bodies: list[tuple[str, dict]] = []
        self.allow_no_auth_api_me = False
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send(self, status: int, body: dict):
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                auth = self.headers.get("Authorization")
                parent.requests_seen.append(("GET", self.path, auth))
                if self.path == "/api/me":
                    if auth == "Bearer rexp_valid_key" or self.headers.get("X-Forwarded-User") == "alice":
                        self._send(200, {"user": {"id": "alice", "username": "alice", "role": "writer"}, "authStrategy": "forward-auth"})
                    elif parent.allow_no_auth_api_me:
                        self._send(200, {"user": {"id": "local", "username": "local", "role": "admin"}, "authStrategy": "none"})
                    else:
                        self._send(200, {"user": None, "authStrategy": "forward-auth"})
                    return
                if self.path == "/api/plugins/monitor/snapshot":
                    if auth == "Bearer rexp_valid_key" or self.headers.get("X-Forwarded-User") == "alice" or parent.allow_no_auth_api_me:
                        self._send(200, {"nodes": [{"id": "node-a"}], "summary": {"totalGpus": 4}})
                    else:
                        self._send(401, {"error": "Unauthorized"})
                    return
                if self.path == "/api/v1/hub/auth/me":
                    if auth == "Bearer legacy_tok":
                        self._send(200, {"username": "legacy_user", "role": "admin"})
                    else:
                        self._send(401, {"error": "Legacy session token required"})
                    return
                if self.path.startswith("/api/v1/hub/overview"):
                    if auth == "Bearer legacy_tok":
                        self._send(200, {"legacy": True, "nodes": []})
                    else:
                        self._send(401, {"error": "Legacy session token required"})
                    return
                if self.path == "/api/v1/hub/users":
                    self._send(401, {"error": "Admin session required"})
                    return
                if self.path.startswith("/api/plugins/jobs/capabilities"):
                    self._send(
                        200,
                        {
                            "partitions": ["zone-a"],
                            "nodes": [
                                {
                                    "name": "node-a",
                                    "state": ["IDLE"],
                                    "availableGpus": 2,
                                    "gpusTotal": 4,
                                    "gpuTypes": {"a100": 4},
                                }
                            ],
                        },
                    )
                    return
                if self.path == "/api/plugins/jobs/list":
                    self._send(200, {"jobs": [{"jobId": "101", "state": "RUNNING", "user": "alice", "partition": "zone-a", "nodes": "node-a", "name": "train"}]})
                    return
                if self.path.startswith("/api/plugins/jobs/history"):
                    self._send(200, {"jobs": [{"jobId": "100", "state": "COMPLETED", "user": "alice", "exitCode": "0:0", "name": "eval"}]})
                    return
                if self.path.startswith("/api/plugins/jobs/101/logs"):
                    self._send(200, {"jobId": "101", "stream": "stdout", "content": "epoch 1 loss=0.42\n"})
                    return
                if self.path.startswith("/api/plugins/jobs/102/logs"):
                    self._send(200, {"jobId": "102", "stream": "stdout", "content": "", "warning": "Log file not yet created"})
                    return
                self._send(404, {"error": "Not found"})

            def do_PATCH(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw.strip() else {}
                auth = self.headers.get("Authorization")
                parent.requests_seen.append(("PATCH", self.path, auth))
                parent.patch_bodies.append((self.path, body))
                if self.path == "/api/plugins/jobs/101":
                    self._send(200, {"ok": True, "jobId": "101", "updated": body})
                    return
                self._send(404, {"error": "Not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw.strip() else {}
                auth = self.headers.get("Authorization")
                parent.requests_seen.append(("POST", self.path, auth))
                if self.path == "/api/plugins/jobs/101/cancel":
                    if body.get("onlyIfOwnPending"):
                        self._send(409, {"error": "Running job requires explicit confirmation", "code": "CONFIRMATION_REQUIRED"})
                    else:
                        self._send(200, {"ok": True, "jobId": "101"})
                    return
                self._send(404, {"error": "Not found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_hub_client_me_and_overview_support_api_key_forward_auth_and_legacy(self) -> None:
        from rexp.hub.client import HubClient, HubClientError

        # 1. Personal API Key (`rexp_*`) -> /api/me and /api/plugins/monitor/snapshot
        api_client = HubClient(base_url=self.base_url, token="rexp_valid_key")
        me_res = api_client.me()
        self.assertEqual(me_res["user"]["username"], "alice")
        ov_res = api_client.overview()
        self.assertEqual(ov_res["nodes"][0]["id"], "node-a")

        # 2. Invalid Personal API Key -> clean 401 HubClientError
        bad_client = HubClient(base_url=self.base_url, token="rexp_bad_key")
        with self.assertRaises(HubClientError) as cm:
            bad_client.me()
        self.assertEqual(cm.exception.status, 401)

        # 3. forward-auth headers -> /api/me and /api/plugins/monitor/snapshot
        fa_client = HubClient(base_url=self.base_url, token="", extra_headers={"X-Forwarded-User": "alice"})
        self.assertEqual(fa_client.me()["user"]["username"], "alice")
        self.assertEqual(fa_client.overview()["summary"]["totalGpus"], 4)

        # 4. Legacy session token -> /api/v1/hub/* untouched
        leg_client = HubClient(base_url=self.base_url, token="legacy_tok")
        self.assertEqual(leg_client.me()["username"], "legacy_user")
        self.assertTrue(leg_client.overview()["legacy"])

        # 5. Revoked/invalid legacy token MUST raise 401 even if /api/me returns 200 (no-auth Hub)
        self.allow_no_auth_api_me = True
        try:
            revoked_leg = HubClient(base_url=self.base_url, token="revoked_legacy_tok")
            with self.assertRaises(HubClientError) as cm_me:
                revoked_leg.me()
            self.assertEqual(cm_me.exception.status, 401)
            with self.assertRaises(HubClientError) as cm_ov:
                revoked_leg.overview()
            self.assertEqual(cm_ov.exception.status, 401)
        finally:
            self.allow_no_auth_api_me = False

    def test_cli_catches_hub_client_error_without_traceback_and_runs_slurm_subcommands(self) -> None:
        from rexp.cli.hub import hub_app

        runner = CliRunner()
        env_bad = {"REXP_HUB_URL": self.base_url, "REXP_API_KEY": "rexp_bad_key", "REXP_HUB_TOKEN": ""}
        for args in (["me"], ["overview"], ["user-list"]):
            res = runner.invoke(hub_app, args, env=env_bad)
            self.assertEqual(res.exit_code, 1, f"Expected exit 1 for {args}: {res.output}")
            self.assertIn("Error:", res.output)
            self.assertNotIn("Traceback (most recent call last)", res.output)

        env_ok = {"REXP_HUB_URL": self.base_url, "REXP_API_KEY": "rexp_valid_key", "REXP_HUB_TOKEN": ""}
        res_me = runner.invoke(hub_app, ["me"], env=env_ok)
        self.assertEqual(res_me.exit_code, 0, res_me.output)
        self.assertEqual(json.loads(res_me.output)["user"]["username"], "alice")

        # New `rexp hub slurm` subcommands: capabilities, jobs, history, logs, cancel, update --comment
        r_cap_human = runner.invoke(hub_app, ["slurm", "capabilities", "--hub-url", self.base_url], env=env_ok)
        self.assertEqual(r_cap_human.exit_code, 0, r_cap_human.output)
        self.assertIn("state=IDLE", r_cap_human.output)
        self.assertNotIn("['IDLE']", r_cap_human.output)
        self.assertIn("gpus=2/4", r_cap_human.output)
        self.assertIn("types=a100", r_cap_human.output)

        r_cap = runner.invoke(hub_app, ["slurm", "capabilities", "--hub-url", self.base_url, "--json"], env=env_ok)
        self.assertEqual(r_cap.exit_code, 0, r_cap.output)
        self.assertEqual(json.loads(r_cap.output)["nodes"][0]["name"], "node-a")

        r_jobs = runner.invoke(hub_app, ["slurm", "jobs", "--hub-url", self.base_url], env=env_ok)
        self.assertEqual(r_jobs.exit_code, 0, r_jobs.output)
        self.assertIn("101", r_jobs.output)
        self.assertIn("RUNNING", r_jobs.output)

        r_hist = runner.invoke(hub_app, ["slurm", "history", "--limit", "10", "--hub-url", self.base_url], env=env_ok)
        self.assertEqual(r_hist.exit_code, 0, r_hist.output)
        self.assertIn("100", r_hist.output)
        self.assertIn("COMPLETED", r_hist.output)

        r_logs = runner.invoke(hub_app, ["slurm", "logs", "101", "--lines", "50", "--hub-url", self.base_url], env=env_ok)
        self.assertEqual(r_logs.exit_code, 0, r_logs.output)
        self.assertIn("epoch 1 loss=0.42", r_logs.output)

        r_logs_warn = runner.invoke(hub_app, ["slurm", "logs", "102", "--hub-url", self.base_url], env=env_ok)
        self.assertEqual(r_logs_warn.exit_code, 0, r_logs_warn.output)
        self.assertIn("Log file not yet created", r_logs_warn.output)

        r_upd = runner.invoke(
            hub_app,
            ["slurm", "update", "101", "--comment", "checkpoint-v2", "--hub-url", self.base_url, "--json"],
            env=env_ok,
        )
        self.assertEqual(r_upd.exit_code, 0, r_upd.output)
        self.assertEqual(json.loads(r_upd.output)["updated"]["comment"], "checkpoint-v2")

        # Cancel without --yes sends onlyIfOwnPending=True -> clean exit 1 on running job
        r_cancel_no_yes = runner.invoke(hub_app, ["slurm", "cancel", "101", "--hub-url", self.base_url], env=env_ok)
        self.assertEqual(r_cancel_no_yes.exit_code, 1)
        self.assertIn("Error:", r_cancel_no_yes.output)
        self.assertNotIn("Traceback", r_cancel_no_yes.output)

        # Cancel with --yes succeeds
        r_cancel_yes = runner.invoke(hub_app, ["slurm", "cancel", "101", "--yes", "--hub-url", self.base_url, "--json"], env=env_ok)
        self.assertEqual(r_cancel_yes.exit_code, 0, r_cancel_yes.output)
        self.assertTrue(json.loads(r_cancel_yes.output)["ok"])

    def test_stdio_mcp_32_tool_parity_default_and_module_entrypoint(self) -> None:
        from rexp.cli.hub import hub_app
        from rexp.hub import mcp as hub_mcp_mod
        from rexp.hub.plugins.modules import ai_mcp

        # 1. Docstring updated from "30 unified" -> "32 unified"
        self.assertIn("32 unified", ai_mcp.__doc__ or "")
        self.assertNotIn("30 unified", ai_mcp.__doc__ or "")

        # 2. run_hub_mcp defaults include_legacy=False
        sig = inspect.signature(hub_mcp_mod.run_hub_mcp)
        self.assertIs(sig.parameters["include_legacy"].default, False)

        # 3. build_hub_mcp(include_legacy=False) has exact 32-tool name & parameter signature parity with HTTP /mcp
        fm = hub_mcp_mod.build_hub_mcp(base_url=self.base_url, token="rexp_valid_key", include_legacy=False)
        stdio_names = {t.name for t in asyncio.run(fm.list_tools())}
        spec_by_name = {spec["name"]: spec for spec in ai_mcp.MCP_TOOL_SPECS}
        http_names = set(spec_by_name.keys())
        self.assertEqual(len(http_names), 32)
        self.assertEqual(stdio_names, http_names)

        for tool_name, spec in spec_by_name.items():
            tool_obj = fm._tool_manager.get_tool(tool_name)
            self.assertIsNotNone(tool_obj, f"Missing stdio MCP tool: {tool_name}")
            sig_params = inspect.signature(tool_obj.fn.__wrapped__).parameters.keys()
            spec_props = (spec.get("inputSchema") or {}).get("properties", {}).keys()
            self.assertEqual(
                sig_params,
                spec_props,
                f"Parameter mismatch for stdio MCP tool {tool_name}: {set(sig_params) ^ set(spec_props)}",
            )

        # Invoke stdio `slurm_update_job` with `comment` to ensure no TypeError and comment is forwarded
        upd_tool = fm._tool_manager.get_tool("slurm_update_job")
        upd_res = upd_tool.fn(job_id="101", comment="stdio-note")
        self.assertEqual(upd_res["updated"]["comment"], "stdio-note")

        # 4. `rexp hub mcp --help` exposes `--include-legacy` (strip Rich ANSI escapes on Linux CI)
        runner = CliRunner()
        res_help = runner.invoke(hub_app, ["mcp", "--help"])
        self.assertEqual(res_help.exit_code, 0, res_help.output)
        clean_help = re.sub(r"\x1b\[[0-9;]*m", "", res_help.output)
        self.assertIn("--include-legacy", clean_help)

        # 5. `python -m rexp.hub.mcp --help` executes cleanly via __main__
        proc = subprocess.run(
            [sys.executable, "-m", "rexp.hub.mcp", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        clean_proc_help = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)
        self.assertIn("--include-legacy", clean_proc_help)


class TestHealthReportSqlitePersistence(unittest.TestCase):
    def test_health_report_persists_across_store_restart_and_ignores_corrupt_json(self) -> None:
        from rexp.hub.kernel.store import TelemetryStore

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "telemetry.db"
            node_spec = {
                "id": "gpu-node-1",
                "name": "GPU Node 1",
                "provider": "static-ssh",
                "ssh": {"host": "198.51.100.10", "port": 22},
            }
            report = {
                "nodeId": "gpu-node-1",
                "status": "healthy",
                "checkedAt": 1735689600000,
                "gpus": [{"index": 0, "pcieStatus": "optimal"}],
                "findings": [],
            }

            store1 = TelemetryStore(sqlite_path=str(db_path), rollup_interval_s=3600)
            try:
                store1.upsert_node(node_spec)
                store1.update_health("gpu-node-1", report)
                saved = store1.get_plugin_kv("health", "health:report:gpu-node-1")
                self.assertEqual(saved["status"], "healthy")
            finally:
                store1.close()

            # Simulate Hub restart with a brand-new TelemetryStore pointing to the same SQLite DB
            store2 = TelemetryStore(sqlite_path=str(db_path), rollup_interval_s=3600)
            try:
                store2.upsert_node(node_spec)
                snap = store2.build_snapshot()
                node_snap = next(n for n in snap["nodes"] if n["id"] == "gpu-node-1")
                self.assertIsNotNone(node_snap["health"])
                self.assertEqual(node_snap["health"]["status"], "healthy")
                self.assertEqual(node_snap["health"]["checkedAt"], 1735689600000)

                # Removing node deletes persisted health report
                store2.remove_node("gpu-node-1")
                self.assertIsNone(store2.get_plugin_kv("health", "health:report:gpu-node-1"))
            finally:
                store2.close()

            # Corrupt JSON in plugin_kv must be gracefully ignored on node registration
            conn = sqlite3.connect(str(db_path))
            try:
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO plugin_kv (plugin_id, key, value_json, updated_at) VALUES (?, ?, ?, ?)",
                        ("health", "health:report:gpu-node-corrupt", "{bad-json", 1),
                    )
            finally:
                conn.close()

            store3 = TelemetryStore(sqlite_path=str(db_path), rollup_interval_s=3600)
            try:
                store3.upsert_node(
                    {
                        "id": "gpu-node-corrupt",
                        "name": "Corrupt",
                        "provider": "static-ssh",
                        "ssh": {"host": "198.51.100.11"},
                    }
                )
                snap3 = store3.build_snapshot()
                node_corrupt = next(n for n in snap3["nodes"] if n["id"] == "gpu-node-corrupt")
                self.assertIsNone(node_corrupt["health"])
            finally:
                store3.close()


class TestZonesLocalNfsExportAndResetNoop(unittest.TestCase):
    def test_probe_local_mount_detects_active_nfs_export(self) -> None:
        from rexp.hub.plugins.modules import zones

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shared_dir = root / "zone-shared"
            shared_dir.mkdir()
            (shared_dir / "models").mkdir()
            proc_exports = root / "proc_exports"
            etc_exports = root / "etc_exports"

            # 1. No exports -> directory_only (root `/`, POSIX `//`, relative continuation tokens must NOT match!)
            proc_exports.write_text("# Version 1.1\n// *(ro)\n", encoding="utf-8")
            etc_exports.write_text(
                "/ *(ro)\n// *(rw)\n198.51.100.0/24(rw,sync)\n\\\n",
                encoding="utf-8",
            )
            with (
                mock.patch.object(zones, "_PROC_NFSD_EXPORTS_PATH", str(proc_exports)),
                mock.patch.object(zones, "_ETC_EXPORTS_PATH", str(etc_exports)),
                mock.patch.object(zones.os.path, "ismount", return_value=False),
            ):
                res_dir_only = zones._probe_local_mount(str(shared_dir))
                self.assertEqual(zones._parse_nfs_export_paths(str(etc_exports)), [])
                self.assertEqual(zones._parse_nfs_export_paths(str(proc_exports)), [])
            self.assertTrue(res_dir_only["exists"])
            self.assertFalse(res_dir_only["mounted"])
            self.assertEqual(res_dir_only["health"], "directory_only")

            # 2. Exported in /proc/fs/nfsd/exports -> mounted=True, mountCheckMethod="nfs_export", health="healthy"
            proc_exports.write_text(f"# Version 1.1\n{shared_dir} 198.51.100.0/24(rw,sync)\n", encoding="utf-8")
            with (
                mock.patch.object(zones, "_PROC_NFSD_EXPORTS_PATH", str(proc_exports)),
                mock.patch.object(zones, "_ETC_EXPORTS_PATH", str(etc_exports)),
                mock.patch.object(zones.os.path, "ismount", return_value=False),
            ):
                res_proc = zones._probe_local_mount(str(shared_dir))
            self.assertTrue(res_proc["mounted"])
            self.assertEqual(res_proc["mountCheckMethod"], "nfs_export")
            self.assertEqual(res_proc["health"], "healthy")

            # 3. Parent directory exported in /etc/exports -> mounted=True, health="healthy"
            proc_exports.write_text("", encoding="utf-8")
            etc_exports.write_text(f'"{root}" *(rw,no_subtree_check)\n', encoding="utf-8")
            with (
                mock.patch.object(zones, "_PROC_NFSD_EXPORTS_PATH", str(proc_exports)),
                mock.patch.object(zones, "_ETC_EXPORTS_PATH", str(etc_exports)),
                mock.patch.object(zones.os.path, "ismount", return_value=False),
            ):
                res_etc = zones._probe_local_mount(str(shared_dir))
            self.assertTrue(res_etc["mounted"])
            self.assertEqual(res_etc["mountCheckMethod"], "nfs_export")
            self.assertEqual(res_etc["health"], "healthy")

    def test_zone_storage_reset_skips_config_rewrite_when_no_override(self) -> None:
        from rexp.hub.kernel.contracts import AuthContext
        from rexp.hub.plugins.modules.zones import ZonesModulePlugin

        mod = ZonesModulePlugin()
        ctx = mock.MagicMock()
        ctx.registry.get_plugin_config.return_value = {"zones": {"zone-b": {"mountPath": "/mnt/custom-b"}}}
        admin = AuthContext(user_id="admin", name="admin", role="admin", strategy="test")

        with mock.patch.object(mod, "_save_zones_config") as mock_save:
            res = mod.reset_zone_storage(ctx, "zone-a", admin)

        self.assertEqual(
            res,
            {"ok": True, "zone": "zone-a", "reset": False, "persisted": False},
        )
        mock_save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
