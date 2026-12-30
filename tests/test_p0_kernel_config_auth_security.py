"""Comprehensive regression tests for Kernel, Config, Auth, Security, SSE, and Store hardening."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import socket
import stat
import tempfile
import threading
import unittest
from unittest import mock
import yaml

from rexp.hub.http_api import _is_host_allowed, make_hub_server
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import AuthContext
from rexp.hub.kernel.registry import PluginRegistry, resolve_secret_value
from rexp.hub.kernel.sse import SseCapacityError, SseHub
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.auth.forward_auth import ForwardAuthPlugin
from rexp.hub.plugins.modules import account_bindings as ab_mod
from rexp.hub.plugins.modules.jobs import get_stage_store
from rexp.hub.store import HubStore


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestP0KernelConfigAuthSecurity(unittest.TestCase):
    def test_1_config_authoritative_reload_and_runtime_overrides_strip_secrets(self) -> None:
        """--config is authoritative: ignores ~/.config/rexp/plugins.yaml, reloads from disk, saves only non-secret non-auth delta."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "home"
            shadow_dir = fake_home / ".config" / "rexp"
            shadow_dir.mkdir(parents=True)
            shadow_path = shadow_dir / "plugins.yaml"
            shadow_path.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "none"},
                        "plugins": {"modules": {"monitor": {"stallThresholdMinutes": 999}}},
                    }
                ),
                encoding="utf-8",
            )

            cfg_path = root / "hub-config.yaml"
            overlay_path = root / "runtime-overrides.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "monitoring": {"standbyGraceMs": 12000},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "sharedSecret": "top-secret-proxy-token",
                                    "trustedProxies": ["127.0.0.1/32"],
                                }
                            },
                            "modules": {
                                "monitor": {"enabled": True, "stallThresholdMinutes": 25},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch.dict(os.environ, {"HOME": str(fake_home), "USERPROFILE": str(fake_home)}, clear=False):
                os.environ.pop("REXP_PLUGINS_CONFIG", None)
                os.environ.pop("XDG_CONFIG_HOME", None)
                reg = PluginRegistry(base_config_path=cfg_path, runtime_overrides_path=overlay_path)

                # Must NOT be shadowed by ~/.config/rexp/plugins.yaml
                self.assertEqual(reg.get_manifest()["auth"]["strategy"], "forward-auth")
                self.assertEqual(reg.get_plugin_config("modules", "monitor")["stallThresholdMinutes"], 25)
                self.assertEqual(
                    reg.get_plugin_config("auth", "forward-auth")["sharedSecret"],
                    "top-secret-proxy-token",
                )

                # Save writes ONLY non-secret, non-auth delta to runtime-overrides.yaml
                reg.set_plugin_config(
                    "modules",
                    "monitor",
                    {"stallThresholdMinutes": 40, "apiToken": "never-persist-me"},
                    persist=True,
                )
                self.assertTrue(overlay_path.exists())
                saved_raw = overlay_path.read_text(encoding="utf-8")
                self.assertNotIn("top-secret-proxy-token", saved_raw)
                self.assertNotIn("never-persist-me", saved_raw)
                saved_doc = yaml.safe_load(saved_raw) or {}
                self.assertNotIn("auth", saved_doc)
                self.assertNotIn("auth", saved_doc.get("plugins") or {})
                self.assertEqual(saved_doc["plugins"]["modules"]["monitor"]["stallThresholdMinutes"], 40)

                # Update --config on disk and reload -> re-reads --config
                cfg_path.write_text(
                    yaml.safe_dump(
                        {
                            "schemaVersion": 1,
                            "auth": {"strategy": "forward-auth"},
                            "monitoring": {"standbyGraceMs": 33000},
                            "plugins": {
                                "auth": {
                                    "forward-auth": {
                                        "enabled": True,
                                        "sharedSecret": "rotated-secret-value",
                                        "trustedProxies": ["127.0.0.1/32"],
                                    }
                                },
                                "modules": {"monitor": {"enabled": True, "stallThresholdMinutes": 15}},
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                st = reg.reload()
                self.assertTrue(st["valid"])
                self.assertEqual(
                    reg.get_plugin_config("auth", "forward-auth")["sharedSecret"],
                    "rotated-secret-value",
                )
                self.assertEqual(reg.get_manifest()["monitoring"]["standbyGraceMs"], 33000)

    def test_2_non_downgrading_reload_invariant_on_missing_config_or_default_yaml(self) -> None:
        """If a previously loaded default plugins.yaml or --config disappears, POST /api/plugins/reload returns 422 ok=false and keeps forward-auth."""
        admin = AuthContext(user_id="admin", name="Admin", role="admin")

        # (a) Default ~/.config/rexp/plugins.yaml disappears
        with tempfile.TemporaryDirectory() as td:
            fake_home = Path(td)
            default_yaml = fake_home / ".config" / "rexp" / "plugins.yaml"
            default_yaml.parent.mkdir(parents=True)
            default_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustedProxies": ["127.0.0.1/32"],
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"HOME": str(fake_home), "USERPROFILE": str(fake_home)}, clear=False):
                os.environ.pop("REXP_PLUGINS_CONFIG", None)
                os.environ.pop("XDG_CONFIG_HOME", None)
                kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
                try:
                    self.assertEqual(kernel.plugin_host.get_auth_snapshot()[0], "forward-auth")
                    default_yaml.unlink()
                    _, resp = kernel.router.dispatch("POST", "/api/plugins/reload", user=admin)
                    self.assertEqual(resp.status, 422)
                    self.assertFalse(resp.body["ok"])
                    self.assertEqual(kernel.plugin_host.get_auth_snapshot()[0], "forward-auth")
                    self.assertEqual(kernel.registry.get_manifest()["auth"]["strategy"], "forward-auth")
                finally:
                    kernel.stop()

        # (b) Authoritative --config disappears
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hub.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {"auth": {"forward-auth": {"enabled": True, "trustedProxies": ["127.0.0.1/32"]}}},
                    }
                ),
                encoding="utf-8",
            )
            kernel = create_hub_kernel(config_path=cfg_path, mock_mode=True, monitoring_mode="always")
            try:
                self.assertEqual(kernel.plugin_host.get_auth_snapshot()[0], "forward-auth")
                cfg_path.unlink()
                _, resp = kernel.router.dispatch("POST", "/api/plugins/reload", user=admin)
                self.assertEqual(resp.status, 422)
                self.assertFalse(resp.body["ok"])
                self.assertEqual(kernel.plugin_host.get_auth_snapshot()[0], "forward-auth")
            finally:
                kernel.stop()

    def test_3_secret_resolver_env_and_file_without_persisting_plaintext(self) -> None:
        """env:VAR and file:/path resolve at runtime while registry.save() never writes resolved plaintext."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sec_file = root / "proxy.secret"
            sec_file.write_text("file-secret-value-999\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"REXP_TEST_SECRET_ENV": "env-secret-value-123"}, clear=False):
                self.assertEqual(resolve_secret_value("env:REXP_TEST_SECRET_ENV"), "env-secret-value-123")
                self.assertEqual(resolve_secret_value(f"file:{sec_file}"), "file-secret-value-999")

                cfg_path = root / "hub.yaml"
                overlay_path = root / "runtime-overrides.yaml"
                cfg_path.write_text(
                    yaml.safe_dump(
                        {
                            "schemaVersion": 1,
                            "auth": {"strategy": "forward-auth"},
                            "plugins": {
                                "auth": {
                                    "forward-auth": {
                                        "enabled": True,
                                        "sharedSecret": f"file:{sec_file}",
                                        "trustedProxies": ["127.0.0.1/32"],
                                    }
                                },
                                "providers": {
                                    "autodl": {"enabled": False, "token": "env:REXP_TEST_SECRET_ENV"},
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                reg = PluginRegistry(base_config_path=cfg_path, runtime_overrides_path=overlay_path)
                self.assertEqual(
                    reg.get_plugin_config("auth", "forward-auth")["sharedSecret"],
                    "file-secret-value-999",
                )
                self.assertEqual(
                    reg.get_plugin_config("providers", "autodl")["token"],
                    "env-secret-value-123",
                )

                reg.set_plugin_config("modules", "monitor", {"stallThresholdMinutes": 22}, persist=True)
                overlay_text = overlay_path.read_text(encoding="utf-8")
                self.assertNotIn("file-secret-value-999", overlay_text)
                self.assertNotIn("env-secret-value-123", overlay_text)

    def test_4_hot_reload_refreshes_static_ssh_hosts_standby_grace_and_store_thresholds(self) -> None:
        """Hot-reload refreshes already-enabled static-ssh hosts, monitoring.standbyGraceMs, and TelemetryStore thresholds."""
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "hub.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "monitoring": {"mode": "on-demand", "standbyGraceMs": 15000},
                        "plugins": {
                            "providers": {
                                "static-ssh": {
                                    "enabled": True,
                                    "hosts": [
                                        {"id": "node-a", "name": "Node A", "host": "198.51.100.10", "user": "ops"}
                                    ],
                                },
                                "slurm-nodes": {"enabled": False},
                                "mock": {"enabled": False},
                            },
                            "collectors": {
                                "nvidia-smi": {"enabled": False},
                                "hygon-dcu": {"enabled": False},
                                "linux-cpu": {"enabled": False},
                                "win-cpu": {"enabled": False},
                                "health-probe": {"enabled": False},
                            },
                            "modules": {
                                "monitor": {"enabled": True, "stallThresholdMinutes": 30},
                                "jobs": {"enabled": True, "externalFreeMemMiB": 16384},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            kernel = create_hub_kernel(config_path=cfg_path, mock_mode=False, drain_guard_interval_s=0)
            try:
                self.assertIn("node-a", kernel.store.nodes)
                self.assertEqual(kernel.plugin_host.on_demand.standby_grace_s, 15.0)
                self.assertEqual(kernel.store.stall_threshold_ms, 30 * 60 * 1000)
                self.assertEqual(kernel.store.external_threshold.free_mem_mib, 16384.0)

                # Update hosts, standbyGraceMs, stallThresholdMinutes, and externalFreeMemMiB
                cfg_path.write_text(
                    yaml.safe_dump(
                        {
                            "schemaVersion": 1,
                            "monitoring": {"mode": "on-demand", "standbyGraceMs": 45000},
                            "plugins": {
                                "providers": {
                                    "static-ssh": {
                                        "enabled": True,
                                        "hosts": [
                                            {"id": "node-b", "name": "Node B", "host": "198.51.100.20", "user": "ops"}
                                        ],
                                    },
                                    "slurm-nodes": {"enabled": False},
                                    "mock": {"enabled": False},
                                },
                                "collectors": {
                                    "nvidia-smi": {"enabled": False},
                                    "hygon-dcu": {"enabled": False},
                                    "linux-cpu": {"enabled": False},
                                    "win-cpu": {"enabled": False},
                                    "health-probe": {"enabled": False},
                                },
                                "modules": {
                                    "monitor": {"enabled": True, "stallThresholdMinutes": 12},
                                    "jobs": {"enabled": True, "externalFreeMemMiB": 24576},
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                admin = AuthContext(user_id="admin", name="Admin", role="admin")
                _, reload_res = kernel.router.dispatch("POST", "/api/plugins/reload", user=admin)
                self.assertTrue(reload_res["ok"])
                self.assertIn("node-b", kernel.store.nodes)
                self.assertNotIn("node-a", kernel.store.nodes)
                self.assertEqual(kernel.plugin_host.on_demand.standby_grace_s, 45.0)
                self.assertEqual(kernel.store.stall_threshold_ms, 12 * 60 * 1000)
                self.assertEqual(kernel.store.external_threshold.free_mem_mib, 24576.0)
            finally:
                kernel.stop()

    def test_5_plugin_host_stop_all_stopping_barrier_prevents_collector_reattachment(self) -> None:
        """PluginHost.stop_all() sets _stopping barrier so collectors cannot re-attach during or after shutdown."""
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        host = kernel.plugin_host
        attached_handles: list[mock.MagicMock] = []
        attach_entered = threading.Event()
        release_attach = threading.Event()

        class _SlowCollector:
            id = "test-slow-col"
            name = "Slow Collector"
            version = "0.1.0"
            description = "Test collector"

            def supports(self, node: dict) -> bool:
                return True

            def attach(self, node: dict, ctx: object) -> mock.MagicMock:
                attach_entered.set()
                release_attach.wait(timeout=2.0)
                h = mock.MagicMock()
                attached_handles.append(h)
                return h

        try:
            host.register_collector(_SlowCollector())
            host.registry.set_plugin_config("collectors", "test-slow-col", {"enabled": True})
            host.collectors["test-slow-col"]["enabled"] = True

            node = {"id": "race-node", "name": "Race Node", "provider": "static-ssh", "status": "running"}
            host.store.upsert_node(node)

            t = threading.Thread(target=host._sync_collectors_for_node, args=(node,))
            t.start()
            self.assertTrue(attach_entered.wait(timeout=2.0))

            # Trigger stop_all while attach() is in flight
            stop_thread = threading.Thread(target=host.stop_all)
            stop_thread.start()
            # Give stop_all a moment to set _stopping
            for _ in range(50):
                if host._stopping:
                    break
                threading.Event().wait(0.01)
            self.assertTrue(host._stopping)
            release_attach.set()
            t.join(timeout=3.0)
            stop_thread.join(timeout=3.0)

            # In-flight handle must have been stopped and NEVER kept in _collector_handles
            self.assertEqual(len(attached_handles), 1)
            attached_handles[0].stop.assert_called()
            self.assertEqual(host._collector_handles, {})

            # Post-shutdown upsert_node_and_sync must NOT attach collectors
            host.upsert_node_and_sync(
                {"id": "post-stop-node", "name": "Post Stop", "provider": "static-ssh", "status": "running"}
            )
            self.assertEqual(len(attached_handles), 1)
            self.assertEqual(host._collector_handles, {})
        finally:
            kernel.stop()

    def test_6_stage_download_fail_closed_auth_before_404_and_case_insensitive_bearer(self) -> None:
        """Stage download enforces is_auth_fail_closed (401), auth-before-404 when jobs disabled, and case-insensitive 'bearer'."""
        from fastapi.testclient import TestClient
        from rexp.hub.asgi import create_hub_asgi_app

        # Test on stdlib HubHTTPServer
        with tempfile.TemporaryDirectory() as td:
            port = _free_port()
            srv = make_hub_server(
                td,
                host="127.0.0.1",
                port=port,
                mock_mode=True,
                monitoring_mode="always",
                kernel_config={
                    "schemaVersion": 1,
                    "auth": {"strategy": "forward-auth"},
                    "plugins": {
                        "auth": {
                            "forward-auth": {
                                "enabled": True,
                                "trustedProxies": ["127.0.0.1/32"],
                            }
                        }
                    },
                },
            )
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                stage_store = get_stage_store(srv._hub_kernel)
                _, st_res = srv._hub_kernel.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/stage",
                    body={"files": [{"path": "hello.txt", "content": "hi"}]},
                    user=AuthContext(user_id="alice", name="Alice", role="writer", strategy="forward-auth"),
                )
                stage_id = st_res["stageId"]
                tok = stage_store.issue_download_token(stage_id, ttl_s=300)
                dl_path = f"/api/plugins/jobs/stages/{stage_id}/download"

                def _req(headers: dict[str, str]) -> int:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        conn.request("GET", dl_path, headers=headers)
                        r = conn.getresponse()
                        r.read()
                        return r.status
                    finally:
                        conn.close()

                # Case-insensitive `bearer <token>` succeeds (200)
                self.assertEqual(_req({"Authorization": f"bearer {tok}"}), 200)
                self.assertEqual(_req({"Authorization": f"BEARER {tok}"}), 200)

                # Auth-before-404: disable jobs module -> bad token MUST still return 401, NOT 404!
                srv._hub_kernel.plugin_host.set_enabled("modules", "jobs", False)
                self.assertEqual(_req({"Authorization": "bearer rexp_stg_00000000000000000000000000000000"}), 401)
                self.assertEqual(_req({"Authorization": f"bearer {tok}"}), 404)
                srv._hub_kernel.plugin_host.set_enabled("modules", "jobs", True)

                # Fail-closed auth -> even valid stage token MUST return 401!
                srv._hub_kernel.plugin_host._auth_fail_closed_reason = "invalid_manifest"
                self.assertTrue(srv._hub_kernel.plugin_host.is_auth_fail_closed)
                self.assertEqual(_req({"Authorization": f"bearer {tok}"}), 401)
                srv._hub_kernel.plugin_host._auth_fail_closed_reason = None
            finally:
                srv.shutdown()
                srv.server_close()

        # Test parity on ASGI
        with tempfile.TemporaryDirectory() as td:
            app = create_hub_asgi_app(
                hub_dir=td,
                mock_mode=True,
                monitoring_mode="always",
                enable_legacy_api=False,
                kernel_config={
                    "schemaVersion": 1,
                    "auth": {"strategy": "forward-auth"},
                    "plugins": {
                        "auth": {
                            "forward-auth": {
                                "enabled": True,
                                "trustedProxies": ["127.0.0.1/32", "testclient"],
                            }
                        }
                    },
                },
            )
            with TestClient(app) as client:
                stage_store = get_stage_store(app.state.hub_kernel)
                _, st_res = app.state.hub_kernel.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/stage",
                    body={"files": [{"path": "hello.txt", "content": "hi"}]},
                    user=AuthContext(user_id="alice", name="Alice", role="writer", strategy="forward-auth"),
                )
                stage_id = st_res["stageId"]
                tok = stage_store.issue_download_token(stage_id, ttl_s=300)
                dl_path = f"/api/plugins/jobs/stages/{stage_id}/download"

                self.assertEqual(client.get(dl_path, headers={"Authorization": f"bearer {tok}"}).status_code, 200)
                app.state.hub_kernel.plugin_host.set_enabled("modules", "jobs", False)
                self.assertEqual(
                    client.get(dl_path, headers={"Authorization": "bearer rexp_stg_00000000000000000000000000000000"}).status_code,
                    401,
                )
                self.assertEqual(client.get(dl_path, headers={"Authorization": f"bearer {tok}"}).status_code, 404)
                app.state.hub_kernel.plugin_host.set_enabled("modules", "jobs", True)

                app.state.hub_kernel.plugin_host._auth_fail_closed_reason = "invalid_manifest"
                self.assertTrue(app.state.hub_kernel.plugin_host.is_auth_fail_closed)
                self.assertEqual(client.get(dl_path, headers={"Authorization": f"bearer {tok}"}).status_code, 401)
                app.state.hub_kernel.plugin_host._auth_fail_closed_reason = None

    def test_7_forward_auth_secret_header_fail_closed_bad_usernames_and_invalid_cidr(self) -> None:
        """ForwardAuth fails closed when sharedSecretHeader set without sharedSecret, rejects unsafe usernames, rejects invalid CIDR."""
        # 1. sharedSecretHeader set without sharedSecret -> fail closed (None)
        plugin_no_sec = ForwardAuthPlugin(
            trust_proxy_headers=True,
            trusted_proxies=("127.0.0.1/32",),
            shared_secret_header="X-My-Secret",
            shared_secret="",
            user_header="remote-user",
        )
        ctx_no_sec = plugin_no_sec.authenticate(
            {"remote-user": "alice", "x-my-secret": "anything"},
            remote_addr="127.0.0.1",
        )
        self.assertIsNone(ctx_no_sec)

        # Valid user works when configured properly
        plugin_ok = ForwardAuthPlugin(
            trust_proxy_headers=True,
            trusted_proxies=("127.0.0.1/32",),
            shared_secret_header="X-My-Secret",
            shared_secret="s3cr3t",
            user_header="remote-user",
        )
        ctx_ok = plugin_ok.authenticate(
            {"remote-user": "alice", "x-my-secret": "s3cr3t"},
            remote_addr="127.0.0.1",
        )
        self.assertIsNotNone(ctx_ok)
        self.assertEqual(ctx_ok.user_id, "alice")

        # 2. Control, bidi, '..', '/', '\\', leading '-' usernames MUST be rejected
        plugin_basic = ForwardAuthPlugin(
            trust_proxy_headers=True,
            trusted_proxies=("127.0.0.1/32",),
            user_header="remote-user",
        )
        for bad_user in (
            "-leadingdash",
            "../etc/passwd",
            "a/b",
            "a\\b",
            "alice\x00bob",
            "alice\x1fbob",
            "alice\u202ebob",
            "alice\u2066bob",
        ):
            res = plugin_basic.authenticate(
                {"remote-user": bad_user},
                remote_addr="127.0.0.1",
            )
            self.assertIsNone(res, f"ForwardAuth should reject username {bad_user!r}")

        # 3. Invalid trustedProxies CIDR rejected by PluginRegistry validation
        with tempfile.TemporaryDirectory() as td:
            bad_cfg = Path(td) / "bad-cidr.yaml"
            bad_cfg.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustedProxies": ["not-a-valid-cidr/99"],
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            reg = PluginRegistry(base_config_path=bad_cfg)
            st = reg.status()
            self.assertFalse(st["valid"])
            self.assertTrue(any(e.get("code") == "INVALID_TRUSTED_PROXY_CIDR" for e in st["errors"]))

    def test_8_x_forwarded_proto_ignored_when_untrusted_and_never_clobbers_loopback_scheme(self) -> None:
        """X-Forwarded-Proto is ignored when trustProxyHeaders=false and never overwrites loopback runtime_base_url scheme."""
        from fastapi.testclient import TestClient
        from rexp.hub.asgi import create_hub_asgi_app

        # 1. trustProxyHeaders=false -> X-Forwarded-Proto: https ignored (scheme stays http)
        app_untrusted = create_hub_asgi_app(
            mock_mode=True,
            monitoring_mode="always",
            enable_legacy_api=False,
            port=8811,
            kernel_config={
                "schemaVersion": 1,
                "plugins": {
                    "auth": {
                        "forward-auth": {
                            "enabled": False,
                            "trustProxyHeaders": False,
                            "trustedProxies": ["127.0.0.1/32", "testclient"],
                        }
                    }
                },
            },
        )
        with TestClient(app_untrusted, client=("127.0.0.1", 50000)) as client:
            r = client.get("/api/ai/config", headers={"Host": "127.0.0.1:8811", "X-Forwarded-Proto": "https"})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["mcpUrl"].startswith("http://"))
            self.assertTrue((app_untrusted.state.hub_kernel.runtime_base_url or "").startswith("http://"))

        # 2. trustProxyHeaders=true -> public URL uses https, but loopback runtime_base_url stays http!
        app_trusted = create_hub_asgi_app(
            mock_mode=True,
            monitoring_mode="always",
            enable_legacy_api=False,
            port=8812,
            kernel_config={
                "schemaVersion": 1,
                "plugins": {
                    "auth": {
                        "forward-auth": {
                            "enabled": False,
                            "trustProxyHeaders": True,
                            "trustedProxies": ["127.0.0.1/32"],
                        }
                    }
                },
            },
        )
        with TestClient(app_trusted, client=("127.0.0.1", 50001)) as client:
            r = client.get("/api/ai/config", headers={"Host": "127.0.0.1:8812", "X-Forwarded-Proto": "https"})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["mcpUrl"].startswith("https://"))
            self.assertTrue((app_trusted.state.hub_kernel.runtime_base_url or "").startswith("http://"))

    def test_9_host_allowlist_non_ascii_content_length_and_sse_capacity_503(self) -> None:
        """_is_host_allowed blocks public IPs on loopback bind; Content-Length: '²' -> 400; SseHub capacity -> 503."""
        from fastapi.testclient import TestClient
        from rexp.hub.asgi import create_hub_asgi_app

        # 1. _is_host_allowed rejects arbitrary public IP literals when bound to 127.0.0.1 (or even wildcard bind)
        self.assertFalse(_is_host_allowed(("8.8.8.8", 8800), {("127.0.0.1", None)}, allow_private_ip_literals=False))
        self.assertFalse(_is_host_allowed(("1.1.1.1", None), {("127.0.0.1", None)}, allow_private_ip_literals=True))
        self.assertTrue(_is_host_allowed(("127.0.0.1", 8800), {("127.0.0.1", None)}, allow_private_ip_literals=False))

        # 2. Non-ASCII Content-Length: '²' (\xb2 in Latin-1) returns 400 (NOT 500) on BOTH ASGI and stdlib
        import asyncio

        app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
        captured_status: list[int] = []

        async def _send_raw_non_ascii_cl() -> None:
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/mcp",
                "raw_path": b"/mcp",
                "query_string": b"",
                "headers": [
                    (b"host", b"127.0.0.1:8800"),
                    (b"content-type", b"application/json"),
                    (b"content-length", b"\xb2"),
                ],
                "client": ("127.0.0.1", 55555),
                "server": ("127.0.0.1", 8800),
            }

            async def _recv() -> dict:
                return {"type": "http.request", "body": b"{}", "more_body": False}

            async def _send(msg: dict) -> None:
                if msg.get("type") == "http.response.start":
                    captured_status.append(int(msg["status"]))

            await app(scope, _recv, _send)

        try:
            asyncio.run(_send_raw_non_ascii_cl())
            self.assertEqual(captured_status, [400])
        finally:
            app.state.hub_kernel.stop()

        with tempfile.TemporaryDirectory() as td:
            port = _free_port()
            srv = make_hub_server(td, host="127.0.0.1", port=port, mock_mode=True, monitoring_mode="always")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                    sock.sendall(
                        f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: ".encode("ascii")
                        + b"\xb2\r\nConnection: close\r\n\r\n{}"
                    )
                    raw_resp = sock.recv(4096)
                self.assertTrue(raw_resp.startswith(b"HTTP/1.1 400"), raw_resp[:120])
            finally:
                srv.shutdown()
                srv.server_close()

        # 3. SseHub capacity raises SseCapacityError -> HTTP 503 on both ASGI and stdlib
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        try:
            tiny_sse = SseHub(
                event_bus=kernel.event_bus,
                store=kernel.store,
                plugin_host=kernel.plugin_host,
                max_clients=1,
            )
            c1 = tiny_sse.subscribe()
            try:
                with self.assertRaises(SseCapacityError):
                    tiny_sse.subscribe()
            finally:
                tiny_sse.unsubscribe(c1)
                tiny_sse.close()
        finally:
            kernel.stop()

        # Verify HTTP 503 on ASGI /events when at capacity
        app_sse = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
        app_sse.state.hub_kernel.sse_hub.max_clients = 1
        held = app_sse.state.hub_kernel.sse_hub.subscribe()
        try:
            with TestClient(app_sse) as client:
                r_503 = client.get("/events")
                self.assertEqual(r_503.status_code, 503)
        finally:
            app_sse.state.hub_kernel.sse_hub.unsubscribe(held)

    def test_10_account_bindings_rate_limit_hub_user_guard_and_store_quotas_retention_perms(self) -> None:
        """link-legacy 429 after 5 failures; upsert blocks non-self Hub OS user (403); HubStore quota/revoke/prune; telemetry.db 0o600."""
        with tempfile.TemporaryDirectory() as td:
            hub_dir = Path(td)
            hub_store = HubStore(hub_dir)
            kernel = create_hub_kernel(
                mock_mode=True,
                monitoring_mode="always",
                hub_store=hub_store,
                sqlite_path=hub_dir / "telemetry.db",
                config_dict={
                    "schemaVersion": 1,
                    "auth": {"strategy": "forward-auth"},
                    "plugins": {"auth": {"forward-auth": {"enabled": True, "trustedProxies": ["127.0.0.1/32"]}}},
                },
            )
            try:
                # (a) POSIX telemetry.db 0o600 check
                db_path = hub_dir / "telemetry.db"
                self.assertTrue(db_path.exists())
                if os.name == "posix":
                    mode = stat.S_IMODE(db_path.stat().st_mode)
                    self.assertEqual(mode, 0o600)

                # (b) link-legacy rate-limits after 5 failures -> 429 on 6th attempt
                hub_store.upsert_user("legacy_alice", "CorrectPass#1234", role="member", server_username="alice_srv")
                caller = AuthContext(user_id="ext_alice", name="Ext Alice", role="writer", strategy="forward-auth")
                for attempt in range(5):
                    with self.assertRaises(Exception) as cm:
                        kernel.router.dispatch(
                            "POST",
                            "/api/plugins/auth/link-legacy",
                            body={"legacyUsername": "legacy_alice", "password": f"WrongPass{attempt}!"},
                            user=caller,
                        )
                    self.assertEqual(getattr(cm.exception, "status", None), 401)
                with self.assertRaises(Exception) as cm429:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/auth/link-legacy",
                        body={"legacyUsername": "legacy_alice", "password": "CorrectPass#1234"},
                        user=caller,
                    )
                self.assertEqual(getattr(cm429.exception, "status", None), 429)

                # (c) upsert_binding blocks non-self binding to Hub OS service user (403)
                admin = AuthContext(user_id="admin_user", name="Admin", role="admin", strategy="forward-auth")
                with mock.patch.object(ab_mod, "resolve_local_os_user", return_value="hubsvc"):
                    with self.assertRaises(Exception) as cm403:
                        kernel.router.dispatch(
                            "PUT",
                            "/api/plugins/auth/bindings",
                            body={
                                "username": "other_user",
                                "nodeId": "node-flagship",
                                "serverUsername": "hubsvc",
                            },
                            user=admin,
                        )
                    self.assertEqual(getattr(cm403.exception, "status", None), 403)
                    self.assertEqual(getattr(cm403.exception, "code", None), "PRIVILEGED_ACCOUNT_FORBIDDEN")

                # (d) HubStore API key quota (20), revoke_user_api_keys, prune_retention
                created_keys: list[str] = []
                for i in range(20):
                    rec = hub_store.create_api_key(
                        auth_subject="quota_user",
                        name=f"key-{i}",
                        role="writer",
                        auth_provider="forward-auth",
                    )
                    created_keys.append(rec["apiKey"])
                with self.assertRaises(ValueError) as cm_quota:
                    hub_store.create_api_key(
                        auth_subject="quota_user",
                        name="key-21",
                        role="writer",
                        auth_provider="forward-auth",
                    )
                self.assertIn("20", str(cm_quota.exception))

                revoked_n = hub_store.revoke_user_api_keys("quota_user", audit_actor="admin_user")
                self.assertEqual(revoked_n, 20)
                self.assertIsNone(hub_store.verify_api_key(created_keys[0], expected_provider="forward-auth"))

                # Expired sessions/tokens & old audit rows pruned by prune_retention()
                with hub_store._lock:
                    hub_store._conn.execute(
                        "INSERT INTO sessions(token_hash, username, role, kind, created_at, expires_at, revoked) VALUES(?, ?, ?, ?, ?, ?, 0)",
                        ("expired_hash", "quota_user", "writer", "web", "2020-01-01T00:00:00+00:00", "2020-01-02T00:00:00+00:00"),
                    )
                    hub_store._conn.execute(
                        "INSERT INTO audit_log(at, actor, role, action, target_node, target_run, detail) VALUES(?, ?, ?, ?, NULL, NULL, ?)",
                        ("2020-01-01T00:00:00+00:00", "old_actor", "admin", "test.old", "{}"),
                    )
                    hub_store._conn.commit()
                hub_store.prune_retention(audit_days=90)
                with hub_store._lock:
                    s_cnt = hub_store._conn.execute(
                        "SELECT COUNT(*) AS c FROM sessions WHERE token_hash = 'expired_hash'"
                    ).fetchone()["c"]
                    a_cnt = hub_store._conn.execute(
                        "SELECT COUNT(*) AS c FROM audit_log WHERE action = 'test.old'"
                    ).fetchone()["c"]
                self.assertEqual(s_cnt, 0)
                self.assertEqual(a_cnt, 0)
            finally:
                kernel.stop()
                hub_store.close()


if __name__ == "__main__":
    unittest.main()
