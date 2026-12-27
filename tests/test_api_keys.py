from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from starlette.testclient import TestClient
import yaml

from rexp.hub.asgi import create_hub_asgi_app
from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.store import HubStore


class TestApiKeys(unittest.TestCase):
    def test_store_api_keys_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            store = HubStore(tmp_path)
            try:
                created = store.create_api_key(
                    auth_subject="alice",
                    auth_provider="forward-auth",
                    name="MCP Laptop",
                    role="writer",
                )
                raw_key = created["apiKey"]
                self.assertTrue(raw_key.startswith("rexp_"))
                self.assertEqual(created["keyPrefix"], raw_key[:12])
                self.assertEqual(created["authSubject"], "alice")
                self.assertEqual(created["role"], "writer")
                self.assertIsNone(created["revokedAt"])

                # List returns metadata without apiKey or key_hash
                listed = store.list_api_keys(auth_subject="alice")
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["id"], created["id"])
                self.assertNotIn("apiKey", listed[0])
                self.assertNotIn("key_hash", listed[0])
                self.assertIsNone(listed[0]["lastUsedAt"])

                # Verify valid key succeeds and updates last_used_at
                verified = store.verify_api_key(raw_key)
                self.assertIsNotNone(verified)
                assert verified is not None
                self.assertEqual(verified["id"], created["id"])
                self.assertEqual(verified["auth_subject"], "alice")
                self.assertEqual(verified["role"], "writer")

                listed_after = store.list_api_keys(auth_subject="alice")
                self.assertIsNotNone(listed_after[0]["lastUsedAt"])

                # Wrong key rejected
                self.assertIsNone(store.verify_api_key("rexp_wrong_key_123456"))
                self.assertIsNone(store.verify_api_key("not_a_rexp_key"))

                # Non-owner cannot revoke another user's key
                self.assertFalse(store.revoke_api_key(created["id"], auth_subject="bob", is_admin=False))
                self.assertIsNotNone(store.verify_api_key(raw_key))

                # Owner can revoke
                self.assertTrue(store.revoke_api_key(created["id"], auth_subject="alice", is_admin=False))
                self.assertIsNone(store.verify_api_key(raw_key))

                # Admin can revoke another user's key
                bob_key = store.create_api_key(auth_subject="bob", name="Bob CLI", role="viewer")
                self.assertTrue(store.revoke_api_key(bob_key["id"], auth_subject="admin_user", is_admin=True))
                self.assertIsNone(store.verify_api_key(bob_key["apiKey"]))
            finally:
                store.close()

    def test_asgi_api_keys_routes_and_bearer_auth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub"
            hub_dir.mkdir()
            proxy_secret = "test-forward-auth-secret"
            plugins_yaml = tmp_path / "plugins.yaml"
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustProxyHeaders": True,
                                    "trustedProxies": ["127.0.0.1", "::1", "testclient"],
                                    "sharedSecretHeader": "x-rexp-proxy-secret",
                                    "sharedSecret": proxy_secret,
                                    "userHeader": "remote-user",
                                    "groupsHeader": "remote-groups",
                                    "adminGroups": ["admins"],
                                    "writerGroups": ["writers"],
                                }
                            },
                            "modules": {
                                "account-bindings": {"enabled": True},
                                "ai-mcp": {"enabled": True},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            app = create_hub_asgi_app(
                hub_dir=hub_dir,
                mock_mode=True,
                plugins_config_path=plugins_yaml,
            )

            fwd_alice = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "alice",
                "remote-name": "Alice",
                "remote-groups": "writers",
            }
            fwd_bob = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "bob",
                "remote-name": "Bob",
                "remote-groups": "viewers",
            }

            with TestClient(app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
                # Unauthenticated request rejected
                resp = client.get("/api/plugins/account-bindings/api-keys")
                self.assertEqual(resp.status_code, 401)

                # Alice creates a key via forward-auth
                resp = client.post(
                    "/api/plugins/account-bindings/api-keys",
                    headers=fwd_alice,
                    json={"name": "Claude Code MCP"},
                )
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertTrue(data["ok"])
                key_obj = data["apiKey"]
                raw_key = key_obj["apiKey"]
                key_id = key_obj["id"]
                self.assertTrue(raw_key.startswith("rexp_"))
                self.assertEqual(key_obj["role"], "writer")

                # Bearer auth works on /api/plugins/account-bindings/api-keys
                bearer = {"Authorization": f"Bearer {raw_key}"}
                resp = client.get("/api/plugins/account-bindings/api-keys", headers=bearer)
                self.assertEqual(resp.status_code, 200)
                listed = resp.json()["apiKeys"]
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["id"], key_id)
                self.assertNotIn("apiKey", listed[0])

                # Bearer auth works on /api/me
                resp = client.get("/api/me", headers=bearer)
                self.assertEqual(resp.status_code, 200)
                me = resp.json()
                self.assertEqual(me["user"]["id"], "alice")
                self.assertEqual(me["user"]["role"], "writer")
                self.assertEqual(me["user"]["strategy"], "api-key")

                # Bearer auth works on /mcp (initialize JSON-RPC)
                mcp_resp = client.post(
                    "/mcp",
                    headers={
                        "Authorization": f"Bearer {raw_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "unittest", "version": "1.0"},
                        },
                    },
                )
                self.assertEqual(mcp_resp.status_code, 200)

                # Wrong Bearer key rejected on /mcp
                bad_mcp = client.post(
                    "/mcp",
                    headers={
                        "Authorization": "Bearer rexp_invalid_token_0000",
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {}},
                )
                self.assertEqual(bad_mcp.status_code, 401)

                # Bob cannot revoke Alice's key
                resp = client.delete(f"/api/plugins/account-bindings/api-keys/{key_id}", headers=fwd_bob)
                self.assertEqual(resp.status_code, 404)

                # Alice revokes her own key
                resp = client.delete(f"/api/plugins/account-bindings/api-keys/{key_id}", headers=fwd_alice)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json(), {"ok": True, "revoked": True})

                # Revoked key is rejected on both /api/* and /mcp
                self.assertEqual(client.get("/api/plugins/account-bindings/api-keys", headers=bearer).status_code, 401)
                self.assertEqual(
                    client.post(
                        "/mcp",
                        headers={
                            "Authorization": f"Bearer {raw_key}",
                            "Content-Type": "application/json",
                            "Accept": "application/json, text/event-stream",
                        },
                        json={"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}},
                    ).status_code,
                    401,
                )

    def test_api_keys_security_hardening_and_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub"
            hub_dir.mkdir()
            proxy_secret = "test-hardening-secret"
            plugins_yaml = tmp_path / "plugins.yaml"
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustProxyHeaders": True,
                                    "trustedProxies": ["127.0.0.1", "::1"],
                                    "sharedSecretHeader": "x-rexp-proxy-secret",
                                    "sharedSecret": proxy_secret,
                                    "userHeader": "remote-user",
                                    "groupsHeader": "remote-groups",
                                    "adminGroups": ["admins"],
                                    "writerGroups": ["writers"],
                                }
                            },
                            "modules": {
                                "account-bindings": {"enabled": True},
                                "ai-mcp": {"enabled": True},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            # 1. hub_dir=None with external kernel whose plugin_host has hub_store
            store = HubStore(hub_dir)
            kernel = create_hub_kernel(
                mock_mode=True,
                plugins_config_path=plugins_yaml,
                hub_store=store,
            )
            app = create_hub_asgi_app(hub_dir=None, kernel=kernel, mock_mode=True)

            fwd_viewer = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "carol",
                "remote-groups": "viewers",
            }

            try:
                with TestClient(app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
                    # Invalid names rejected (non-string, empty, >64 chars, control chars)
                    for bad_name in [123, "", "   ", "a" * 65, "bad\nname", "bad\rname", "bad\x00name"]:
                        resp = client.post(
                            "/api/plugins/account-bindings/api-keys",
                            headers=fwd_viewer,
                            json={"name": bad_name},
                        )
                        self.assertEqual(resp.status_code, 400, f"Expected 400 for name={bad_name!r}, got {resp.status_code}")

                    # Viewer cannot mint admin key (even if body includes role="admin")
                    resp = client.post(
                        "/api/plugins/account-bindings/api-keys",
                        headers=fwd_viewer,
                        json={"name": "Viewer Key", "role": "admin"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    key_data = resp.json()["apiKey"]
                    self.assertEqual(key_data["role"], "viewer")
                    raw_key = key_data["apiKey"]

                    # Case-insensitive bearer scheme works (also proves hub_dir=None resolves store via plugin_host)
                    for scheme in ("bearer", "BEARER", "Bearer"):
                        r = client.get("/api/me", headers={"Authorization": f"{scheme} {raw_key}"})
                        self.assertEqual(r.status_code, 200)
                        self.assertEqual(r.json()["user"]["id"], "carol")
                        self.assertEqual(r.json()["user"]["role"], "viewer")

                    # Nested API key minting is blocked (403)
                    r_nested = client.post(
                        "/api/plugins/account-bindings/api-keys",
                        headers={"Authorization": f"Bearer {raw_key}"},
                        json={"name": "Nested Key"},
                    )
                    self.assertEqual(r_nested.status_code, 403)

                    # link-legacy via API key is blocked (403)
                    r_legacy = client.post(
                        "/api/plugins/auth/link-legacy",
                        headers={"Authorization": f"Bearer {raw_key}"},
                        json={"legacyUsername": "old_carol", "password": "secret"},
                    )
                    self.assertEqual(r_legacy.status_code, 403)

                    # Fail-closed auth guard prevents Bearer API key bypass
                    with kernel.plugin_host._auth_lock:
                        kernel.plugin_host._auth_fail_closed_reason = "simulated auth failure"
                    try:
                        self.assertTrue(kernel.plugin_host.is_auth_fail_closed)
                        r_fc = client.get("/api/me", headers={"Authorization": f"Bearer {raw_key}"})
                        self.assertEqual(r_fc.status_code, 401)
                    finally:
                        with kernel.plugin_host._auth_lock:
                            kernel.plugin_host._auth_fail_closed_reason = None
            finally:
                store.close()

    def test_http_api_bearer_auth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub_http"
            hub_dir.mkdir()
            proxy_secret = "http-api-secret"
            plugins_yaml = tmp_path / "plugins_http.yaml"
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "forward-auth"},
                        "plugins": {
                            "auth": {
                                "forward-auth": {
                                    "enabled": True,
                                    "trustProxyHeaders": True,
                                    "trustedProxies": ["127.0.0.1", "::1"],
                                    "sharedSecretHeader": "x-rexp-proxy-secret",
                                    "sharedSecret": proxy_secret,
                                    "userHeader": "remote-user",
                                    "groupsHeader": "remote-groups",
                                    "adminGroups": ["admins"],
                                    "writerGroups": ["writers"],
                                }
                            },
                            "modules": {
                                "account-bindings": {"enabled": True},
                                "ai-mcp": {"enabled": True},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            seed = HubStore(hub_dir)
            try:
                created = seed.create_api_key(auth_subject="dave", name="HTTP API Key", role="writer")
                raw_key = created["apiKey"]
            finally:
                seed.close()

            server = make_hub_server(
                hub_dir,
                host="127.0.0.1",
                port=0,
                mock_mode=True,
                plugins_config_path=plugins_yaml,
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                # Case-insensitive bearer on /api/me via http_api.py
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/me",
                    headers={"Authorization": f"bearer {raw_key}"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(payload["user"]["id"], "dave")
                    self.assertEqual(payload["user"]["role"], "writer")
                    self.assertEqual(payload["user"]["strategy"], "api-key")

                # Bearer works on /mcp via http_api.py (initialize JSON-RPC)
                mcp_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/mcp",
                    data=json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": {},
                                "clientInfo": {"name": "unittest", "version": "1.0"},
                            },
                        }
                    ).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {raw_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(mcp_req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    mcp_data = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("result", mcp_data)

                # Invalid bearer rejected with 401
                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/me",
                    headers={"Authorization": "Bearer rexp_bad_key"},
                )
                with self.assertRaises(urllib.error.HTTPError) as exc_info:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(exc_info.exception.code, 401)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
