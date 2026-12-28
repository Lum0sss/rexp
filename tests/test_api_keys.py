from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from starlette.testclient import TestClient
import yaml

from rexp.hub.asgi import create_hub_asgi_app
from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.host import authenticate_hub_request
from rexp.hub.kernel.store import TelemetryStore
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

                # OPTIONS /mcp includes Accept in Access-Control-Allow-Headers (parity with asgi.py)
                opt_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/mcp",
                    method="OPTIONS",
                )
                with urllib.request.urlopen(opt_req, timeout=5) as opt_resp:
                    self.assertEqual(opt_resp.status, 204)
                    allow_hdrs = {
                        h.strip()
                        for h in (opt_resp.headers.get("Access-Control-Allow-Headers") or "").split(",")
                        if h.strip()
                    }
                    self.assertIn("Accept", allow_hdrs)
                    self.assertIn("Authorization", allow_hdrs)

                # HEAD /api/stream accepts Bearer API key via hub_store=store
                sse_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/stream",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    method="HEAD",
                )
                with urllib.request.urlopen(sse_req, timeout=5) as sse_resp:
                    self.assertEqual(sse_resp.status, 200)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_store_migration_defaults_atomic_audit_and_decoupled_last_used(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            db_path = tmp_path / "hub.db"

            # Seed legacy user_api_keys table WITHOUT expires_at column
            conn = sqlite3.connect(str(db_path))
            try:
                conn.executescript(
                    """
                    CREATE TABLE user_api_keys (
                        id TEXT PRIMARY KEY,
                        auth_subject TEXT NOT NULL,
                        auth_provider TEXT NOT NULL DEFAULT 'forward-auth',
                        name TEXT NOT NULL,
                        key_prefix TEXT NOT NULL,
                        key_hash TEXT NOT NULL UNIQUE,
                        role TEXT NOT NULL DEFAULT 'writer',
                        created_at TEXT NOT NULL,
                        last_used_at TEXT,
                        revoked_at TEXT
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

            store = HubStore(tmp_path)
            try:
                cols = {
                    row["name"]
                    for row in store._conn.execute("PRAGMA table_info(user_api_keys)").fetchall()
                }
                self.assertIn("expires_at", cols)

                # Default role is least-privilege "viewer"
                default_key = store.create_api_key(auth_subject="alice", name="Default Role Key")
                self.assertEqual(default_key["role"], "viewer")
                self.assertIsNone(default_key["expiresAt"])

                # Invalid names (C0, DEL, C1, Unicode bidi) rejected
                for bad_name in [
                    "bad\x7fdel",
                    "bad\x80c1",
                    "bad\x9fc1",
                    "bad\u202erlo",
                    "bad\u202alre",
                    "bad\u2066lri",
                    "bad\u2069pdi",
                    "bad\u200elrm",
                    "bad\u200frlm",
                ]:
                    with self.assertRaises(ValueError):
                        store.create_api_key(auth_subject="alice", name=bad_name)

                # Disallowed providers and expires_in_days rejected
                for bad_prov in ("none", "api-key", "BAD PROVIDER!"):
                    with self.assertRaises(ValueError):
                        store.create_api_key(auth_subject="alice", auth_provider=bad_prov, name="Bad Prov")
                for bad_exp in (0, -5, 366, True, False, "7", 7.5):
                    with self.assertRaises(ValueError):
                        store.create_api_key(
                            auth_subject="alice",
                            name="Bad Exp",
                            expires_in_days=bad_exp,  # type: ignore[arg-type]
                        )

                # Expiring key and provider isolation
                exp_key = store.create_api_key(
                    auth_subject="alice",
                    auth_provider="forward-auth",
                    name="Expiring Key",
                    role="writer",
                    expires_in_days=7,
                    audit_actor="alice",
                )
                self.assertIsNotNone(exp_key["expiresAt"])
                oidc_key = store.create_api_key(
                    auth_subject="alice",
                    auth_provider="oidc",
                    name="OIDC Key",
                    role="writer",
                )

                # list_api_keys strips auth_subject, filters by auth_provider, includes expiresAt & authSubject
                fa_keys = store.list_api_keys(auth_subject="  alice  ", auth_provider="forward-auth")
                self.assertEqual({k["id"] for k in fa_keys}, {default_key["id"], exp_key["id"]})
                self.assertTrue(all(k["authSubject"] == "alice" for k in fa_keys))
                self.assertTrue(all("expiresAt" in k for k in fa_keys))

                # Provider mismatch rejected by verify_api_key
                self.assertIsNone(store.verify_api_key(oidc_key["apiKey"], expected_provider="forward-auth"))
                self.assertIsNotNone(store.verify_api_key(oidc_key["apiKey"], expected_provider="oidc"))

                # Expired key rejected by verify_api_key
                past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(timespec="seconds")
                with store._lock:
                    store._conn.execute(
                        "UPDATE user_api_keys SET expires_at = ? WHERE id = ?",
                        (past_iso, exp_key["id"]),
                    )
                    store._conn.commit()
                self.assertIsNone(store.verify_api_key(exp_key["apiKey"], expected_provider="forward-auth"))

                # Atomic audit: create logged, and revoke logged ONLY ONCE on idempotent repeats
                audits = store.list_audit(limit=50)
                create_audits = [a for a in audits if a["action"] == "auth.api_key.create"]
                self.assertEqual(len(create_audits), 3)

                self.assertTrue(store.revoke_api_key(default_key["id"], auth_subject="alice", is_admin=False))
                self.assertTrue(store.revoke_api_key(default_key["id"], auth_subject="alice", is_admin=False))
                revoke_audits = [
                    a
                    for a in store.list_audit(limit=50)
                    if a["action"] == "auth.api_key.revoke" and (a.get("detail") or {}).get("keyId") == default_key["id"]
                ]
                self.assertEqual(len(revoke_audits), 1)

                # Decoupled last_used_at write tolerates sqlite3.OperationalError without failing auth
                fresh = store.create_api_key(auth_subject="bob", auth_provider="forward-auth", name="Busy Test")
                with mock.patch("rexp.hub.store.sqlite3.connect", side_effect=sqlite3.OperationalError("database is locked")):
                    verified = store.verify_api_key(fresh["apiKey"], expected_provider="forward-auth")
                self.assertIsNotNone(verified)
                assert verified is not None
                self.assertEqual(verified["auth_subject"], "bob")
                # Verify 30s backoff was recorded
                with store._last_used_lock:
                    self.assertIn(fresh["id"], store._last_used_mono)
            finally:
                store.close()

    def test_strategy_none_provider_expiry_all_delete_module_and_ai_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)

            # Part A: auth.strategy == "none"
            none_hub = tmp_path / "hub_none"
            none_hub.mkdir()
            none_yaml = tmp_path / "plugins_none.yaml"
            none_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "auth": {"strategy": "none"},
                        "plugins": {
                            "auth": {"none": {"enabled": True}},
                            "modules": {
                                "account-bindings": {"enabled": True},
                                "ai-mcp": {"enabled": True},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            none_store = HubStore(none_hub)
            none_kernel = create_hub_kernel(mock_mode=True, plugins_config_path=none_yaml, hub_store=none_store)
            none_app = create_hub_asgi_app(hub_dir=None, kernel=none_kernel, mock_mode=True)
            try:
                with TestClient(none_app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
                    r_none = client.post(
                        "/api/plugins/account-bindings/api-keys",
                        json={"name": "Should Fail"},
                    )
                    self.assertEqual(r_none.status_code, 400)
                    self.assertEqual(r_none.json()["errorDetail"]["code"], "AUTH_REQUIRED_FOR_API_KEY")

                    r_cfg = client.get("/api/ai/config")
                    self.assertEqual(r_cfg.status_code, 200)
                    cfg = r_cfg.json()
                    self.assertFalse(cfg["authRequired"])
                    self.assertNotIn("Authorization: Bearer", cfg["clients"]["claude"])
                    self.assertNotIn("Authorization: Bearer", cfg["clients"]["skillInstall"])
                    agy_json = json.loads(cfg["clients"]["agy"])
                    self.assertNotIn("headers", agy_json["mcpServers"]["rexp"])

                # Even if NoneAuthPlugin returns None, authenticate_hub_request refuses API key under strategy="none"
                seeded = none_store.create_api_key(auth_subject="alice", auth_provider="forward-auth", name="Seeded")
                with mock.patch.object(none_kernel.plugin_host, "authenticate", return_value=None):
                    ctx = authenticate_hub_request(
                        none_kernel.plugin_host,
                        {"Authorization": f"Bearer {seeded['apiKey']}"},
                        hub_store=none_store,
                    )
                    self.assertIsNone(ctx)
            finally:
                none_kernel.stop()
                none_store.close()

            # Part B: auth.strategy == "forward-auth"
            fa_hub = tmp_path / "hub_fa"
            fa_hub.mkdir()
            proxy_secret = "p0-audit-secret"
            fa_yaml = tmp_path / "plugins_fa.yaml"
            fa_yaml.write_text(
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
            fa_store = HubStore(fa_hub)
            fa_kernel = create_hub_kernel(mock_mode=True, plugins_config_path=fa_yaml, hub_store=fa_store)
            fa_app = create_hub_asgi_app(hub_dir=None, kernel=fa_kernel, mock_mode=True)

            fwd_admin = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "admin1",
                "remote-groups": "admins",
            }
            fwd_alice = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "alice",
                "remote-groups": "writers",
            }
            fwd_bob = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "bob",
                "remote-groups": "viewers",
            }

            try:
                # Seed an OIDC key for alice to verify provider isolation
                oidc_key = fa_store.create_api_key(
                    auth_subject="alice",
                    auth_provider="oidc",
                    name="Other Provider Key",
                    role="writer",
                )

                with TestClient(fa_app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
                    # /api/ai/config reports authRequired=True and Bearer header in all snippets
                    r_cfg = client.get("/api/ai/config", headers=fwd_alice)
                    self.assertEqual(r_cfg.status_code, 200)
                    cfg = r_cfg.json()
                    self.assertTrue(cfg["authRequired"])
                    self.assertIn('Authorization: Bearer <YOUR_REXP_API_KEY>', cfg["clients"]["claude"])
                    self.assertIn("Authorization: Bearer <YOUR_REXP_API_KEY>", cfg["clients"]["codex"])
                    self.assertIn("REXP_API_KEY", cfg["clients"]["codex"])
                    self.assertIn('Authorization: Bearer <YOUR_REXP_API_KEY>', cfg["clients"]["skillInstall"])
                    agy_json = json.loads(cfg["clients"]["agy"])
                    self.assertEqual(
                        agy_json["mcpServers"]["rexp"]["headers"]["Authorization"],
                        "Bearer <YOUR_REXP_API_KEY>",
                    )

                    # Invalid expiresInDays returns 400 INVALID_EXPIRES
                    for bad_exp in (0, -1, 366, True, False, "30", 1.5):
                        r_bad = client.post(
                            "/api/plugins/account-bindings/api-keys",
                            headers=fwd_alice,
                            json={"name": "Bad Exp", "expiresInDays": bad_exp},
                        )
                        self.assertEqual(r_bad.status_code, 400, f"expected 400 for expiresInDays={bad_exp!r}")
                        self.assertEqual(r_bad.json()["errorDetail"]["code"], "INVALID_EXPIRES")

                    # Invalid C1/bidi names return 400 INVALID_NAME
                    for bad_name in ("hi\x85there", "hi\u202ethere", "hi\u2066there", "hi\u200fthere"):
                        r_bn = client.post(
                            "/api/plugins/account-bindings/api-keys",
                            headers=fwd_alice,
                            json={"name": bad_name},
                        )
                        self.assertEqual(r_bn.status_code, 400)
                        self.assertEqual(r_bn.json()["errorDetail"]["code"], "INVALID_NAME")

                    # Mint valid expiring key for Alice and non-expiring key for Bob
                    r_a = client.post(
                        "/api/plugins/account-bindings/api-keys",
                        headers=fwd_alice,
                        json={"name": "Alice Expiring", "expiresInDays": 14},
                    )
                    self.assertEqual(r_a.status_code, 200)
                    alice_key = r_a.json()["apiKey"]
                    self.assertIsNotNone(alice_key["expiresAt"])

                    r_b = client.post(
                        "/api/plugins/account-bindings/api-keys",
                        headers=fwd_bob,
                        json={"name": "Bob Key", "expiresInDays": None},
                    )
                    self.assertEqual(r_b.status_code, 200)
                    bob_key = r_b.json()["apiKey"]
                    self.assertIsNone(bob_key["expiresAt"])

                    # Provider isolation: OIDC key rejected under forward-auth (401)
                    r_oidc = client.get("/api/me", headers={"Authorization": f"Bearer {oidc_key['apiKey']}"})
                    self.assertEqual(r_oidc.status_code, 401)

                    # GET ?all=1: non-admin rejected (403), admin gets all forward-auth keys (NOT oidc)
                    self.assertEqual(
                        client.get("/api/plugins/account-bindings/api-keys?all=1", headers=fwd_alice).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.get("/api/plugins/account-bindings/api-keys?all=true", headers=fwd_bob).status_code,
                        403,
                    )
                    r_all = client.get("/api/plugins/account-bindings/api-keys?all=1", headers=fwd_admin)
                    self.assertEqual(r_all.status_code, 200)
                    all_ids = {k["id"] for k in r_all.json()["apiKeys"]}
                    self.assertEqual(all_ids, {alice_key["id"], bob_key["id"]})
                    self.assertNotIn(oidc_key["id"], all_ids)

                    # DELETE via strategy="api-key" is blocked (403 FORBIDDEN)
                    r_del_self = client.delete(
                        f"/api/plugins/account-bindings/api-keys/{alice_key['id']}",
                        headers={"Authorization": f"Bearer {alice_key['apiKey']}"},
                    )
                    self.assertEqual(r_del_self.status_code, 403)
                    self.assertEqual(r_del_self.json()["errorDetail"]["code"], "FORBIDDEN")

                    # Disabling account-bindings module rejects Bearer API keys (401)
                    fa_kernel.plugin_host.set_enabled("modules", "account-bindings", False)
                    try:
                        self.assertEqual(
                            client.get("/api/me", headers={"Authorization": f"Bearer {alice_key['apiKey']}"}).status_code,
                            401,
                        )
                        self.assertEqual(
                            client.post(
                                "/mcp",
                                headers={
                                    "Authorization": f"Bearer {alice_key['apiKey']}",
                                    "Content-Type": "application/json",
                                    "Accept": "application/json, text/event-stream",
                                },
                                json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                            ).status_code,
                            401,
                        )
                    finally:
                        fa_kernel.plugin_host.set_enabled("modules", "account-bindings", True)

                    # Re-enabled module accepts Bearer key again
                    self.assertEqual(
                        client.get("/api/me", headers={"Authorization": f"Bearer {alice_key['apiKey']}"}).status_code,
                        200,
                    )

                    # Expired key rejected with 401 over HTTP
                    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(timespec="seconds")
                    with fa_store._lock:
                        fa_store._conn.execute(
                            "UPDATE user_api_keys SET expires_at = ? WHERE id = ?",
                            (past_iso, alice_key["id"]),
                        )
                        fa_store._conn.commit()
                    self.assertEqual(
                        client.get("/api/me", headers={"Authorization": f"Bearer {alice_key['apiKey']}"}).status_code,
                        401,
                    )

                    # Missing HubStore returns 503 SERVICE_UNAVAILABLE
                    with mock.patch.object(fa_kernel.plugin_host, "get_hub_store", return_value=None):
                        r_503 = client.get("/api/plugins/account-bindings/api-keys", headers=fwd_alice)
                        self.assertEqual(r_503.status_code, 503)
                        self.assertEqual(r_503.json()["errorDetail"]["code"], "SERVICE_UNAVAILABLE")
            finally:
                fa_kernel.stop()
                fa_store.close()

    def test_authenticate_hub_request_headers_db_error_and_toctou(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub_err"
            hub_dir.mkdir()
            proxy_secret = "err-secret"
            plugins_yaml = tmp_path / "plugins_err.yaml"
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
                                }
                            },
                            "modules": {"account-bindings": {"enabled": True}},
                        },
                    }
                ),
                encoding="utf-8",
            )
            store = HubStore(hub_dir)
            kernel = create_hub_kernel(mock_mode=True, plugins_config_path=plugins_yaml, hub_store=store)
            app = create_hub_asgi_app(hub_dir=None, kernel=kernel, mock_mode=True)
            try:
                created = store.create_api_key(auth_subject="erin", auth_provider="forward-auth", name="Upper Header", role="writer")
                raw_key = created["apiKey"]

                # Case-insensitive uppercase AUTHORIZATION works
                ctx = authenticate_hub_request(
                    kernel.plugin_host,
                    {"AUTHORIZATION": f"Bearer {raw_key}"},
                    hub_store=store,
                )
                self.assertIsNotNone(ctx)
                assert ctx is not None
                self.assertEqual(ctx.user_id, "erin")

                # Explicit empty authorization header does not fall through (even with duplicate Authorization)
                self.assertIsNone(
                    authenticate_hub_request(
                        kernel.plugin_host,
                        {"authorization": "", "Authorization": f"Bearer {raw_key}"},
                        hub_store=store,
                    )
                )
                self.assertIsNone(
                    authenticate_hub_request(
                        kernel.plugin_host,
                        {"authorization": ""},
                        hub_store=store,
                    )
                )

                # DB error during verify_api_key returns 401 (never 500)
                with TestClient(app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
                    with mock.patch.object(store, "verify_api_key", side_effect=sqlite3.DatabaseError("corrupt db")):
                        with self.assertLogs("rexp.hub.kernel.host", level="WARNING"):
                            resp = client.get("/api/me", headers={"Authorization": f"Bearer {raw_key}"})
                    self.assertEqual(resp.status_code, 401)

                # TOCTOU: fail-closed flipping True during verify_api_key rejects auth
                real_verify = store.verify_api_key

                def _verify_then_fail_closed(token: str, *, expected_provider: str | None = None):
                    res = real_verify(token, expected_provider=expected_provider)
                    with kernel.plugin_host._auth_lock:
                        kernel.plugin_host._auth_fail_closed_reason = "concurrent bad reload"
                    return res

                try:
                    with mock.patch.object(store, "verify_api_key", side_effect=_verify_then_fail_closed):
                        ctx_toctou = authenticate_hub_request(
                            kernel.plugin_host,
                            {"Authorization": f"Bearer {raw_key}"},
                            hub_store=store,
                        )
                    self.assertIsNone(ctx_toctou)
                finally:
                    with kernel.plugin_host._auth_lock:
                        kernel.plugin_host._auth_fail_closed_reason = None
            finally:
                kernel.stop()
                store.close()

    def test_zone_labels_in_snapshot_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            plugins_yaml = tmp_path / "plugins_zones.yaml"
            plugins_yaml.write_text(
                yaml.safe_dump(
                    {
                        "schemaVersion": 1,
                        "plugins": {
                            "modules": {
                                "monitor": {
                                    "enabled": True,
                                    "zoneLabels": {
                                        "zone-a": "Cluster Alpha",
                                        "zone-b": "Cluster Beta",
                                        "bad\nkey": "ignored",
                                        "empty": "   ",
                                        "non-str": 123,
                                    },
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            kernel = create_hub_kernel(mock_mode=True, plugins_config_path=plugins_yaml)
            app = create_hub_asgi_app(hub_dir=None, kernel=kernel, mock_mode=True)
            try:
                snap = kernel.store.build_snapshot()
                self.assertEqual(snap["zoneLabels"], {"zone-a": "Cluster Alpha", "zone-b": "Cluster Beta"})

                with TestClient(app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
                    resp = client.get("/api/plugins/monitor/snapshot")
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.json()["zoneLabels"], {"zone-a": "Cluster Alpha", "zone-b": "Cluster Beta"})

                # Hot reload updates zoneLabels on snapshot
                plugins_yaml.write_text(
                    yaml.safe_dump(
                        {
                            "schemaVersion": 1,
                            "plugins": {
                                "modules": {
                                    "monitor": {
                                        "enabled": True,
                                        "zoneLabels": {"zone-a": "Updated Zone A"},
                                    }
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                kernel.plugin_host.reload_manifest()
                self.assertEqual(kernel.store.build_snapshot()["zoneLabels"], {"zone-a": "Updated Zone A"})
            finally:
                kernel.stop()

            # Default manifest has empty zoneLabels dict
            default_kernel = create_hub_kernel(mock_mode=True, plugins_config_path=tmp_path / "nonexistent.yaml")
            try:
                self.assertEqual(default_kernel.store.build_snapshot()["zoneLabels"], {})
            finally:
                default_kernel.stop()

    def test_telemetry_store_update_gpus_empty_poll_guard(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:")
        try:
            # 1. Node with real GPU reading: transient empty poll preserves real GPU + logs rate-limited warning
            store.upsert_node({"id": "gpu-node", "provider": "static-ssh", "name": "GPU Node", "status": "running"})
            t1 = 1_700_000_000_000
            t2 = t1 + 5_000
            store.update_gpus(
                "gpu-node",
                [{"index": 0, "uuid": "GPU-1", "name": "RTX 4090", "util": 12, "memUsedMiB": 1000, "memTotalMiB": 24576}],
                now_ms=t1,
            )
            with self.assertLogs("rexp.hub.kernel.store", level="WARNING") as cm:
                store.update_gpus("gpu-node", [], now_ms=t2)
                # Second immediate empty poll is rate-limited (no second warning)
                store.update_gpus("gpu-node", [], now_ms=t2 + 1000)
            self.assertEqual(len(cm.output), 1)
            snap = store.build_snapshot(now_ms=t2 + 1000)
            node = next(n for n in snap["nodes"] if n["id"] == "gpu-node")
            self.assertEqual(len(node["gpus"]), 1)
            self.assertEqual(node["gpus"][0]["uuid"], "GPU-1")
            self.assertEqual(node["gpuUpdatedAt"], t1)

            # 2. Node with ONLY synthetic excluded GPU placeholder: empty poll is NOT skipped
            store.upsert_node(
                {
                    "id": "excl-only-node",
                    "provider": "static-ssh",
                    "name": "Excluded Only Node",
                    "status": "running",
                    "excludedGpus": [0],
                    "excludedGpuReasons": {"0": "hardware_fault"},
                }
            )
            # Confirm runtime only contains synthetic placeholder after upsert_node
            self.assertEqual(len(store.runtime["excl-only-node"]["gpus"]), 1)
            self.assertTrue(store.runtime["excl-only-node"]["gpus"][0].get("_syntheticExcluded"))
            self.assertEqual(store.runtime["excl-only-node"]["gpuUpdatedAt"], 0)

            store.update_gpus("excl-only-node", [], now_ms=t2)
            self.assertEqual(store.runtime["excl-only-node"]["gpuUpdatedAt"], t2)
            self.assertEqual(len(store.runtime["excl-only-node"]["gpus"]), 1)
            self.assertTrue(store.runtime["excl-only-node"]["gpus"][0].get("excluded"))
        finally:
            store.close()

    def test_slurm_zone_overrides_stale_static_ssh_zone(self) -> None:
        from rexp.hub.kernel.store import TelemetryStore
        from rexp.hub.plugins.providers.slurm_nodes import _resolve_slurm_zone

        self.assertEqual(_resolve_slurm_zone(["zone-c*"], ["fp16", "zone-b"]), "zone-c")
        self.assertEqual(_resolve_slurm_zone(["gpu"], ["fp16", "zone-b"]), "zone-b")
        self.assertIsNone(_resolve_slurm_zone(["gpu"], ["fp16"]))

        with tempfile.TemporaryDirectory() as td:
            store = TelemetryStore(sqlite_path=Path(td) / "telemetry.db")
            try:
                # Static SSH host initially carries stale zone-b
                store.upsert_node(
                    {
                        "id": "node-gpu-c",
                        "provider": "static-ssh",
                        "name": "node-gpu-c",
                        "zone": "zone-b",
                        "features": ["fp16", "zone-b"],
                        "status": "running",
                    }
                )
                # Slurm reports authoritative partition zone-c
                store.update_slurm_node_state(
                    "node-gpu-c",
                    slurm_state=["IDLE"],
                    features=["fp16", "rtx2080ti", "zone-c"],
                    slurm_zone="zone-c",
                )
                snap = store.build_snapshot()
                node = next(n for n in snap["nodes"] if n["id"] == "node-gpu-c")
                self.assertEqual(node["zone"], "zone-c")
                self.assertIn("zone-c", node["features"])
                self.assertNotIn("zone-b", node["features"])

                # Subsequent static-ssh refresh with stale zone-b MUST NOT overwrite Slurm zone-c
                store.upsert_node(
                    {
                        "id": "node-gpu-c",
                        "provider": "static-ssh",
                        "name": "node-gpu-c",
                        "zone": "zone-b",
                        "features": ["fp16", "zone-b"],
                        "status": "running",
                    }
                )
                snap2 = store.build_snapshot()
                node2 = next(n for n in snap2["nodes"] if n["id"] == "node-gpu-c")
                self.assertEqual(node2["zone"], "zone-c")
                # If Slurm drops the zone-* partition (node moved to a non-zone partition), fall back to static baseZone
                store.update_slurm_node_state(
                    "node-gpu-c",
                    slurm_state=["IDLE"],
                    features=["fp16", "rtx2080ti"],
                    slurm_zone=None,
                )
                snap3 = store.build_snapshot()
                node3 = next(n for n in snap3["nodes"] if n["id"] == "node-gpu-c")
                self.assertEqual(node3["zone"], "zone-b")
            finally:
                store.close()

    def test_set_enabled_auth_fail_closed_and_preemption_cancel_borrow_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            hub_dir = tmp_path / "hub_m2a"
            hub_dir.mkdir()
            proxy_secret = "m2a-auth-and-preempt-secret"
            plugins_yaml = tmp_path / "plugins_m2a.yaml"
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
                                "preemption": {"enabled": True},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            store = HubStore(hub_dir)
            kernel = create_hub_kernel(mock_mode=True, plugins_config_path=plugins_yaml, hub_store=store)
            app = create_hub_asgi_app(hub_dir=None, kernel=kernel, mock_mode=True)

            fwd_admin = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "admin1",
                "remote-groups": "admins",
            }
            fwd_alice = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "alice",
                "remote-groups": "writers",
            }
            fwd_bob = {
                "x-rexp-proxy-secret": proxy_secret,
                "remote-user": "bob",
                "remote-groups": "writers",
            }
            try:
                with TestClient(app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
                    # 1. Mint real API key for alice
                    r_key = client.post(
                        "/api/plugins/account-bindings/api-keys",
                        headers=fwd_alice,
                        json={"name": "Alice Lifecycle Key"},
                    )
                    self.assertEqual(r_key.status_code, 200, r_key.text)
                    raw_key = r_key.json()["apiKey"]["apiKey"]
                    bearer = {"Authorization": f"Bearer {raw_key}"}

                    self.assertEqual(client.get("/api/me", headers=fwd_alice).status_code, 200)
                    self.assertEqual(client.get("/api/me", headers=bearer).status_code, 200)

                    # 2. Disabling active auth plugin via set_enabled("auth", ..., False) MUST immediately fail closed!
                    kernel.plugin_host.set_enabled("auth", "forward-auth", False)
                    self.assertTrue(kernel.plugin_host.is_auth_fail_closed)
                    self.assertEqual(client.get("/api/me", headers=fwd_alice).status_code, 401)
                    self.assertEqual(client.get("/api/me", headers=bearer).status_code, 401)
                    self.assertEqual(
                        client.post(
                            "/mcp",
                            headers={
                                **bearer,
                                "Content-Type": "application/json",
                                "Accept": "application/json, text/event-stream",
                            },
                            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                        ).status_code,
                        401,
                    )

                    # Re-enabling active auth plugin immediately restores authentication
                    kernel.plugin_host.set_enabled("auth", "forward-auth", True)
                    self.assertFalse(kernel.plugin_host.is_auth_fail_closed)
                    self.assertEqual(client.get("/api/me", headers=fwd_alice).status_code, 200)
                    self.assertEqual(client.get("/api/me", headers=bearer).status_code, 200)

                    # 3. Preemption cancel_borrow ownership enforcement
                    r_sub = client.post(
                        "/api/preemption/borrow",
                        headers=fwd_alice,
                        json={
                            "name": "alice-borrow",
                            "command": "echo hi",
                            "node": "node-flagship",
                            "gpuIndex": 3,
                        },
                    )
                    self.assertEqual(r_sub.status_code, 200, r_sub.text)
                    alice_bid = r_sub.json()["data"]["borrowId"]

                    # Bob (different writer) CANNOT cancel Alice's borrow job -> 403 FORBIDDEN
                    r_bob_deny = client.post(
                        f"/api/preemption/borrow/{alice_bid}/cancel",
                        headers=fwd_bob,
                        json={},
                    )
                    self.assertEqual(r_bob_deny.status_code, 403, r_bob_deny.text)
                    self.assertEqual(r_bob_deny.json()["errorDetail"]["code"], "FORBIDDEN")

                    # Bob CANNOT cancel brw-mock-001 (owned by 'researcher') without a matching binding -> 403
                    r_mock_deny = client.post(
                        "/api/preemption/borrow/brw-mock-001/cancel",
                        headers=fwd_bob,
                        json={},
                    )
                    self.assertEqual(r_mock_deny.status_code, 403, r_mock_deny.text)

                    # Binding bob -> researcher on node-flagship grants ownership for brw-mock-001 -> 200
                    store.upsert_user_node_binding("bob", "node-flagship", "researcher")
                    r_bind_ok = client.post(
                        "/api/preemption/borrow/brw-mock-001/cancel",
                        headers=fwd_bob,
                        json={},
                    )
                    self.assertEqual(r_bind_ok.status_code, 200, r_bind_ok.text)

                    # Alice CAN cancel her own borrow job -> 200
                    r_alice_ok = client.post(
                        f"/api/preemption/borrow/{alice_bid}/cancel",
                        headers=fwd_alice,
                        json={},
                    )
                    self.assertEqual(r_alice_ok.status_code, 200, r_alice_ok.text)

                    # Admin CAN cancel another user's borrow job (brw-mock-002 owned by researcher) -> 200
                    r_adm_ok = client.post(
                        "/api/preemption/borrow/brw-mock-002/cancel",
                        headers=fwd_admin,
                        json={},
                    )
                    self.assertEqual(r_adm_ok.status_code, 200, r_adm_ok.text)

                    # 4. Round-2 preemption: submit_borrow aligns with user_node_bindings + cancel_borrow resolves slurmNode alias
                    kernel.store.upsert_node(
                        {
                            "id": "hub-alias-flagship",
                            "name": "Alias Flagship",
                            "provider": "static-ssh",
                            "slurmNode": "node-flagship",
                            "status": "running",
                        }
                    )
                    store.upsert_user_node_binding("alice", "hub-alias-flagship", "alice_posix")

                    r_sub_bound = client.post(
                        "/api/preemption/borrow",
                        headers=fwd_alice,
                        json={
                            "name": "alice-bound-borrow",
                            "command": "echo bound",
                            "node": "node-flagship",
                            "gpuIndex": 3,
                        },
                    )
                    self.assertEqual(r_sub_bound.status_code, 200, r_sub_bound.text)
                    bound_data = r_sub_bound.json()["data"]
                    bound_user = bound_data.get("user") or (bound_data.get("job") or {}).get("user")
                    self.assertEqual(bound_user, "alice_posix", bound_data)
                    bound_bid = bound_data["borrowId"]

                    # Cancelling via Hub alias `hub-alias-flagship` matches borrow job on `node-flagship` and passes verified node!
                    r_cancel_alias = client.post(
                        f"/api/preemption/borrow/{bound_bid}/cancel",
                        headers=fwd_alice,
                        json={"node": "hub-alias-flagship"},
                    )
                    self.assertEqual(r_cancel_alias.status_code, 200, r_cancel_alias.text)
                    self.assertEqual(r_cancel_alias.json()["data"]["node"], "node-flagship")

                    # 5. P1-12 & P2-15: Multi-node distinct bindings without `node` -> 400 NODE_REQUIRED;
                    #    unbound user when bindings active -> 403 NO_NODE_BINDING;
                    #    bound user CANNOT cancel/read logs of a job owned by bare login name (no mixing!)
                    store.upsert_user_node_binding("alice", "node-main", "alice_main_posix")
                    r_ambig = client.post(
                        "/api/preemption/borrow",
                        headers=fwd_alice,
                        json={"name": "ambig-borrow", "command": "echo ambig"},
                    )
                    self.assertEqual(r_ambig.status_code, 400, r_ambig.text)
                    self.assertEqual(r_ambig.json()["errorDetail"]["code"], "NODE_REQUIRED")

                    # Specifying node="node-main" resolves to alice_main_posix -> 200
                    r_explicit_main = client.post(
                        "/api/preemption/borrow",
                        headers=fwd_alice,
                        json={"name": "main-borrow", "command": "echo main", "node": "node-main", "gpuIndex": 4},
                    )
                    self.assertEqual(r_explicit_main.status_code, 200, r_explicit_main.text)
                    main_job_data = r_explicit_main.json()["data"]
                    self.assertEqual((main_job_data.get("job") or {}).get("user"), "alice_main_posix")
                    main_bid = main_job_data["borrowId"]

                    # Owner alice can read logs & cancel her bound job on node-main
                    self.assertEqual(
                        client.get(f"/api/preemption/borrow/{main_bid}/logs", headers=fwd_alice).status_code,
                        200,
                    )
                    self.assertEqual(
                        client.post(f"/api/preemption/borrow/{main_bid}/cancel", headers=fwd_alice, json={}).status_code,
                        200,
                    )

                    # Unbound user `charlie` when bindings are active -> fail-closed 403 NO_NODE_BINDING!
                    fwd_charlie = {
                        "x-rexp-proxy-secret": proxy_secret,
                        "remote-user": "charlie",
                        "remote-groups": "writers",
                    }
                    r_unbound = client.post(
                        "/api/preemption/borrow",
                        headers=fwd_charlie,
                        json={"name": "unbound-borrow", "command": "echo nope", "node": "node-flagship", "gpuIndex": 3},
                    )
                    self.assertEqual(r_unbound.status_code, 403, r_unbound.text)
                    self.assertEqual(r_unbound.json()["errorDetail"]["code"], "NO_NODE_BINDING")

                    # P2-15: Alice now has bindings (alice_posix on flagship, alice_main_posix on main);
                    # she MUST NOT be allowed to read logs or cancel a job owned by bare login name 'alice' on node-flagship!
                    r_alice_bare_logs = client.get(
                        f"/api/preemption/borrow/{alice_bid}/logs",
                        headers=fwd_alice,
                    )
                    self.assertEqual(r_alice_bare_logs.status_code, 403, r_alice_bare_logs.text)
                    r_alice_bare_cancel = client.post(
                        f"/api/preemption/borrow/{alice_bid}/cancel",
                        headers=fwd_alice,
                        json={},
                    )
                    self.assertEqual(r_alice_bare_cancel.status_code, 403, r_alice_bare_cancel.text)
            finally:
                kernel.stop()
                store.close()


if __name__ == "__main__":
    unittest.main()
