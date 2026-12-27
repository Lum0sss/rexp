from __future__ import annotations

from pathlib import Path
import threading
import urllib.error
import urllib.request
import json
import pytest
from starlette.testclient import TestClient
import yaml

from rexp.hub.asgi import create_hub_asgi_app
from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.store import HubStore


def test_store_api_keys_lifecycle(tmp_path: Path) -> None:
    store = HubStore(tmp_path)
    try:
        created = store.create_api_key(
            auth_subject="alice",
            auth_provider="forward-auth",
            name="MCP Laptop",
            role="writer",
        )
        raw_key = created["apiKey"]
        assert raw_key.startswith("rexp_")
        assert created["keyPrefix"] == raw_key[:12]
        assert created["authSubject"] == "alice"
        assert created["role"] == "writer"
        assert created["revokedAt"] is None

        # List returns metadata without apiKey or key_hash
        listed = store.list_api_keys(auth_subject="alice")
        assert len(listed) == 1
        assert listed[0]["id"] == created["id"]
        assert "apiKey" not in listed[0]
        assert "key_hash" not in listed[0]
        assert listed[0]["lastUsedAt"] is None

        # Verify valid key succeeds and updates last_used_at
        verified = store.verify_api_key(raw_key)
        assert verified is not None
        assert verified["id"] == created["id"]
        assert verified["auth_subject"] == "alice"
        assert verified["role"] == "writer"

        listed_after = store.list_api_keys(auth_subject="alice")
        assert listed_after[0]["lastUsedAt"] is not None

        # Wrong key rejected
        assert store.verify_api_key("rexp_wrong_key_123456") is None
        assert store.verify_api_key("not_a_rexp_key") is None

        # Non-owner cannot revoke another user's key
        assert store.revoke_api_key(created["id"], auth_subject="bob", is_admin=False) is False
        assert store.verify_api_key(raw_key) is not None

        # Owner can revoke
        assert store.revoke_api_key(created["id"], auth_subject="alice", is_admin=False) is True
        assert store.verify_api_key(raw_key) is None

        # Admin can revoke another user's key
        bob_key = store.create_api_key(auth_subject="bob", name="Bob CLI", role="viewer")
        assert store.revoke_api_key(bob_key["id"], auth_subject="admin_user", is_admin=True) is True
        assert store.verify_api_key(bob_key["apiKey"]) is None
    finally:
        store.close()


def test_asgi_api_keys_routes_and_bearer_auth(tmp_path: Path) -> None:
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
        assert resp.status_code == 401

        # Alice creates a key via forward-auth
        resp = client.post(
            "/api/plugins/account-bindings/api-keys",
            headers=fwd_alice,
            json={"name": "Claude Code MCP"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        key_obj = data["apiKey"]
        raw_key = key_obj["apiKey"]
        key_id = key_obj["id"]
        assert raw_key.startswith("rexp_")
        assert key_obj["role"] == "writer"

        # Bearer auth works on /api/plugins/account-bindings/api-keys
        bearer = {"Authorization": f"Bearer {raw_key}"}
        resp = client.get("/api/plugins/account-bindings/api-keys", headers=bearer)
        assert resp.status_code == 200
        listed = resp.json()["apiKeys"]
        assert len(listed) == 1
        assert listed[0]["id"] == key_id
        assert "apiKey" not in listed[0]

        # Bearer auth works on /api/me
        resp = client.get("/api/me", headers=bearer)
        assert resp.status_code == 200
        me = resp.json()
        assert me["user"]["id"] == "alice"
        assert me["user"]["role"] == "writer"
        assert me["user"]["strategy"] == "api-key"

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
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        assert mcp_resp.status_code == 200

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
        assert bad_mcp.status_code == 401

        # Bob cannot revoke Alice's key
        resp = client.delete(f"/api/plugins/account-bindings/api-keys/{key_id}", headers=fwd_bob)
        assert resp.status_code == 404

        # Alice revokes her own key
        resp = client.delete(f"/api/plugins/account-bindings/api-keys/{key_id}", headers=fwd_alice)
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "revoked": True}

        # Revoked key is rejected on both /api/* and /mcp
        assert client.get("/api/plugins/account-bindings/api-keys", headers=bearer).status_code == 401
        assert (
            client.post(
                "/mcp",
                headers={
                    "Authorization": f"Bearer {raw_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                json={"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}},
            ).status_code
            == 401
        )


def test_api_keys_security_hardening_and_edge_cases(tmp_path: Path) -> None:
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
                assert resp.status_code == 400, f"Expected 400 for name={bad_name!r}, got {resp.status_code}"

            # Viewer cannot mint admin key (even if body includes role="admin")
            resp = client.post(
                "/api/plugins/account-bindings/api-keys",
                headers=fwd_viewer,
                json={"name": "Viewer Key", "role": "admin"},
            )
            assert resp.status_code == 200
            key_data = resp.json()["apiKey"]
            assert key_data["role"] == "viewer"
            raw_key = key_data["apiKey"]

            # Case-insensitive bearer scheme works (also proves hub_dir=None resolves store via plugin_host)
            for scheme in ("bearer", "BEARER", "Bearer"):
                r = client.get("/api/me", headers={"Authorization": f"{scheme} {raw_key}"})
                assert r.status_code == 200
                assert r.json()["user"]["id"] == "carol"
                assert r.json()["user"]["role"] == "viewer"

            # Nested API key minting is blocked (403)
            r_nested = client.post(
                "/api/plugins/account-bindings/api-keys",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"name": "Nested Key"},
            )
            assert r_nested.status_code == 403

            # link-legacy via API key is blocked (403)
            r_legacy = client.post(
                "/api/plugins/auth/link-legacy",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"legacyUsername": "old_carol", "password": "secret"},
            )
            assert r_legacy.status_code == 403

            # Fail-closed auth guard prevents Bearer API key bypass
            with kernel.plugin_host._auth_lock:
                kernel.plugin_host._auth_fail_closed_reason = "simulated auth failure"
            try:
                assert kernel.plugin_host.is_auth_fail_closed is True
                r_fc = client.get("/api/me", headers={"Authorization": f"Bearer {raw_key}"})
                assert r_fc.status_code == 401
            finally:
                with kernel.plugin_host._auth_lock:
                    kernel.plugin_host._auth_fail_closed_reason = None
    finally:
        store.close()


def test_http_api_bearer_auth(tmp_path: Path) -> None:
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
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["user"]["id"] == "dave"
            assert payload["user"]["role"] == "writer"
            assert payload["user"]["strategy"] == "api-key"

        # Invalid bearer rejected with 401
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/me",
            headers={"Authorization": "Bearer rexp_bad_key"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 401
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
