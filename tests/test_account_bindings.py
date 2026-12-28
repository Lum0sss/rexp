"""Real-I/O tests for Authelia / Forward-Auth per-node account bindings & legacy account linking.

Zero `unittest.mock`: uses real SQLite files, real pre-migration legacy schemas,
real PBKDF2-SHA256 password verification, real Uvicorn ASGI server, and real Hub HTTP server.
"""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from urllib.parse import urlencode
import yaml

import uvicorn

from rexp.hub.asgi import create_hub_asgi_app
from rexp.hub.http_api import make_hub_server
from rexp.hub.store import AccountBindingError, HubStore


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _UvicornThread:
    """Run a real Uvicorn ASGI server in a background thread."""

    def __init__(self, app, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.port = port or _free_tcp_port()
        self.config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="error",
            access_log=False,
            timeout_graceful_shutdown=2,
        )
        self.server = uvicorn.Server(self.config)
        self.server.install_signal_handlers = lambda: None  # type: ignore[assignment]
        self._thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if self.server.started:
                return
            if not self._thread.is_alive():
                raise RuntimeError("Uvicorn server thread exited prematurely")
            time.sleep(0.05)
        raise TimeoutError("Timed out waiting for Uvicorn server startup")

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(timeout=10.0)


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict | None]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        raw_body = json.dumps(body).encode("utf-8") if body is not None else None
        req_headers = dict(headers or {})
        if raw_body is not None:
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, (json.loads(raw.decode("utf-8")) if raw else None)
    finally:
        conn.close()


class TestUserNodeBindingsStoreMigrationAndCrud(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_legacy_db_additive_migration_and_backward_compatibility(self) -> None:
        hub_dir = self.root / "legacy-hub"
        hub_dir.mkdir(parents=True)
        db_path = hub_dir / "hub.db"

        # Build a genuine pre-migration SQLite DB with the exact old 5-column user_node_bindings schema.
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE users (
                username TEXT PRIMARY KEY,
                role TEXT NOT NULL DEFAULT 'member',
                password_hash TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE TABLE user_node_bindings (
                username TEXT NOT NULL,
                node_id TEXT NOT NULL,
                node_instance_id TEXT NOT NULL,
                uid INTEGER NOT NULL,
                verified_at TEXT NOT NULL,
                PRIMARY KEY (username, node_id)
            );
            INSERT INTO user_node_bindings(username, node_id, node_instance_id, uid, verified_at)
            VALUES ('bob', 'node-alpha', 'inst-alpha-01', 1005, '2026-01-10T00:00:00Z');
            INSERT INTO user_node_bindings(username, node_id, node_instance_id, uid, verified_at)
            VALUES ('alice', 'node-alpha', 'inst-alpha-01', 1000, '2026-01-10T00:00:00Z');
            """
        )
        conn.commit()
        conn.close()

        # Opening HubStore performs additive ALTER TABLE migration in-place.
        store = HubStore(hub_dir)
        try:
            cols = {
                row["name"]
                for row in store._conn.execute("PRAGMA table_info(user_node_bindings)").fetchall()
            }
            self.assertTrue({"server_username", "auth_provider", "linked_legacy_user", "updated_at"}.issubset(cols))

            # Existing rows preserved and backfilled
            legacy_row = store.get_binding("bob", "node-alpha", "inst-alpha-01")
            self.assertIsNotNone(legacy_row)
            assert legacy_row is not None
            self.assertEqual(legacy_row["uid"], 1005)
            self.assertEqual(legacy_row["server_username"], "bob")
            self.assertEqual(legacy_row["auth_provider"], "local")
            self.assertEqual(legacy_row["updated_at"], "2026-01-10T00:00:00Z")

            # Legacy set_binding continues working unchanged
            updated_legacy = store.set_binding("bob", "node-alpha", "inst-alpha-02", 1006)
            self.assertEqual(updated_legacy["uid"], 1006)
            self.assertEqual(updated_legacy["node_instance_id"], "inst-alpha-02")

            # New upsert_user_node_binding works on migrated table even with uid=None (NOT NULL column safe!)
            b2 = store.upsert_user_node_binding(
                "bob",
                "node-beta",
                "bob_gpu",
                uid=None,
                auth_provider="forward-auth",
            )
            self.assertEqual(b2["server_username"], "bob_gpu")
            self.assertIsNone(b2["uid"])
            self.assertEqual(b2["auth_provider"], "forward-auth")

            # Legacy get_binding MUST NOT return sentinel uid=-1 rows
            self.assertIsNone(store.get_binding("bob", "node-beta", ""))

            # Multi-node resolution + fallback
            self.assertEqual(store.resolve_node_username("bob", "node-alpha"), "bob")
            self.assertEqual(store.resolve_node_username("bob", "node-beta"), "bob_gpu")
            self.assertEqual(store.resolve_node_username("bob", "unmapped-node"), "bob")
            self.assertEqual(store.resolve_node_username("dave", "node-alpha"), "dave")
        finally:
            store.close()

        # Reopening HubStore is idempotent and retains all data
        store2 = HubStore(hub_dir)
        try:
            self.assertEqual(store2.resolve_node_username("bob", "node-beta"), "bob_gpu")
            self.assertEqual(len(store2.list_user_node_bindings(username="bob")), 2)
        finally:
            store2.close()

    def test_multi_node_crud_validation_and_user_rename_consistency(self) -> None:
        store = HubStore(self.root / "crud-hub")
        try:
            store.upsert_user_node_binding("bob", "node-alpha", "bob", uid=1005)
            store.upsert_user_node_binding("bob", "node-beta", "bob_gpu", uid=1012)
            store.upsert_user_node_binding("carol", "node-alpha", "carol")
            store.upsert_user_node_binding("carol", "gpu-lab-2", "carol_srv")
            store.upsert_user_node_binding("alice", "node-alpha", "alice", uid=1000)

            self.assertEqual(len(store.list_user_node_bindings()), 5)
            self.assertEqual(len(store.list_user_node_bindings(username="bob")), 2)
            self.assertEqual(len(store.list_user_node_bindings(node_id="node-alpha")), 3)
            self.assertEqual(len(store.list_user_node_bindings(username="carol", node_id="gpu-lab-2")), 1)

            self.assertEqual(store.resolve_node_username("bob", "node-beta"), "bob_gpu")
            self.assertEqual(store.resolve_node_username("carol", "gpu-lab-2"), "carol_srv")
            self.assertEqual(store.resolve_node_username("carol", "unknown-node"), "carol")

            # Upsert replaces server_username for (username, node_id) and clears stale uid when account changes
            updated = store.upsert_user_node_binding("bob", "node-beta", "bob_new", uid=None)
            self.assertEqual(updated["server_username"], "bob_new")
            self.assertIsNone(updated["uid"])
            self.assertEqual(store.resolve_node_username("bob", "node-beta"), "bob_new")

            # Compare-and-delete with mismatched server_username returns False and keeps row
            self.assertFalse(store.delete_user_node_binding("bob", "node-beta", server_username="bob_gpu"))
            self.assertEqual(store.resolve_node_username("bob", "node-beta"), "bob_new")
            self.assertTrue(store.delete_user_node_binding("bob", "node-beta", server_username="bob_new"))
            self.assertEqual(store.resolve_node_username("bob", "node-beta"), "bob")

            # Validation rejects invalid POSIX usernames, privileged system usernames, bad UIDs, and bad nodeIds
            for bad_srv in ("UPPER", "123user", "bad user", "-flag", "a" * 33, "../etc", ""):
                with self.assertRaises(AccountBindingError) as cm:
                    store.upsert_user_node_binding("bob", "node-alpha", bad_srv)
                self.assertEqual(cm.exception.status, 400)

            for priv_srv in ("root", "daemon", "slurm", "munge", "nobody", "sshd"):
                with self.assertRaises(AccountBindingError) as cm:
                    store.upsert_user_node_binding("bob", "node-alpha", priv_srv)
                self.assertEqual(cm.exception.status, 403)
                self.assertEqual(cm.exception.code, "PRIVILEGED_ACCOUNT_FORBIDDEN")

            for bad_uid in (0, -1, True, False, "1001"):
                with self.assertRaises(AccountBindingError) as cm:
                    store.upsert_user_node_binding("bob", "node-alpha", "bob", uid=bad_uid)  # type: ignore[arg-type]
                self.assertEqual(cm.exception.status, 400)

            for bad_node in ("", "../etc", "-bad", "node with space", "a/b"):
                with self.assertRaises(AccountBindingError) as cm:
                    store.upsert_user_node_binding("bob", bad_node, "bob")
                self.assertEqual(cm.exception.status, 400)

            # Renaming a linked legacy user propagates into linked_legacy_user metadata
            store.upsert_user("legacy_dave", "DavePass!2026", role="member", server_username="dave_srv")
            store.link_legacy_account("dave", "legacy_dave", "DavePass!2026")
            store.upsert_user_node_binding("dave", "node-alpha", "dave_srv")
            store.update_user("legacy_dave", new_username="legacy_dave_renamed")
            link_after = store.get_legacy_account_link("dave")
            self.assertIsNotNone(link_after)
            assert link_after is not None
            self.assertEqual(link_after["legacy_username"], "legacy_dave_renamed")
            bindings_dave = store.list_user_node_bindings(username="dave")
            self.assertEqual(bindings_dave[0]["linked_legacy_user"], "legacy_dave_renamed")
        finally:
            store.close()

    def test_p1_regressions_set_binding_consistency_rename_rollback_and_1to1_link_guards(self) -> None:
        store = HubStore(self.root / "p1-hub")
        try:
            # P1-3a: set_binding must NOT overwrite custom server_username binding with username's UID
            store.upsert_user_node_binding("bob", "node-beta", "bob_gpu", uid=1012)
            res = store.set_binding("bob", "node-beta", "inst-beta-01", 1005)
            self.assertEqual(res["uid"], 1012)
            self.assertEqual(res["node_instance_id"], "")
            rows = store.list_user_node_bindings(username="bob", node_id="node-beta")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["server_username"], "bob_gpu")
            self.assertEqual(rows[0]["uid"], 1012)
            self.assertEqual(rows[0]["node_instance_id"], "")
            self.assertEqual(store.resolve_node_username("bob", "node-beta"), "bob_gpu")
            self.assertIsNone(store.get_binding("bob", "node-beta", "inst-beta-01"))

            # Same server_username == username still updates normally via set_binding
            store.upsert_user_node_binding("bob", "node-alpha", "bob")
            ok_same = store.set_binding("bob", "node-alpha", "inst-alpha-01", 1005)
            self.assertEqual(ok_same["uid"], 1005)
            got_same = store.get_binding("bob", "node-alpha", "inst-alpha-01")
            self.assertIsNotNone(got_same)
            assert got_same is not None
            self.assertEqual(got_same["uid"], 1005)

            # P1-3b: update_user rename collision rolls back cleanly with zero partial mutation
            store.upsert_user("legacy_clash", "ClashPass!2026", role="member", server_username="legacy_clash")
            sess = store.create_session("legacy_clash", "member", 3600.0)
            store.upsert_user_node_binding("legacy_clash", "node-gamma", "legacy_clash")
            store.upsert_user_node_binding("sso_target", "node-gamma", "sso_target")
            with self.assertRaises(sqlite3.IntegrityError):
                store.update_user("legacy_clash", new_username="sso_target")
            self.assertIsNotNone(store.get_user("legacy_clash"))
            self.assertIsNone(store.get_user("sso_target"))
            sess_after = store.get_session(sess["token"])
            self.assertIsNotNone(sess_after)
            assert sess_after is not None
            self.assertEqual(sess_after["username"], "legacy_clash")
            self.assertEqual(store.resolve_node_username("legacy_clash", "node-gamma"), "legacy_clash")
            self.assertEqual(store.resolve_node_username("sso_target", "node-gamma"), "sso_target")

            # P1-1: 1:1 link immutability enforced across BOTH hub_settings and user_node_bindings.linked_legacy_user
            store.upsert_user("leg_one", "LegOnePass!2026", role="member", server_username="leg_one")
            store.upsert_user("leg_two", "LegTwoPass!2026", role="member", server_username="leg_two")
            store.upsert_user("leg_bind_only", "LegBindPass!2026", role="member", server_username="leg_bind_only")

            first = store.link_legacy_account("erin", "leg_one", "LegOnePass!2026")
            # Idempotent retry for same legacy user preserves linked_at
            retry = store.link_legacy_account("erin", "leg_one", "LegOnePass!2026")
            self.assertEqual(retry["linked_at"], first["linked_at"])

            # Re-linking erin to a DIFFERENT legacy account must fail 409 and NOT unlock leg_one
            with self.assertRaises(AccountBindingError) as cm_relink:
                store.link_legacy_account("erin", "leg_two", "LegTwoPass!2026")
            self.assertEqual(cm_relink.exception.status, 409)
            self.assertEqual(cm_relink.exception.code, "ALREADY_LINKED_TO_ANOTHER_LEGACY")
            self.assertEqual(store.get_legacy_account_link("erin")["legacy_username"], "leg_one")

            # leg_one MUST remain locked against another identity
            with self.assertRaises(AccountBindingError) as cm_hijack:
                store.link_legacy_account("frank", "leg_one", "LegOnePass!2026")
            self.assertEqual(cm_hijack.exception.status, 409)
            self.assertEqual(cm_hijack.exception.code, "LEGACY_ALREADY_LINKED")

            # Direct user_node_bindings.linked_legacy_user row (even absent from hub_settings) enforces 1:1 both ways
            store._conn.execute(
                """
                INSERT INTO user_node_bindings(
                    username, node_id, node_instance_id, uid, verified_at,
                    server_username, auth_provider, linked_legacy_user, updated_at
                )
                VALUES('grace', 'node-alpha', '', -1, '2026-01-10T00:00:00Z', 'grace_srv', 'forward-auth', 'leg_bind_only', '2026-01-10T00:00:00Z')
                """
            )
            store._conn.commit()
            with self.assertRaises(AccountBindingError) as cm_grace:
                store.link_legacy_account("grace", "leg_two", "LegTwoPass!2026")
            self.assertEqual(cm_grace.exception.status, 409)
            self.assertEqual(cm_grace.exception.code, "ALREADY_LINKED_TO_ANOTHER_LEGACY")

            with self.assertRaises(AccountBindingError) as cm_other:
                store.link_legacy_account("henry", "leg_bind_only", "LegBindPass!2026")
            self.assertEqual(cm_other.exception.status, 409)
            self.assertEqual(cm_other.exception.code, "LEGACY_ALREADY_LINKED")
        finally:
            store.close()


class TestAccountBindingsAsgiForwardAuthApi(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.hub_dir = self.root / "hub-asgi"

        # Seed real legacy local Hub accounts and legacy node bindings BEFORE starting Hub ASGI app
        seed = HubStore(self.hub_dir)
        try:
            seed.upsert_user("alice", "AliceAdminPass!2026", role="admin", server_username="alice", server_uid=1000)
            seed.upsert_user_node_binding("alice", "node-gamma", "alice_hpc_admin", auth_provider="forward-auth")
            seed.upsert_user("bob_old", "BobLegacyPass!2026", role="member", server_username="bob_gpu", server_uid=1012)
            seed.upsert_user("bob_second", "BobSecondPass!2026", role="member", server_username="bob_alt")
            seed.upsert_user_node_binding("bob_old", "node-beta", "bob_gpu", uid=1012, auth_provider="local")
            seed.upsert_user("disabled_u", "DisabledPass!2026", role="member", server_username="disabled_u", enabled=False)
            seed.upsert_user("ops_lead", "OpsLeadPass!2026", role="member", server_username="ops_lead")
            seed.upsert_user("sneaky_srv", "SneakySrvPass!2026", role="member", server_username="alice")
            seed.upsert_user("sneaky_bind", "SneakyBindPass!2026", role="member", server_username="sneaky_bind")
            seed.upsert_user_node_binding("sneaky_bind", "node-alpha", "alice", auth_provider="local")
            seed.upsert_user("sneaky_adm_node_srv", "SneakyAdmNode1!2026", role="member", server_username="alice_hpc_admin")
            seed.upsert_user("sneaky_adm_node_bind", "SneakyAdmNode2!2026", role="member", server_username="regular_u")
            seed.upsert_user_node_binding("sneaky_adm_node_bind", "node-gamma", "alice_hpc_admin", auth_provider="local")
        finally:
            seed.close()

        self.proxy_secret = "authelia-forward-auth-secret-2026"
        self.plugins_yaml = self.root / "plugins-authelia.yaml"
        self.plugins_yaml.write_text(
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
                                "sharedSecret": self.proxy_secret,
                                "userHeader": "remote-user",
                                "fallbackUserHeader": "x-auth-request-user",
                                "emailHeader": "remote-email",
                                "groupsHeader": "remote-groups",
                                "adminGroups": ["admin"],
                                "writerGroups": ["researchers"],
                            }
                        },
                        "modules": {
                            "account-bindings": {
                                "enabled": True,
                                "privilegedUsernames": ["ops_lead"],
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        self.app = create_hub_asgi_app(
            self.hub_dir,
            mock_mode=True,
            monitoring_mode="always",
            plugins_config_path=self.plugins_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        self.srv = _UvicornThread(self.app)
        self.srv.start()

    def tearDown(self) -> None:
        self.srv.stop()
        self._td.cleanup()

    def _hdrs(self, user: str, groups: str, email: str = "") -> dict[str, str]:
        h = {
            "X-Rexp-Proxy-Secret": self.proxy_secret,
            "Remote-User": user,
            "Remote-Groups": groups,
        }
        if email:
            h["Remote-Email"] = email
        return h

    def test_full_authelia_bindings_rbac_privilege_escalation_and_legacy_linking(self) -> None:
        admin_h = self._hdrs("alice", "admin,researchers", "alice@example.org")
        bob_h = self._hdrs("bob", "researchers", "bob@example.org")
        carol_h = self._hdrs("carol", "researchers", "carol@example.org")
        dave_h = self._hdrs("dave", "viewers", "dave@example.org")

        # 1. Unauthenticated / missing proxy secret -> 401 on all routes
        for method, path in (
            ("GET", "/api/plugins/auth/bindings/me"),
            ("GET", "/api/plugins/auth/bindings"),
            ("PUT", "/api/plugins/auth/bindings"),
            ("DELETE", "/api/plugins/auth/bindings?username=bob&nodeId=node-alpha"),
            ("POST", "/api/plugins/auth/link-legacy"),
        ):
            st, _ = _http_json(self.srv.port, method, path, headers={"Remote-User": "alice", "Remote-Groups": "admin"})
            self.assertEqual(st, 401, f"{method} {path} must reject missing proxy secret")

        # 2. Admin creates multi-node bindings for Authelia identities (alice, bob, carol)
        st, r1 = _http_json(
            self.srv.port,
            "PUT",
            "/api/plugins/auth/bindings",
            body={"username": "bob", "nodeId": "node-alpha", "serverUsername": "bob", "uid": 1005},
            headers=admin_h,
        )
        self.assertEqual(st, 200, r1)
        assert r1 is not None
        self.assertEqual(r1["binding"]["serverUsername"], "bob")
        self.assertEqual(r1["binding"]["uid"], 1005)
        self.assertEqual(r1["resolvedServerUsername"], "bob")

        st, r2 = _http_json(
            self.srv.port,
            "PUT",
            "/api/plugins/auth/bindings",
            body={"username": "alice", "nodeId": "node-alpha", "serverUsername": "alice", "uid": 1000},
            headers=admin_h,
        )
        self.assertEqual(st, 200, r2)

        st, r3 = _http_json(
            self.srv.port,
            "PUT",
            "/api/plugins/auth/bindings",
            body={"username": "carol", "nodeId": "node-alpha", "serverUsername": "carol"},
            headers=admin_h,
        )
        self.assertEqual(st, 200, r3)

        # 3. Non-admin RBAC enforcement on GET/PUT/DELETE /api/plugins/auth/bindings
        for non_admin_h in (bob_h, dave_h):
            st_list, err_list = _http_json(self.srv.port, "GET", "/api/plugins/auth/bindings", headers=non_admin_h)
            self.assertEqual(st_list, 403, err_list)

            # Non-admin trying to bind self, another user, root, or admin user alice -> all 403 FORBIDDEN
            for attempt in (
                {"username": "bob", "nodeId": "gpu-2", "serverUsername": "bob"},
                {"username": "bob", "nodeId": "node-alpha", "serverUsername": "root"},
                {"username": "bob", "nodeId": "node-alpha", "serverUsername": "alice"},
                {"username": "carol", "nodeId": "node-alpha", "serverUsername": "carol_hack"},
            ):
                st_put, err_put = _http_json(
                    self.srv.port, "PUT", "/api/plugins/auth/bindings", body=attempt, headers=non_admin_h
                )
                self.assertEqual(st_put, 403, err_put)

            st_del, err_del = _http_json(
                self.srv.port,
                "DELETE",
                "/api/plugins/auth/bindings",
                body={"username": "bob", "nodeId": "node-alpha"},
                headers=non_admin_h,
            )
            self.assertEqual(st_del, 403, err_del)

        # 4. Admin cannot bind privileged Linux system usernames (root, slurm) or invalid POSIX/nodeId/UID
        for priv_name in ("root", "slurm", "munge", "nobody"):
            st_p, err_p = _http_json(
                self.srv.port,
                "PUT",
                "/api/plugins/auth/bindings",
                body={"username": "bob", "nodeId": "node-alpha", "serverUsername": priv_name},
                headers=admin_h,
            )
            self.assertEqual(st_p, 403, err_p)
            assert err_p is not None
            self.assertEqual(err_p["errorDetail"]["code"], "PRIVILEGED_ACCOUNT_FORBIDDEN")

        for bad_body in (
            {"username": "bob", "nodeId": "node-alpha", "serverUsername": "BadUpper"},
            {"username": "bob", "nodeId": "../etc", "serverUsername": "bob"},
            {"username": "bob", "nodeId": "node-alpha", "serverUsername": "bob", "uid": 0},
            {"username": "bob", "nodeId": "node-alpha", "serverUsername": "bob", "uid": 1},
            {"username": "bob", "nodeId": "node-alpha", "serverUsername": "bob", "uid": 500},
            {"username": "bob", "nodeId": "node-alpha", "serverUsername": "bob", "uid": 999},
            {"username": "bob", "nodeId": "node-alpha", "serverUsername": "bob", "uid": True},
            {"username": "bob", "nodeId": "node-alpha", "node_id": "other", "serverUsername": "bob"},
        ):
            st_b, err_b = _http_json(self.srv.port, "PUT", "/api/plugins/auth/bindings", body=bad_body, headers=admin_h)
            self.assertEqual(st_b, 400, f"Expected 400 for {bad_body}")
            if isinstance(bad_body.get("uid"), int) and not isinstance(bad_body.get("uid"), bool):
                assert err_b is not None
                self.assertEqual(err_b["errorDetail"]["code"], "INVALID_UID")

        # 5. viewer+ GET /api/plugins/auth/bindings/me (including fallback resolution)
        st_me, me_dave = _http_json(
            self.srv.port, "GET", "/api/plugins/auth/bindings/me?nodeId=node-alpha", headers=dave_h
        )
        self.assertEqual(st_me, 200, me_dave)
        assert me_dave is not None
        self.assertEqual(me_dave["username"], "dave")
        self.assertEqual(me_dave["bindings"], [])
        self.assertEqual(me_dave["resolvedServerUsername"], "dave")
        self.assertIsNone(me_dave["linkedLegacyUser"])

        # 6. POST /api/plugins/auth/link-legacy: password verification & privilege escalation guardrails
        # Wrong password -> 401
        st_wp, err_wp = _http_json(
            self.srv.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "bob_old", "password": "WrongPassword!"},
            headers=bob_h,
        )
        self.assertEqual(st_wp, 401, err_wp)
        assert err_wp is not None
        self.assertEqual(err_wp["errorDetail"]["code"], "INVALID_CREDENTIALS")

        # Nonexistent legacy user -> same 401 INVALID_CREDENTIALS
        st_nu, err_nu = _http_json(
            self.srv.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "no_such_user", "password": "AnyPassword!"},
            headers=bob_h,
        )
        self.assertEqual(st_nu, 401, err_nu)
        assert err_nu is not None
        self.assertEqual(err_nu["errorDetail"]["code"], "INVALID_CREDENTIALS")

        # Disabled legacy user with valid password -> 403 ACCOUNT_DISABLED
        st_dis, err_dis = _http_json(
            self.srv.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "disabled_u", "password": "DisabledPass!2026"},
            headers=bob_h,
        )
        self.assertEqual(st_dis, 403, err_dis)
        assert err_dis is not None
        self.assertEqual(err_dis["errorDetail"]["code"], "ACCOUNT_DISABLED")

        # Non-admin privilege escalation attempts (even WITH valid legacy passwords!) -> 403 PRIVILEGE_ESCALATION_DENIED
        for esc_user, esc_pw in (
            ("alice", "AliceAdminPass!2026"),
            ("ops_lead", "OpsLeadPass!2026"),
            ("sneaky_srv", "SneakySrvPass!2026"),
            ("sneaky_bind", "SneakyBindPass!2026"),
            ("sneaky_adm_node_srv", "SneakyAdmNode1!2026"),
            ("sneaky_adm_node_bind", "SneakyAdmNode2!2026"),
        ):
            st_esc, err_esc = _http_json(
                self.srv.port,
                "POST",
                "/api/plugins/auth/link-legacy",
                body={"legacyUsername": esc_user, "password": esc_pw},
                headers=bob_h,
            )
            self.assertEqual(st_esc, 403, f"Escalation to {esc_user} must be rejected: {err_esc}")
            assert err_esc is not None
            self.assertEqual(err_esc["errorDetail"]["code"], "PRIVILEGE_ESCALATION_DENIED")

        # Valid member legacy linking by bob -> 200 OK & adopts bob_old's node-beta -> bob_gpu binding!
        st_lk, res_lk = _http_json(
            self.srv.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "bob_old", "password": "BobLegacyPass!2026"},
            headers=bob_h,
        )
        self.assertEqual(st_lk, 200, res_lk)
        assert res_lk is not None
        self.assertEqual(res_lk["username"], "bob")
        self.assertEqual(res_lk["linkedLegacyUser"], "bob_old")
        self.assertEqual(res_lk["adoptedBindings"], 1)
        self.assertEqual(res_lk["nodeUsernames"], {"node-alpha": "bob", "node-beta": "bob_gpu"})
        self.assertNotIn("BobLegacyPass!2026", json.dumps(res_lk))

        # Verify GET /api/plugins/auth/bindings/me reflects both bindings and linkedLegacyUser
        st_me2, me_bob = _http_json(
            self.srv.port, "GET", "/api/plugins/auth/bindings/me?nodeId=node-beta", headers=bob_h
        )
        self.assertEqual(st_me2, 200, me_bob)
        assert me_bob is not None
        self.assertEqual(me_bob["linkedLegacyUser"], "bob_old")
        self.assertEqual(me_bob["resolvedServerUsername"], "bob_gpu")
        self.assertEqual(me_bob["nodeUsernames"], {"node-beta": "bob_gpu"})

        # Re-linking bob to a DIFFERENT legacy account MUST fail 409 so bob_old cannot be unlocked
        st_relink, err_relink = _http_json(
            self.srv.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "bob_second", "password": "BobSecondPass!2026"},
            headers=bob_h,
        )
        self.assertEqual(st_relink, 409, err_relink)
        assert err_relink is not None
        self.assertEqual(err_relink["errorDetail"]["code"], "ALREADY_LINKED_TO_ANOTHER_LEGACY")

        # Another user (carol) cannot hijack an already-linked legacy account -> 409 LEGACY_ALREADY_LINKED
        st_dup, err_dup = _http_json(
            self.srv.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "bob_old", "password": "BobLegacyPass!2026"},
            headers=carol_h,
        )
        self.assertEqual(st_dup, 409, err_dup)
        assert err_dup is not None
        self.assertEqual(err_dup["errorDetail"]["code"], "LEGACY_ALREADY_LINKED")

        # Admin (alice) CAN link their own legacy admin account alice with valid password
        st_adm_lk, res_adm_lk = _http_json(
            self.srv.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "alice", "password": "AliceAdminPass!2026"},
            headers=admin_h,
        )
        self.assertEqual(st_adm_lk, 200, res_adm_lk)
        assert res_adm_lk is not None
        self.assertEqual(res_adm_lk["linkedLegacyUser"], "alice")

        # 7. Admin GET /api/plugins/auth/bindings sees all users & legacyLinks
        st_all, all_data = _http_json(self.srv.port, "GET", "/api/plugins/auth/bindings", headers=admin_h)
        self.assertEqual(st_all, 200, all_data)
        assert all_data is not None
        self.assertEqual(all_data["byUser"]["bob"]["nodeUsernames"], {"node-alpha": "bob", "node-beta": "bob_gpu"})
        self.assertEqual(all_data["byUser"]["bob"]["linkedLegacyUser"], "bob_old")
        self.assertEqual(all_data["legacyLinks"]["alice"]["legacyUsername"], "alice")

        # 8. Admin DELETE /api/plugins/auth/bindings (mismatch 404, query string 200, body 200)
        st_dm, _ = _http_json(
            self.srv.port,
            "DELETE",
            "/api/plugins/auth/bindings",
            body={"username": "bob", "nodeId": "node-beta", "serverUsername": "wrong_name"},
            headers=admin_h,
        )
        self.assertEqual(st_dm, 404)

        qs = urlencode({"username": "bob", "nodeId": "node-beta", "serverUsername": "bob_gpu"})
        st_dq, res_dq = _http_json(self.srv.port, "DELETE", f"/api/plugins/auth/bindings?{qs}", headers=admin_h)
        self.assertEqual(st_dq, 200, res_dq)
        assert res_dq is not None
        self.assertTrue(res_dq["deleted"])

        st_db, res_db = _http_json(
            self.srv.port,
            "DELETE",
            "/api/plugins/auth/bindings",
            body={"username": "carol", "nodeId": "node-alpha"},
            headers=admin_h,
        )
        self.assertEqual(st_db, 200, res_db)

        # Deleting again -> 404
        st_d404, _ = _http_json(
            self.srv.port,
            "DELETE",
            "/api/plugins/auth/bindings",
            body={"username": "carol", "nodeId": "node-alpha"},
            headers=admin_h,
        )
        self.assertEqual(st_d404, 404)

        # 9. Verify real SQLite persistence and zero password leakage in audit logs
        verify_store = HubStore(self.hub_dir)
        try:
            self.assertEqual(verify_store.resolve_node_username("bob", "node-alpha"), "bob")
            self.assertEqual(verify_store.resolve_node_username("bob", "node-beta"), "bob")
            self.assertEqual(verify_store.get_legacy_account_link("bob")["legacy_username"], "bob_old")
            audit_dump = json.dumps(verify_store.list_audit(limit=50))
            self.assertNotIn("BobLegacyPass!2026", audit_dump)
            self.assertNotIn("AliceAdminPass!2026", audit_dump)
            self.assertIn("auth.link_legacy", audit_dump)
            self.assertIn("auth.upsert_binding", audit_dump)
            self.assertIn("auth.delete_binding", audit_dump)
        finally:
            verify_store.close()


class TestAccountBindingsHttpServerAndModuleGating(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.hub_dir = self.root / "hub-http"
        self.plugins_yaml = self.root / "plugins-none.yaml"
        self.plugins_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "auth": {"strategy": "none"},
                    "plugins": {
                        "modules": {
                            "account-bindings": {"enabled": True},
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        self.server = make_hub_server(
            str(self.hub_dir),
            "127.0.0.1",
            0,
            plugins_config_path=self.plugins_yaml,
            mock_mode=True,
            monitoring_mode="on-demand",
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        self.port = self.server.server_port
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self._td.cleanup()

    def test_http_server_shared_store_none_strategy_guard_and_dynamic_gating(self) -> None:
        # Pre-configure bindings in default `none` admin mode via HubHTTPServer
        st, saved = _http_json(
            self.port,
            "PUT",
            "/api/plugins/auth/bindings",
            body={"username": "bob", "nodeId": "node-beta", "serverUsername": "bob_gpu"},
        )
        self.assertEqual(st, 200, saved)
        assert saved is not None
        self.assertEqual(saved["resolvedServerUsername"], "bob_gpu")

        # Verify HubHTTPServer's shared HubStore directly sees the row immediately
        self.assertEqual(self.server._hub_store.resolve_node_username("bob", "node-beta"), "bob_gpu")

        # `none` strategy rejects POST /api/plugins/auth/link-legacy (no external SSO identity)
        self.server._hub_store.upsert_user("legacy_u", "LegacyPass!2026", role="member")
        st_none, err_none = _http_json(
            self.port,
            "POST",
            "/api/plugins/auth/link-legacy",
            body={"legacyUsername": "legacy_u", "password": "LegacyPass!2026"},
        )
        self.assertEqual(st_none, 400, err_none)
        assert err_none is not None
        self.assertEqual(err_none["errorDetail"]["code"], "AUTH_STRATEGY_UNSUPPORTED")

        # Disable module in plugins.yaml + hot reload -> routes dynamically gated to 404
        self.plugins_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "auth": {"strategy": "none"},
                    "plugins": {
                        "modules": {
                            "account-bindings": {"enabled": False},
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        st_rel, rel_body = _http_json(self.port, "POST", "/api/plugins/reload", body={})
        self.assertEqual(st_rel, 200, rel_body)

        st_gated, _ = _http_json(self.port, "GET", "/api/plugins/auth/bindings/me")
        self.assertEqual(st_gated, 404)


class TestLinkLegacyServiceRowsAndLockFreePbkdf2(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_p1_link_legacy_adopts_service_linux_username_rows_and_isolates_unrelated_custom_bindings(self) -> None:
        store = HubStore(self.root / "svc-rows-hub")
        try:
            # Legacy user `legacy_lin` maps to Linux username `lin_gpu`
            store.upsert_user("legacy_lin", "LinLegacy!2026", role="member", server_username="lin_gpu", server_uid=1042)
            # service.py stores bindings keyed by Linux username `lin_gpu`
            store.set_binding("lin_gpu", "node-svc", "inst-svc", 1042)
            # Pre-migration style row with empty server_username under `lin_gpu`
            store._conn.execute(
                """
                INSERT INTO user_node_bindings(
                    username, node_id, node_instance_id, uid, verified_at,
                    server_username, auth_provider, linked_legacy_user, updated_at
                )
                VALUES('lin_gpu', 'node-pre', 'inst-pre', 1043, '2026-01-01T00:00:00Z', '', 'local', NULL, '2026-01-01T00:00:00Z')
                """
            )
            # Unrelated custom binding on `lin_gpu` pointing to a DIFFERENT Linux account `charlie_other`
            store.upsert_user_node_binding("lin_gpu", "node-other", "charlie_other", uid=1099)
            # Another unrelated user's row
            store.upsert_user_node_binding("someone_else", "node-else", "lin_gpu", uid=1042)
            store._conn.commit()

            linked = store.link_legacy_account("sso_lin", "legacy_lin", "LinLegacy!2026")
            self.assertEqual(linked["adopted_bindings"], 2)
            by_node = {b["node_id"]: b for b in linked["bindings"]}
            self.assertEqual(set(by_node.keys()), {"node-svc", "node-pre"})
            self.assertEqual(by_node["node-svc"]["server_username"], "lin_gpu")
            self.assertEqual(by_node["node-svc"]["uid"], 1042)
            self.assertEqual(by_node["node-pre"]["server_username"], "lin_gpu")
            self.assertEqual(by_node["node-pre"]["uid"], 1043)
            # Must NOT adopt unrelated custom binding `charlie_other` or another user's row
            self.assertNotIn("node-other", by_node)
            self.assertNotIn("node-else", by_node)

            # Privileged check runs on service.py-keyed Linux username rows too
            store.upsert_user("admin_acct", "AdminPass!2026", role="admin", server_username="admin_acct")
            store.upsert_user_node_binding("admin_acct", "node-gpu", "shared_admin_srv")
            store.upsert_user("member_priv_srv", "MemberPass!2026", role="member", server_username="shared_admin_srv")
            store.set_binding("shared_admin_srv", "node-gpu", "inst-gpu", 1001)
            with self.assertRaises(AccountBindingError) as cm_priv:
                store.link_legacy_account("sso_attacker", "member_priv_srv", "MemberPass!2026")
            self.assertEqual(cm_priv.exception.status, 403)
            self.assertEqual(cm_priv.exception.code, "PRIVILEGE_ESCALATION_DENIED")
        finally:
            store.close()

    def test_p1_link_legacy_pbkdf2_runs_outside_lock_and_rechecks_toctou(self) -> None:
        # Use a real lock wrapper (zero unittest.mock) to prove self._lock is released during
        # PBKDF2 and deterministically test concurrent password rotation & disable TOCTOU re-check.
        class _GatedRLock:
            def __init__(self) -> None:
                self._inner = threading.RLock()
                self.worker_tid: int | None = None
                self.worker_depth = 0
                self.top_level_acquires = 0
                self.top_level_releases = 0
                self.first_release = threading.Event()
                self.allow_second_acquire = threading.Event()

            def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
                is_worker = threading.get_ident() == self.worker_tid
                if is_worker and self.worker_depth == 0:
                    self.top_level_acquires += 1
                    if self.top_level_acquires == 2:
                        self.allow_second_acquire.wait(timeout=5.0)
                ok = self._inner.acquire(blocking) if timeout == -1 else self._inner.acquire(blocking, timeout)
                if ok and is_worker:
                    self.worker_depth += 1
                return ok

            def release(self) -> None:
                is_worker = threading.get_ident() == self.worker_tid
                if is_worker:
                    self.worker_depth -= 1
                self._inner.release()
                if is_worker and self.worker_depth == 0:
                    self.top_level_releases += 1
                    if self.top_level_releases == 1:
                        self.first_release.set()

            def __enter__(self) -> "_GatedRLock":
                self.acquire()
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                self.release()

        # Case A: Password rotated concurrently while PBKDF2 runs outside self._lock -> 401 INVALID_CREDENTIALS
        store_pw = HubStore(self.root / "race-pw-hub")
        try:
            store_pw.upsert_user("race_user", "OldPass!2026", role="member", server_username="race_user")
            gate = _GatedRLock()
            store_pw._lock = gate  # type: ignore[assignment]
            err_box: list[Exception] = []
            worker_ready = threading.Event()

            def _worker() -> None:
                gate.worker_tid = threading.get_ident()
                worker_ready.set()
                try:
                    store_pw.link_legacy_account("sso_race", "race_user", "OldPass!2026")
                except Exception as exc:
                    err_box.append(exc)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            self.assertTrue(worker_ready.wait(timeout=5.0))
            self.assertTrue(gate.first_release.wait(timeout=5.0), "self._lock was not released before PBKDF2")
            # Rotate password while worker is executing PBKDF2 outside self._lock
            store_pw.update_user("race_user", password="RotatedPass!2026")
            gate.allow_second_acquire.set()
            t.join(timeout=5.0)
            self.assertEqual(len(err_box), 1)
            self.assertIsInstance(err_box[0], AccountBindingError)
            assert isinstance(err_box[0], AccountBindingError)
            self.assertEqual(err_box[0].status, 401)
            self.assertEqual(err_box[0].code, "INVALID_CREDENTIALS")
            self.assertIsNone(store_pw.get_legacy_account_link("sso_race"))
        finally:
            store_pw.close()

        # Case B: Account disabled concurrently while PBKDF2 runs outside self._lock -> 403 ACCOUNT_DISABLED
        store_dis = HubStore(self.root / "race-dis-hub")
        try:
            store_dis.upsert_user("race_user", "KeepPass!2026", role="member", server_username="race_user")
            gate2 = _GatedRLock()
            store_dis._lock = gate2  # type: ignore[assignment]
            err_box2: list[Exception] = []
            worker_ready2 = threading.Event()

            def _worker2() -> None:
                gate2.worker_tid = threading.get_ident()
                worker_ready2.set()
                try:
                    store_dis.link_legacy_account("sso_race2", "race_user", "KeepPass!2026")
                except Exception as exc:
                    err_box2.append(exc)

            t2 = threading.Thread(target=_worker2, daemon=True)
            t2.start()
            self.assertTrue(worker_ready2.wait(timeout=5.0))
            self.assertTrue(gate2.first_release.wait(timeout=5.0), "self._lock was not released before PBKDF2")
            store_dis.update_user("race_user", enabled=False)
            gate2.allow_second_acquire.set()
            t2.join(timeout=5.0)
            self.assertEqual(len(err_box2), 1)
            self.assertIsInstance(err_box2[0], AccountBindingError)
            assert isinstance(err_box2[0], AccountBindingError)
            self.assertEqual(err_box2[0].status, 403)
            self.assertEqual(err_box2[0].code, "ACCOUNT_DISABLED")
            self.assertIsNone(store_dis.get_legacy_account_link("sso_race2"))
        finally:
            store_dis.close()

    def test_p2_system_uid_below_1000_rejected_in_hub_store_and_probe_uid(self) -> None:
        from rexp.hub.kernel.app import create_hub_kernel
        from rexp.hub.kernel.contracts import AuthContext
        from rexp.hub.kernel.host import RouteError
        from rexp.hub.store import MAX_NON_SYSTEM_UID, MIN_NON_SYSTEM_UID, validate_non_system_uid

        self.assertEqual(MIN_NON_SYSTEM_UID, 1000)
        self.assertEqual(MAX_NON_SYSTEM_UID, 4294967294)
        store = HubStore(self.root / "sys-uid-hub")
        try:
            # 1. HubStore.upsert_user_node_binding & set_binding reject system/nobody/overflow/non-int UIDs (P2-7)
            bad_uids: tuple[object, ...] = (
                -1,
                0,
                1,
                500,
                999,
                65534,
                4294967295,
                2**40,
                2**64,
                True,
                False,
                1000.0,
                "1_000",
                "1000",
            )
            for bad_uid in bad_uids:
                with self.assertRaises(AccountBindingError) as cm:
                    store.upsert_user_node_binding(
                        "alice",
                        "node-a",
                        "alice_remote",
                        uid=bad_uid,  # type: ignore[arg-type]
                    )
                self.assertEqual(cm.exception.status, 400, f"upsert uid={bad_uid!r}")
                self.assertEqual(cm.exception.code, "INVALID_UID", f"upsert uid={bad_uid!r}")

                with self.assertRaises(AccountBindingError) as cm_set:
                    store.set_binding("alice", "node-a", "inst-a", bad_uid)  # type: ignore[arg-type]
                self.assertEqual(cm_set.exception.status, 400, f"set_binding uid={bad_uid!r}")
                self.assertEqual(cm_set.exception.code, "INVALID_UID", f"set_binding uid={bad_uid!r}")

            # Strict ASCII digits check on validate_non_system_uid(allow_string=True)
            for bad_str in ("1_000", "+1000", " 1000", "65534", "4294967295", str(2**40), "0", "999"):
                with self.assertRaises(AccountBindingError, msg=f"bad_str={bad_str!r}"):
                    validate_non_system_uid(bad_str, allow_string=True)
            self.assertEqual(validate_non_system_uid("1000", allow_string=True), 1000)
            self.assertEqual(validate_non_system_uid("4294967294", allow_string=True), 4294967294)

            # Valid boundary UIDs succeed (1000 and 4294967294)
            ok_row = store.upsert_user_node_binding("alice", "node-a", "alice_remote", uid=1000)
            self.assertEqual(ok_row["uid"], 1000)
            ok_max = store.upsert_user_node_binding("alice", "node-max", "alice_max", uid=4294967294)
            self.assertEqual(ok_max["uid"], 4294967294)
            ok_set = store.set_binding("bob_set", "node-set", "inst-set", 2000)
            self.assertEqual(ok_set["uid"], 2000)

            # 2. probe-uid & PUT /api/plugins/auth/bindings over REAL SshRunner executable shim reject bad/overflow/underscore UIDs
            shim_py = self.root / "_fake_probe_ssh.py"
            shim_py.write_text(
                "import sys\n"
                "cmd = ' '.join(sys.argv[1:])\n"
                "if 'sys_500' in cmd:\n"
                "    print('500')\n"
                "elif 'sys_999' in cmd:\n"
                "    print('999')\n"
                "elif 'uid_nobody' in cmd:\n"
                "    print('65534')\n"
                "elif 'uid_u32max' in cmd:\n"
                "    print('4294967295')\n"
                "elif 'uid_huge' in cmd:\n"
                "    print(str(2**40))\n"
                "elif 'uid_under' in cmd:\n"
                "    print('1_000')\n"
                "elif 'ok_2101' in cmd:\n"
                "    print('2101')\n"
                "else:\n"
                "    sys.stderr.write('id: no such user\\n')\n"
                "    sys.exit(1)\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                ssh_bin = self.root / "probe_ssh.cmd"
                ssh_bin.write_text(f'@echo off\r\n"{sys.executable}" "{shim_py}" %*\r\n', encoding="utf-8")
            else:
                ssh_bin = self.root / "probe_ssh"
                ssh_bin.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{shim_py}" "$@"\n', encoding="utf-8")
                ssh_bin.chmod(0o755)

            kernel = create_hub_kernel(
                mock_mode=False,
                monitoring_mode="on-demand",
                sqlite_path=":memory:",
                hub_store=store,
                config_dict={
                    "ssh": {"binary": str(ssh_bin)},
                    "plugins": {
                        "providers": {
                            "static-ssh": {
                                "enabled": True,
                                "hosts": [
                                    {
                                        "id": "node-probe",
                                        "name": "Probe Node",
                                        "host": "198.51.100.88",
                                        "user": "tester",
                                        "os": "linux",
                                        "accelerator": "none",
                                        "noGpu": True,
                                    }
                                ],
                            },
                            "slurm-nodes": {"enabled": False},
                            "mock": {"enabled": False},
                        },
                        "modules": {"account-bindings": {"enabled": True}},
                    },
                },
            )
            try:
                admin = AuthContext(
                    user_id="admin1",
                    name="admin1",
                    role="admin",
                    strategy="forward-auth",
                    authenticated=True,
                )
                for bad_route_uid in (0, 999, 65534, 4294967295, 2**40, 2**64, True, 1000.5, "1_000"):
                    with self.assertRaises(RouteError) as put_err:
                        kernel.router.dispatch(
                            "PUT",
                            "/api/plugins/auth/bindings",
                            body={
                                "username": "alice",
                                "nodeId": "node-probe",
                                "serverUsername": "alice_r",
                                "uid": bad_route_uid,
                            },
                            user=admin,
                        )
                    self.assertEqual(put_err.exception.status, 400, f"PUT uid={bad_route_uid!r}")
                    self.assertEqual(put_err.exception.code, "INVALID_UID", f"PUT uid={bad_route_uid!r}")

                for sys_srv in ("sys_500", "sys_999", "uid_nobody", "uid_u32max", "uid_huge"):
                    with self.assertRaises(RouteError) as probe_err:
                        kernel.router.dispatch(
                            "POST",
                            "/api/plugins/auth/bindings/probe-uid",
                            body={"nodeId": "node-probe", "serverUsername": sys_srv},
                            user=admin,
                        )
                    self.assertEqual(probe_err.exception.status, 400, sys_srv)
                    self.assertEqual(probe_err.exception.code, "INVALID_UID", sys_srv)

                # Underscore `1_000` in remote id -u stdout MUST be rejected as non-ASCII-digits (502 PROBE_FAILED)
                with self.assertRaises(RouteError) as under_err:
                    kernel.router.dispatch(
                        "POST",
                        "/api/plugins/auth/bindings/probe-uid",
                        body={"nodeId": "node-probe", "serverUsername": "uid_under"},
                        user=admin,
                    )
                self.assertEqual(under_err.exception.status, 502)
                self.assertEqual(under_err.exception.code, "PROBE_FAILED")

                handled, ok_probe = kernel.router.dispatch(
                    "POST",
                    "/api/plugins/auth/bindings/probe-uid",
                    body={"nodeId": "node-probe", "serverUsername": "ok_2101"},
                    user=admin,
                )
                self.assertTrue(handled)
                self.assertEqual(ok_probe["uid"], 2101)
                self.assertEqual(ok_probe["source"], "ssh")
            finally:
                kernel.stop()
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
