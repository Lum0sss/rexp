"""Local SQLite store for the Central Hub (nodes, users, bindings, sessions, audit).

Always keep this database on the Hub server's local disk, never on NAS/NFS.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time

from rexp.core.state_store import now_iso

_PBKDF2_ITERATIONS = 200_000


def hash_password(password: str) -> str:
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters")
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("ascii"), _PBKDF2_ITERATIONS).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations_s, salt, expected = stored.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("ascii"),
            int(iterations_s),
        ).hex()
        return hmac.compare_digest(digest, expected)
    except (ValueError, TypeError):
        return False


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class HubStore:
    def __init__(self, hub_dir: str | Path):
        self.hub_dir = Path(hub_dir).expanduser().resolve()
        self.hub_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db_path = self.hub_dir / "hub.db"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self.db_path.chmod(0o600)
        except OSError:
            pass
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    api_url TEXT NOT NULL,
                    node_instance_id TEXT NOT NULL,
                    token TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    description TEXT NOT NULL DEFAULT '',
                    added_at TEXT NOT NULL,
                    last_seen_at TEXT,
                    last_error TEXT,
                    last_info TEXT
                );
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    role TEXT NOT NULL DEFAULT 'member',
                    server_username TEXT,
                    server_uid INTEGER,
                    password_hash TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS user_node_bindings (
                    username TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    node_instance_id TEXT NOT NULL,
                    uid INTEGER NOT NULL,
                    verified_at TEXT NOT NULL,
                    PRIMARY KEY (username, node_id)
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'web',
                    created_at TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_node TEXT,
                    target_run TEXT,
                    detail TEXT
                );
                CREATE TABLE IF NOT EXISTS join_tokens (
                    token_hash TEXT PRIMARY KEY,
                    created_by TEXT NOT NULL,
                    node_id_hint TEXT,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    used_at TEXT,
                    used_by_node TEXT
                );
                CREATE TABLE IF NOT EXISTS user_notifications (
                    username TEXT PRIMARY KEY,
                    config TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hub_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()
            cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(users)").fetchall()}
            if "server_username" not in cols:
                self._conn.execute("ALTER TABLE users ADD COLUMN server_username TEXT")
                self._conn.execute("UPDATE users SET server_username = username WHERE server_username IS NULL")
            if "server_uid" not in cols:
                self._conn.execute("ALTER TABLE users ADD COLUMN server_uid INTEGER")
            session_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "kind" not in session_cols:
                self._conn.execute("ALTER TABLE sessions ADD COLUMN kind TEXT NOT NULL DEFAULT 'web'")
            self._conn.commit()

    # ---------------- nodes --------------------------------------------
    def upsert_node(
        self,
        *,
        node_id: str,
        api_url: str,
        node_instance_id: str,
        token: str,
        description: str = "",
        info: dict | None = None,
    ) -> dict:
        now = now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO nodes(node_id, api_url, node_instance_id, token, status, description, added_at, last_seen_at, last_error, last_info)
                VALUES(?, ?, ?, ?, 'active', ?, ?, ?, NULL, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    api_url=excluded.api_url,
                    node_instance_id=excluded.node_instance_id,
                    token=excluded.token,
                    description=excluded.description,
                    last_seen_at=excluded.last_seen_at,
                    last_error=NULL,
                    last_info=excluded.last_info
                """,
                (
                    node_id,
                    api_url.rstrip("/"),
                    node_instance_id,
                    token,
                    description,
                    now,
                    now,
                    json.dumps(info, ensure_ascii=False) if info is not None else None,
                ),
            )
            self._conn.commit()
        return self.get_node(node_id, include_secret=False)

    def get_node(self, node_id: str, *, include_secret: bool = False) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        return self._format_node(row, include_secret=include_secret) if row else None

    def list_nodes(self, *, include_secret: bool = False) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM nodes ORDER BY node_id").fetchall()
        return [self._format_node(r, include_secret=include_secret) for r in rows]

    def set_node_status(self, node_id: str, status: str) -> dict:
        if status not in ("active", "maintenance", "disabled"):
            raise ValueError("Node status must be active, maintenance, or disabled")
        with self._lock:
            cur = self._conn.execute("UPDATE nodes SET status=? WHERE node_id=?", (status, node_id))
            self._conn.commit()
            if cur.rowcount == 0:
                raise FileNotFoundError(f"Node {node_id!r} not found")
        return self.get_node(node_id, include_secret=False)

    def update_node_description(self, node_id: str, description: str) -> dict:
        with self._lock:
            cur = self._conn.execute("UPDATE nodes SET description=? WHERE node_id=?", (description.strip(), node_id))
            self._conn.commit()
            if cur.rowcount == 0:
                raise FileNotFoundError(f"Node {node_id!r} not found")
        return self.get_node(node_id, include_secret=False)

    def record_node_health(self, node_id: str, *, info: dict | None = None, error: str | None = None) -> None:
        with self._lock:
            if error is None:
                self._conn.execute(
                    "UPDATE nodes SET last_seen_at=?, last_error=NULL, last_info=COALESCE(?, last_info) WHERE node_id=?",
                    (now_iso(), json.dumps(info, ensure_ascii=False) if info is not None else None, node_id),
                )
            else:
                self._conn.execute("UPDATE nodes SET last_error=? WHERE node_id=?", (error[:500], node_id))
            self._conn.commit()

    def remove_node(self, node_id: str) -> None:
        with self._lock:
            cur = self._conn.execute("DELETE FROM nodes WHERE node_id=?", (node_id,))
            self._conn.execute("DELETE FROM user_node_bindings WHERE node_id=?", (node_id,))
            self._conn.commit()
            if cur.rowcount == 0:
                raise FileNotFoundError(f"Node {node_id!r} not found")

    @staticmethod
    def _format_node(row: sqlite3.Row, *, include_secret: bool) -> dict:
        data = dict(row)
        if not include_secret:
            data.pop("token", None)
        if data.get("last_info"):
            try:
                data["last_info"] = json.loads(data["last_info"])
            except ValueError:
                pass
        return data

    # ---------------- users & bindings ---------------------------------
    def upsert_user(
        self,
        username: str,
        password: str,
        *,
        role: str = "member",
        server_username: str | None = None,
        server_uid: int | None = None,
        enabled: bool = True,
    ) -> dict:
        import re

        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", username):
            raise ValueError("Username must match [A-Za-z0-9_.-]{1,64}")
        target_server_user = (server_username or username).strip()
        if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", target_server_user):
            raise ValueError("server_username must be a valid POSIX username")
        if server_uid is not None and (type(server_uid) is not int or server_uid <= 0):
            raise ValueError("server_uid must be a positive non-root Linux UID")
        if role not in ("member", "admin"):
            raise ValueError("Role must be member or admin")
        pw_hash = hash_password(password)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO users(username, role, server_username, server_uid, password_hash, enabled, created_at)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username) DO UPDATE SET
                    role=excluded.role,
                    server_username=excluded.server_username,
                    server_uid=excluded.server_uid,
                    password_hash=excluded.password_hash,
                    enabled=excluded.enabled
                """,
                (username, role, target_server_user, server_uid, pw_hash, int(bool(enabled)), now_iso()),
            )
            self._conn.commit()
        return self.get_user(username)

    def update_user(
        self,
        target_username: str,
        *,
        new_username: str | None = None,
        password: str | None = None,
        role: str | None = None,
        server_username: str | None = None,
        server_uid: int | None = None,
        clear_server_uid: bool = False,
        enabled: bool | None = None,
    ) -> dict:
        import re

        with self._lock:
            existing = self.get_user(target_username, include_hash=True)
            if not existing:
                raise FileNotFoundError(f"User {target_username!r} not found")
            final_username = (new_username or target_username).strip()
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", final_username):
                raise ValueError("Username must match [A-Za-z0-9_.-]{1,64}")
            if final_username != target_username and self.get_user(final_username):
                raise ValueError(f"Username {final_username!r} already exists")
            final_role = role if role is not None else existing["role"]
            if final_role not in ("member", "admin"):
                raise ValueError("Role must be member or admin")
            final_server_user = (
                server_username.strip() if server_username is not None and server_username.strip()
                else existing["server_username"]
            )
            if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", final_server_user):
                raise ValueError("server_username must be a valid POSIX username")
            if clear_server_uid:
                final_uid = None
            elif server_uid is not None:
                if type(server_uid) is not int or server_uid <= 0:
                    raise ValueError("server_uid must be a positive non-root Linux UID")
                final_uid = server_uid
            else:
                final_uid = existing.get("server_uid")
            final_hash = hash_password(password) if password else existing["password_hash"]
            final_enabled = int(existing["enabled"] if enabled is None else bool(enabled))

            if final_username != target_username:
                self._conn.execute(
                    """
                    UPDATE users SET username=?, role=?, server_username=?, server_uid=?, password_hash=?, enabled=?
                    WHERE username=?
                    """,
                    (final_username, final_role, final_server_user, final_uid, final_hash, final_enabled, target_username),
                )
                self._conn.execute("UPDATE sessions SET username=? WHERE username=?", (final_username, target_username))
                self._conn.execute("UPDATE sessions SET role=? WHERE username=? AND kind='web'", (final_role, final_username))
                self._conn.execute("UPDATE user_node_bindings SET username=? WHERE username=?", (final_username, target_username))
                self._conn.execute("UPDATE user_notifications SET username=? WHERE username=?", (final_username, target_username))
            else:
                self._conn.execute(
                    """
                    UPDATE users SET role=?, server_username=?, server_uid=?, password_hash=?, enabled=?
                    WHERE username=?
                    """,
                    (final_role, final_server_user, final_uid, final_hash, final_enabled, target_username),
                )
                self._conn.execute("UPDATE sessions SET role=? WHERE username=? AND kind='web'", (final_role, target_username))
            self._conn.commit()
        return self.get_user(final_username)

    def change_password(self, username: str, old_password: str, new_password: str) -> dict:
        with self._lock:
            existing = self.get_user(username, include_hash=True)
            if not existing or not verify_password(old_password, existing["password_hash"]):
                raise PermissionError("Current password is incorrect")
            pw_hash = hash_password(new_password)
            self._conn.execute("UPDATE users SET password_hash=? WHERE username=?", (pw_hash, username))
            self._conn.commit()
        return {"ok": True, "username": username}

    def get_user(self, username: str, *, include_hash: bool = False) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if not row:
            return None
        data = dict(row)
        data["enabled"] = bool(data["enabled"])
        data["server_username"] = data.get("server_username") or data["username"]
        if not include_hash:
            data.pop("password_hash", None)
        return data

    def list_users(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT username, role, server_username, server_uid, enabled, created_at FROM users ORDER BY username"
            ).fetchall()
        return [
            {
                **dict(r),
                "server_username": r["server_username"] or r["username"],
                "enabled": bool(r["enabled"]),
            }
            for r in rows
        ]

    def get_binding(self, username: str, node_id: str, node_instance_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM user_node_bindings WHERE username=? AND node_id=? AND node_instance_id=?",
                (username, node_id, node_instance_id),
            ).fetchone()
        return dict(row) if row else None

    def set_binding(self, username: str, node_id: str, node_instance_id: str, uid: int) -> dict:
        now = now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO user_node_bindings(username, node_id, node_instance_id, uid, verified_at)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(username, node_id) DO UPDATE SET
                    node_instance_id=excluded.node_instance_id,
                    uid=excluded.uid,
                    verified_at=excluded.verified_at
                """,
                (username, node_id, node_instance_id, uid, now),
            )
            self._conn.commit()
        return {
            "username": username,
            "node_id": node_id,
            "node_instance_id": node_instance_id,
            "uid": uid,
            "verified_at": now,
        }

    # ---------------- sessions -----------------------------------------
    def create_session(self, username: str, role: str, ttl_seconds: float, *, kind: str = "web") -> dict:
        token = secrets.token_urlsafe(40)
        created_at = now_iso()
        expires_at = time.time() + ttl_seconds
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions(token_hash, username, role, kind, created_at, expires_at, revoked) VALUES(?, ?, ?, ?, ?, ?, 0)",
                (_token_digest(token), username, role, kind, created_at, expires_at),
            )
            self._conn.commit()
        return {"token": token, "username": username, "role": role, "kind": kind, "created_at": created_at, "expires_at": expires_at}

    def get_mcp_token_meta(self, username: str) -> dict:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT created_at, expires_at FROM sessions
                WHERE username=? AND kind='mcp' AND revoked=0 AND expires_at>?
                ORDER BY expires_at DESC LIMIT 1
                """,
                (username, now),
            ).fetchone()
        if not row:
            return {"has_token": False, "created_at": None, "expires_at": None}
        return {"has_token": True, "created_at": row["created_at"], "expires_at": row["expires_at"]}

    def create_mcp_token(self, username: str, ttl_seconds: float = 365 * 86400.0) -> dict:
        with self._lock:
            self._conn.execute("UPDATE sessions SET revoked=1 WHERE username=? AND kind='mcp'", (username,))
            self._conn.commit()
        return self.create_session(username, "member", ttl_seconds, kind="mcp")

    def revoke_mcp_tokens(self, username: str) -> dict:
        with self._lock:
            self._conn.execute("UPDATE sessions SET revoked=1 WHERE username=? AND kind='mcp'", (username,))
            self._conn.commit()
        return {"ok": True}

    def get_session(self, token: str) -> dict | None:
        if not token:
            return None
        digest = _token_digest(token)
        with self._lock:
            row = self._conn.execute(
                "SELECT username, role, created_at, expires_at, revoked FROM sessions WHERE token_hash=?",
                (digest,),
            ).fetchone()
        if not row or row["revoked"] or time.time() >= row["expires_at"]:
            return None
        return dict(row)

    def revoke_session(self, token: str) -> None:
        if not token:
            return
        with self._lock:
            self._conn.execute("UPDATE sessions SET revoked=1 WHERE token_hash=?", (_token_digest(token),))
            self._conn.commit()

    def revoke_user_sessions(self, username: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE sessions SET revoked=1 WHERE username=?", (username,))
            self._conn.commit()

    # ---------------- join tokens (one-time node onboarding) -----------
    def create_join_token(
        self,
        *,
        created_by: str,
        ttl_seconds: float = 900.0,
        node_id_hint: str | None = None,
        description: str = "",
    ) -> dict:
        ttl = max(60.0, min(86400.0, float(ttl_seconds)))
        token = secrets.token_urlsafe(32)
        now = now_iso()
        expires_at = time.time() + ttl
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO join_tokens(token_hash, created_by, node_id_hint, description, created_at, expires_at)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (_token_digest(token), created_by, node_id_hint, description, now, expires_at),
            )
            self._conn.commit()
        return {
            "join_token": token,
            "created_by": created_by,
            "node_id_hint": node_id_hint,
            "description": description,
            "expires_at": expires_at,
            "ttl_seconds": ttl,
        }

    def peek_join_token(self, token: str) -> dict | None:
        if not token:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT created_by, node_id_hint, description, expires_at, used_at FROM join_tokens WHERE token_hash=?",
                (_token_digest(token),),
            ).fetchone()
        if not row or row["used_at"] is not None or time.time() >= row["expires_at"]:
            return None
        return dict(row)

    def consume_join_token(self, token: str, used_by_node: str) -> dict | None:
        if not token:
            return None
        digest = _token_digest(token)
        now = now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT created_by, node_id_hint, description, expires_at, used_at FROM join_tokens WHERE token_hash=?",
                (digest,),
            ).fetchone()
            if not row or row["used_at"] is not None or time.time() >= row["expires_at"]:
                return None
            cur = self._conn.execute(
                "UPDATE join_tokens SET used_at=?, used_by_node=? WHERE token_hash=? AND used_at IS NULL",
                (now, used_by_node, digest),
            )
            self._conn.commit()
            if cur.rowcount != 1:
                return None
        return dict(row)

    # ---------------- notifications & hub settings ---------------------
    def get_user_notifications(self, username: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT config FROM user_notifications WHERE username=?",
                (username,),
            ).fetchone()
        if not row:
            return {}
        try:
            data = json.loads(row["config"])
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}

    def set_user_notifications(self, username: str, config: dict) -> dict:
        if not isinstance(config, dict):
            raise ValueError("Notification config must be a JSON object")
        now = now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO user_notifications(username, config, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(username) DO UPDATE SET config=excluded.config, updated_at=excluded.updated_at
                """,
                (username, json.dumps(config, ensure_ascii=False), now),
            )
            self._conn.commit()
        return config

    def get_hub_setting(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM hub_settings WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["value"])
        except ValueError:
            return None

    def set_hub_setting(self, key: str, value: dict) -> dict:
        now = now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hub_settings(key, value, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )
            self._conn.commit()
        return value

    # ---------------- audit --------------------------------------------
    def record_audit(
        self,
        *,
        actor: str,
        role: str,
        action: str,
        target_node: str | None = None,
        target_run: str | None = None,
        detail: dict | str | None = None,
    ) -> None:
        detail_text = json.dumps(detail, ensure_ascii=False) if isinstance(detail, dict) else detail
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_log(at, actor, role, action, target_node, target_run, detail) VALUES(?, ?, ?, ?, ?, ?, ?)",
                (now_iso(), actor, role, action, target_node, target_run, detail_text),
            )
            self._conn.commit()

    def list_audit(self, limit: int = 100) -> list[dict]:
        limit = max(1, min(500, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, at, actor, role, action, target_node, target_run, detail FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            if item.get("detail"):
                try:
                    item["detail"] = json.loads(item["detail"])
                except ValueError:
                    pass
            result.append(item)
        return result
