"""Local SQLite store for the Central Hub (nodes, users, bindings, sessions, audit).

Always keep this database on the Hub server's local disk, never on NAS/NFS.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Iterable

from rexp.core.state_store import now_iso

_PBKDF2_ITERATIONS = 200_000
_DUMMY_PASSWORD_HASH = f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${'0' * 32}${'0' * 64}"
_HUB_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_POSIX_USERNAME_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
_NODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_AUTH_PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_API_KEY_RAW_RE = re.compile(r"^rexp_[0-9a-f]{48}$")
_LEGACY_LINKS_SETTING_KEY = "auth_legacy_links"
MIN_NON_SYSTEM_UID = 1000
MAX_NON_SYSTEM_UID = 4294967294  # 2**32 - 2 (excludes 4294967295 / (uid_t)-1)
FORBIDDEN_UIDS: frozenset[int] = frozenset({65534, 4294967295})
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")

FORBIDDEN_SYSTEM_SERVER_USERNAMES: frozenset[str] = frozenset({
    "root",
    "daemon",
    "bin",
    "sys",
    "sync",
    "games",
    "man",
    "lp",
    "mail",
    "news",
    "uucp",
    "proxy",
    "www-data",
    "backup",
    "list",
    "irc",
    "gnats",
    "nobody",
    "sshd",
    "systemd-network",
    "systemd-resolve",
    "slurm",
    "munge",
    "sudo",
    "wheel",
    "adm",
})


class AccountBindingError(ValueError):
    """Structured validation or security error for account bindings and legacy linking."""

    def __init__(self, message: str, *, code: str = "INVALID_BINDING", status: int = 400) -> None:
        super().__init__(message)
        self.code = str(code)
        self.status = int(status)


def validate_non_system_uid(raw: object, *, allow_string: bool = False) -> int:
    """Validate a Linux non-system UID: 1000 <= uid <= 4294967294, excluding 65534 (nobody) and 4294967295.

    Rejects booleans, floats, underscores (e.g. `1_000`), non-ASCII digits, system UIDs (< 1000),
    `65534`, and values >= `2**32 - 1`.
    """
    if type(raw) is int:
        uid = raw
    elif allow_string and isinstance(raw, str):
        if not _ASCII_DIGITS_RE.fullmatch(raw):
            raise AccountBindingError(
                f"uid must be strict ASCII digits in [{MIN_NON_SYSTEM_UID}, {MAX_NON_SYSTEM_UID}]",
                code="INVALID_UID",
                status=400,
            )
        uid = int(raw)
    else:
        raise AccountBindingError(
            f"uid must be an integer in [{MIN_NON_SYSTEM_UID}, {MAX_NON_SYSTEM_UID}]",
            code="INVALID_UID",
            status=400,
        )
    if uid < MIN_NON_SYSTEM_UID or uid > MAX_NON_SYSTEM_UID or uid in FORBIDDEN_UIDS:
        raise AccountBindingError(
            f"uid must be a non-system Linux UID in [{MIN_NON_SYSTEM_UID}, {MAX_NON_SYSTEM_UID}] (excluding 65534)",
            code="INVALID_UID",
            status=400,
        )
    return uid


def validate_hub_username(raw: object, *, label: str = "username") -> str:
    if not isinstance(raw, str):
        raise AccountBindingError(f"{label} must be a string", code="INVALID_USERNAME", status=400)
    clean = raw.strip()
    if (
        not clean
        or clean in (".", "..")
        or clean.startswith("-")
        or not _HUB_USERNAME_RE.fullmatch(clean)
    ):
        raise AccountBindingError(
            f"{label} must match [A-Za-z0-9_.-]{{1,64}} and not start with '-'",
            code="INVALID_USERNAME",
            status=400,
        )
    return clean


def validate_node_id(raw: object) -> str:
    if not isinstance(raw, str):
        raise AccountBindingError("node_id must be a string", code="INVALID_NODE_ID", status=400)
    clean = raw.strip()
    if not clean or ".." in clean or not _NODE_ID_RE.fullmatch(clean):
        raise AccountBindingError(
            f"Invalid node_id: {raw!r}",
            code="INVALID_NODE_ID",
            status=400,
        )
    return clean


def validate_posix_username(
    raw: object,
    *,
    label: str = "server_username",
    forbid_system: bool = True,
) -> str:
    if not isinstance(raw, str):
        raise AccountBindingError(
            f"{label} must be a string",
            code="INVALID_SERVER_USERNAME",
            status=400,
        )
    clean = raw.strip()
    if not _POSIX_USERNAME_RE.fullmatch(clean):
        raise AccountBindingError(
            f"{label} must match POSIX regex ^[a-z_][a-z0-9_-]{{0,31}}$",
            code="INVALID_SERVER_USERNAME",
            status=400,
        )
    if forbid_system and clean in FORBIDDEN_SYSTEM_SERVER_USERNAMES:
        raise AccountBindingError(
            f"Binding to privileged system username {clean!r} is forbidden",
            code="PRIVILEGED_ACCOUNT_FORBIDDEN",
            status=403,
        )
    return clean


def validate_auth_provider(raw: object) -> str:
    if not isinstance(raw, str):
        raise AccountBindingError("auth_provider must be a string", code="INVALID_AUTH_PROVIDER", status=400)
    clean = raw.strip().lower()
    if not _AUTH_PROVIDER_RE.fullmatch(clean):
        raise AccountBindingError(
            f"Invalid auth_provider: {raw!r}",
            code="INVALID_AUTH_PROVIDER",
            status=400,
        )
    return clean


def validate_api_key_name(raw: object) -> str:
    if not isinstance(raw, str):
        raise ValueError("name must be a string")
    for ch in raw:
        cp = ord(ch)
        if (
            cp < 0x20
            or cp == 0x7F
            or (0x80 <= cp <= 0x9F)
            or cp in (0x200E, 0x200F, 0x061C)
            or (0x202A <= cp <= 0x202E)
            or (0x2066 <= cp <= 0x2069)
        ):
            raise ValueError("name must not contain control or bidi characters")
    clean_name = raw.strip()
    if not clean_name:
        raise ValueError("name is required")
    if len(clean_name) > 64:
        raise ValueError("name must be at most 64 characters")
    return clean_name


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
        self._lock = threading.RLock()
        self._closed = False
        self._last_used_lock = threading.Lock()
        self._last_used_mono: dict[str, float] = {}
        if str(hub_dir) == ":memory:":
            self.hub_dir = Path(":memory:")
            self.db_path = Path(":memory:")
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._init_schema()
            return
        self.hub_dir = Path(hub_dir).expanduser().resolve()
        self.hub_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db_path = self.hub_dir / "hub.db"
        self._conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self.db_path.chmod(0o600)
        except OSError:
            pass
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def checkpoint_wal(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except sqlite3.Error:
                pass

    def prune_retention(self, *, audit_days: int = 90) -> None:
        """Prune expired sessions, join tokens, long-revoked API keys, and aged audit log rows."""
        now_epoch = time.time()
        now_dt = datetime.now(timezone.utc)
        audit_cutoff = (now_dt - timedelta(days=max(1, int(audit_days)))).isoformat(timespec="seconds")
        with self._lock:
            if self._closed:
                return
            try:
                self._conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now_epoch,))
                self._conn.execute("DELETE FROM join_tokens WHERE expires_at < ?", (now_epoch,))
                self._conn.execute(
                    "DELETE FROM user_api_keys WHERE revoked_at IS NOT NULL AND revoked_at < ?",
                    (audit_cutoff,),
                )
                self._conn.execute("DELETE FROM audit_log WHERE at < ?", (audit_cutoff,))
                self._conn.commit()
            except sqlite3.Error:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA busy_timeout = 15000;
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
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
                    node_instance_id TEXT NOT NULL DEFAULT '',
                    uid INTEGER NOT NULL DEFAULT -1,
                    verified_at TEXT NOT NULL,
                    server_username TEXT NOT NULL DEFAULT '',
                    auth_provider TEXT NOT NULL DEFAULT 'local',
                    linked_legacy_user TEXT,
                    updated_at TEXT,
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
                CREATE TABLE IF NOT EXISTS user_api_keys (
                    id TEXT PRIMARY KEY,
                    auth_subject TEXT NOT NULL,
                    auth_provider TEXT NOT NULL DEFAULT 'forward-auth',
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL DEFAULT 'viewer',
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    last_used_at TEXT,
                    revoked_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_user_api_keys_subject ON user_api_keys(auth_subject);
                CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);
                CREATE INDEX IF NOT EXISTS idx_join_tokens_expires_at ON join_tokens(expires_at);
                CREATE INDEX IF NOT EXISTS idx_audit_log_at ON audit_log(at);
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
            binding_cols = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(user_node_bindings)").fetchall()
            }
            if "server_username" not in binding_cols:
                self._conn.execute(
                    "ALTER TABLE user_node_bindings ADD COLUMN server_username TEXT NOT NULL DEFAULT ''"
                )
                self._conn.execute(
                    "UPDATE user_node_bindings SET server_username = username WHERE server_username IS NULL OR server_username = ''"
                )
            if "auth_provider" not in binding_cols:
                self._conn.execute(
                    "ALTER TABLE user_node_bindings ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'local'"
                )
            if "linked_legacy_user" not in binding_cols:
                self._conn.execute("ALTER TABLE user_node_bindings ADD COLUMN linked_legacy_user TEXT")
            if "updated_at" not in binding_cols:
                self._conn.execute("ALTER TABLE user_node_bindings ADD COLUMN updated_at TEXT")
                self._conn.execute(
                    "UPDATE user_node_bindings SET updated_at = verified_at WHERE updated_at IS NULL"
                )
            api_key_cols = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(user_api_keys)").fetchall()
            }
            if "expires_at" not in api_key_cols:
                self._conn.execute("ALTER TABLE user_api_keys ADD COLUMN expires_at TEXT")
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

            try:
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
                    self._conn.execute(
                        "UPDATE user_node_bindings SET linked_legacy_user=? WHERE linked_legacy_user=?",
                        (final_username, target_username),
                    )
                    self._conn.execute("UPDATE user_notifications SET username=? WHERE username=?", (final_username, target_username))
                    links = self._load_legacy_links_locked()
                    changed_links = False
                    if target_username in links and final_username not in links:
                        links[final_username] = links.pop(target_username)
                        changed_links = True
                    for item in links.values():
                        if item.get("legacy_username") == target_username:
                            item["legacy_username"] = final_username
                            changed_links = True
                    if changed_links:
                        self._save_legacy_links_locked(links)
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
            except Exception:
                self._conn.rollback()
                raise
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

    @staticmethod
    def _format_user_node_binding(row: sqlite3.Row) -> dict:
        raw = dict(row)
        raw_uid = raw.get("uid")
        uid_val = raw_uid if (type(raw_uid) is int and raw_uid > 0) else None
        server_username = (raw.get("server_username") or "").strip() or raw["username"]
        return {
            "username": raw["username"],
            "node_id": raw["node_id"],
            "server_username": server_username,
            "uid": uid_val,
            "node_instance_id": raw.get("node_instance_id") or "",
            "auth_provider": (raw.get("auth_provider") or "local").strip() or "local",
            "linked_legacy_user": raw.get("linked_legacy_user") or None,
            "verified_at": raw.get("verified_at") or "",
            "updated_at": raw.get("updated_at") or raw.get("verified_at") or "",
        }

    def get_binding(self, username: str, node_id: str, node_instance_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM user_node_bindings
                WHERE username=? AND node_id=? AND node_instance_id=? AND uid>=0
                  AND (server_username IS NULL OR server_username='' OR server_username=username)
                """,
                (username, node_id, node_instance_id),
            ).fetchone()
        return dict(row) if row else None

    def set_binding(self, username: str, node_id: str, node_instance_id: str, uid: int) -> dict:
        clean_uid = validate_non_system_uid(uid, allow_string=False)
        now = now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM user_node_bindings WHERE username=? AND node_id=?",
                (username, node_id),
            ).fetchone()
            if existing is not None:
                existing_srv = (existing["server_username"] or "").strip()
                if existing_srv and existing_srv != username:
                    return {
                        "username": username,
                        "node_id": node_id,
                        "node_instance_id": existing["node_instance_id"],
                        "uid": existing["uid"],
                        "verified_at": existing["verified_at"],
                    }
            self._conn.execute(
                """
                INSERT INTO user_node_bindings(
                    username, node_id, node_instance_id, uid, verified_at,
                    server_username, auth_provider, updated_at
                )
                VALUES(?, ?, ?, ?, ?, ?, 'local', ?)
                ON CONFLICT(username, node_id) DO UPDATE SET
                    node_instance_id=excluded.node_instance_id,
                    uid=excluded.uid,
                    verified_at=excluded.verified_at,
                    server_username=excluded.server_username,
                    updated_at=excluded.updated_at
                """,
                (username, node_id, node_instance_id, clean_uid, now, username, now),
            )
            self._conn.commit()
        return {
            "username": username,
            "node_id": node_id,
            "node_instance_id": node_instance_id,
            "uid": clean_uid,
            "verified_at": now,
        }

    def _load_legacy_links_locked(self) -> dict[str, dict]:
        row = self._conn.execute(
            "SELECT value FROM hub_settings WHERE key=?",
            (_LEGACY_LINKS_SETTING_KEY,),
        ).fetchone()
        if not row:
            return {}
        try:
            parsed = json.loads(row["value"])
        except ValueError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        out: dict[str, dict] = {}
        for k, v in parsed.items():
            if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("legacy_username"), str):
                out[k] = {
                    "legacy_username": v["legacy_username"],
                    "auth_provider": str(v.get("auth_provider") or "forward-auth"),
                    "linked_at": str(v.get("linked_at") or ""),
                }
        return out

    def _save_legacy_links_locked(self, links: dict[str, dict]) -> None:
        now = now_iso()
        self._conn.execute(
            """
            INSERT INTO hub_settings(key, value, updated_at)
            VALUES(?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """,
            (_LEGACY_LINKS_SETTING_KEY, json.dumps(links, ensure_ascii=False), now),
        )

    def _set_legacy_link_locked(
        self,
        auth_username: str,
        legacy_username: str,
        *,
        auth_provider: str = "forward-auth",
    ) -> dict:
        links = self._load_legacy_links_locked()
        existing_own = links.get(auth_username)
        if existing_own is not None:
            existing_legacy = str(existing_own.get("legacy_username") or "").strip()
            if existing_legacy and existing_legacy != legacy_username:
                raise AccountBindingError(
                    f"Identity {auth_username!r} is already linked to legacy account {existing_legacy!r}",
                    code="ALREADY_LINKED_TO_ANOTHER_LEGACY",
                    status=409,
                )

        own_bound_row = self._conn.execute(
            """
            SELECT linked_legacy_user FROM user_node_bindings
            WHERE username=? AND linked_legacy_user IS NOT NULL
              AND linked_legacy_user != '' AND linked_legacy_user != ?
            LIMIT 1
            """,
            (auth_username, legacy_username),
        ).fetchone()
        if own_bound_row is not None:
            raise AccountBindingError(
                f"Identity {auth_username!r} is already linked to legacy account {own_bound_row['linked_legacy_user']!r}",
                code="ALREADY_LINKED_TO_ANOTHER_LEGACY",
                status=409,
            )

        for existing_auth, entry in links.items():
            if existing_auth != auth_username and entry.get("legacy_username") == legacy_username:
                raise AccountBindingError(
                    f"Legacy account {legacy_username!r} is already linked to another identity",
                    code="LEGACY_ALREADY_LINKED",
                    status=409,
                )

        other_bound_row = self._conn.execute(
            """
            SELECT username FROM user_node_bindings
            WHERE username != ? AND linked_legacy_user = ?
            LIMIT 1
            """,
            (auth_username, legacy_username),
        ).fetchone()
        if other_bound_row is not None:
            raise AccountBindingError(
                f"Legacy account {legacy_username!r} is already linked to another identity",
                code="LEGACY_ALREADY_LINKED",
                status=409,
            )

        now = now_iso()
        preserved_linked_at = (
            str(existing_own.get("linked_at") or "").strip()
            if (existing_own is not None and existing_own.get("legacy_username") == legacy_username)
            else ""
        )
        record = {
            "legacy_username": legacy_username,
            "auth_provider": auth_provider,
            "linked_at": preserved_linked_at or now,
        }
        links[auth_username] = record
        self._save_legacy_links_locked(links)
        self._conn.execute(
            """
            UPDATE user_node_bindings
            SET linked_legacy_user=?, updated_at=?
            WHERE username=? AND (linked_legacy_user IS NULL OR linked_legacy_user = '')
            """,
            (legacy_username, now, auth_username),
        )
        return dict(record)

    def get_legacy_account_link(self, username: str) -> dict | None:
        clean_user = str(username or "").strip()
        if not clean_user:
            return None
        with self._lock:
            links = self._load_legacy_links_locked()
            entry = links.get(clean_user)
            if entry is not None:
                return dict(entry)
            row = self._conn.execute(
                """
                SELECT linked_legacy_user, auth_provider, updated_at, verified_at
                FROM user_node_bindings
                WHERE username=? AND linked_legacy_user IS NOT NULL AND linked_legacy_user != ''
                ORDER BY node_id ASC LIMIT 1
                """,
                (clean_user,),
            ).fetchone()
        if not row:
            return None
        return {
            "legacy_username": row["linked_legacy_user"],
            "auth_provider": (row["auth_provider"] or "forward-auth"),
            "linked_at": row["updated_at"] or row["verified_at"] or "",
        }

    def list_legacy_account_links(self) -> dict[str, dict]:
        with self._lock:
            links = self._load_legacy_links_locked()
            rows = self._conn.execute(
                """
                SELECT username, linked_legacy_user, auth_provider, updated_at, verified_at
                FROM user_node_bindings
                WHERE linked_legacy_user IS NOT NULL AND linked_legacy_user != ''
                ORDER BY username ASC, node_id ASC
                """
            ).fetchall()
        for row in rows:
            u = row["username"]
            if u not in links:
                links[u] = {
                    "legacy_username": row["linked_legacy_user"],
                    "auth_provider": (row["auth_provider"] or "forward-auth"),
                    "linked_at": row["updated_at"] or row["verified_at"] or "",
                }
        return {k: dict(v) for k, v in sorted(links.items())}

    def list_user_node_bindings(
        self,
        username: str | None = None,
        node_id: str | None = None,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []
        if username is not None:
            clauses.append("username=?")
            params.append(str(username).strip())
        if node_id is not None:
            clauses.append("node_id=?")
            params.append(str(node_id).strip())
        sql = "SELECT * FROM user_node_bindings"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY username ASC, node_id ASC"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._format_user_node_binding(r) for r in rows]

    def upsert_user_node_binding(
        self,
        username: str,
        node_id: str,
        server_username: str,
        *,
        uid: int | None = None,
        auth_provider: str = "forward-auth",
        linked_legacy_user: str | None = None,
    ) -> dict:
        clean_user = validate_hub_username(username, label="username")
        clean_node = validate_node_id(node_id)
        clean_server_user = validate_posix_username(server_username, label="server_username", forbid_system=True)
        clean_provider = validate_auth_provider(auth_provider)

        if uid is not None:
            uid = validate_non_system_uid(uid, allow_string=False)
        clean_linked: str | None = None
        if linked_legacy_user is not None:
            if not isinstance(linked_legacy_user, str):
                raise AccountBindingError(
                    "linked_legacy_user must be a string",
                    code="INVALID_LEGACY_USER",
                    status=400,
                )
            stripped_linked = linked_legacy_user.strip()
            if stripped_linked:
                clean_linked = validate_hub_username(stripped_linked, label="linked_legacy_user")

        now = now_iso()
        stored_uid = uid if uid is not None else -1
        with self._lock:
            try:
                existing_row = self._conn.execute(
                    "SELECT * FROM user_node_bindings WHERE username=? AND node_id=?",
                    (clean_user, clean_node),
                ).fetchone()

                if clean_linked is not None:
                    self._set_legacy_link_locked(clean_user, clean_linked, auth_provider=clean_provider)
                    eff_linked: str | None = clean_linked
                elif existing_row is not None and existing_row["linked_legacy_user"]:
                    eff_linked = existing_row["linked_legacy_user"]
                else:
                    link_info = self._load_legacy_links_locked().get(clean_user)
                    eff_linked = link_info["legacy_username"] if link_info else None

                node_instance_id = ""
                if existing_row is not None and existing_row["node_instance_id"]:
                    prev_srv = (existing_row["server_username"] or "").strip() or existing_row["username"]
                    if prev_srv == clean_server_user and (uid is None or existing_row["uid"] == uid):
                        node_instance_id = existing_row["node_instance_id"]
                        if (
                            uid is None
                            and type(existing_row["uid"]) is int
                            and MIN_NON_SYSTEM_UID <= existing_row["uid"] <= MAX_NON_SYSTEM_UID
                            and existing_row["uid"] not in FORBIDDEN_UIDS
                        ):
                            stored_uid = existing_row["uid"]

                self._conn.execute(
                    """
                    INSERT INTO user_node_bindings(
                        username, node_id, node_instance_id, uid, verified_at,
                        server_username, auth_provider, linked_legacy_user, updated_at
                    )
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(username, node_id) DO UPDATE SET
                        node_instance_id=excluded.node_instance_id,
                        uid=excluded.uid,
                        verified_at=excluded.verified_at,
                        server_username=excluded.server_username,
                        auth_provider=excluded.auth_provider,
                        linked_legacy_user=excluded.linked_legacy_user,
                        updated_at=excluded.updated_at
                    """,
                    (
                        clean_user,
                        clean_node,
                        node_instance_id,
                        stored_uid,
                        now,
                        clean_server_user,
                        clean_provider,
                        eff_linked,
                        now,
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            row = self._conn.execute(
                "SELECT * FROM user_node_bindings WHERE username=? AND node_id=?",
                (clean_user, clean_node),
            ).fetchone()
        return self._format_user_node_binding(row)

    def delete_user_node_binding(
        self,
        username: str,
        node_id: str,
        server_username: str | None = None,
    ) -> bool:
        clean_user = str(username or "").strip()
        clean_node = str(node_id or "").strip()
        if not clean_user or not clean_node:
            return False
        with self._lock:
            if server_username is not None:
                clean_srv = str(server_username).strip()
                cur = self._conn.execute(
                    "DELETE FROM user_node_bindings WHERE username=? AND node_id=? AND server_username=?",
                    (clean_user, clean_node, clean_srv),
                )
            else:
                cur = self._conn.execute(
                    "DELETE FROM user_node_bindings WHERE username=? AND node_id=?",
                    (clean_user, clean_node),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def resolve_node_username(self, username: str, node_id: str) -> str:
        clean_user = str(username or "").strip()
        clean_node = str(node_id or "").strip()
        if not clean_user:
            raise AccountBindingError("username must be non-empty", code="INVALID_USERNAME", status=400)
        if not clean_node:
            return clean_user
        with self._lock:
            row = self._conn.execute(
                "SELECT server_username FROM user_node_bindings WHERE username=? AND node_id=?",
                (clean_user, clean_node),
            ).fetchone()
        if row:
            bound = (row["server_username"] or "").strip()
            if bound:
                return bound
        return clean_user

    def link_legacy_account(
        self,
        auth_username: str,
        legacy_username: str,
        password: str,
        *,
        auth_provider: str = "forward-auth",
        allow_privileged: bool = False,
        extra_privileged_usernames: Iterable[str] = (),
    ) -> dict:
        clean_auth = validate_hub_username(auth_username, label="username")
        clean_legacy = validate_hub_username(legacy_username, label="legacy_username")
        clean_provider = validate_auth_provider(auth_provider)
        if not isinstance(password, str) or not password:
            raise AccountBindingError(
                "password is required",
                code="INVALID_CREDENTIALS",
                status=400,
            )

        with self._lock:
            legacy_snapshot = self.get_user(clean_legacy, include_hash=True)

        # Run 200k-iteration PBKDF2 verification strictly outside self._lock
        if not legacy_snapshot:
            verify_password(password, _DUMMY_PASSWORD_HASH)
            raise AccountBindingError(
                "Invalid legacy username or password",
                code="INVALID_CREDENTIALS",
                status=401,
            )
        expected_hash = str(legacy_snapshot.get("password_hash") or "")
        if not verify_password(password, expected_hash):
            raise AccountBindingError(
                "Invalid legacy username or password",
                code="INVALID_CREDENTIALS",
                status=401,
            )
        if not legacy_snapshot["enabled"]:
            raise AccountBindingError(
                "Legacy account is disabled",
                code="ACCOUNT_DISABLED",
                status=403,
            )

        with self._lock:
            legacy = self.get_user(clean_legacy, include_hash=True)
            if not legacy or str(legacy.get("password_hash") or "") != expected_hash:
                raise AccountBindingError(
                    "Invalid legacy username or password",
                    code="INVALID_CREDENTIALS",
                    status=401,
                )
            if not legacy["enabled"]:
                raise AccountBindingError(
                    "Legacy account is disabled",
                    code="ACCOUNT_DISABLED",
                    status=403,
                )

            legacy_server_user = (legacy.get("server_username") or legacy["username"]).strip()
            # Match rows belonging to legacy_server_user (how service.py stores bindings under
            # Linux username, plus rows under clean_legacy pointing to legacy_server_user).
            legacy_rows = self._conn.execute(
                """
                SELECT * FROM user_node_bindings
                WHERE username IN (?, ?)
                  AND COALESCE(NULLIF(server_username, ''), username) = ?
                ORDER BY CASE WHEN username = ? THEN 0 ELSE 1 END, node_id ASC
                """,
                (clean_legacy, legacy_server_user, legacy_server_user, clean_legacy),
            ).fetchall()
            legacy_owned_rows = self._conn.execute(
                "SELECT * FROM user_node_bindings WHERE username=? ORDER BY node_id ASC",
                (clean_legacy,),
            ).fetchall()

            if not allow_privileged:
                privileged: set[str] = set(FORBIDDEN_SYSTEM_SERVER_USERNAMES)
                privileged.update(
                    str(item).strip().lower()
                    for item in extra_privileged_usernames
                    if str(item).strip()
                )
                admin_rows = self._conn.execute(
                    "SELECT username, server_username FROM users WHERE role='admin'"
                ).fetchall()
                for ar in admin_rows:
                    if ar["username"]:
                        privileged.add(str(ar["username"]).strip().lower())
                    if ar["server_username"]:
                        privileged.add(str(ar["server_username"]).strip().lower())

                admin_binding_rows = self._conn.execute(
                    """
                    SELECT b.server_username
                    FROM user_node_bindings b
                    JOIN users u ON (u.username = b.username OR u.username = b.linked_legacy_user)
                    WHERE u.role = 'admin'
                    """
                ).fetchall()
                for abr in admin_binding_rows:
                    srv = str(abr["server_username"] or "").strip().lower()
                    if srv:
                        privileged.add(srv)

                if legacy["role"] == "admin":
                    raise AccountBindingError(
                        "Non-admin users cannot link an admin legacy account",
                        code="PRIVILEGE_ESCALATION_DENIED",
                        status=403,
                    )
                if clean_legacy.lower() in privileged or legacy_server_user.lower() in privileged:
                    raise AccountBindingError(
                        "Non-admin users cannot link a privileged account",
                        code="PRIVILEGE_ESCALATION_DENIED",
                        status=403,
                    )
                for lrow in (*legacy_rows, *legacy_owned_rows):
                    bound_srv = ((lrow["server_username"] or "").strip() or lrow["username"]).lower()
                    if bound_srv in privileged:
                        raise AccountBindingError(
                            "Non-admin users cannot link a legacy account bound to a privileged server username",
                            code="PRIVILEGE_ESCALATION_DENIED",
                            status=403,
                        )

            try:
                link_record = self._set_legacy_link_locked(
                    clean_auth,
                    clean_legacy,
                    auth_provider=clean_provider,
                )

                adopted = 0
                now = now_iso()
                existing_nodes = {
                    r["node_id"]
                    for r in self._conn.execute(
                        "SELECT node_id FROM user_node_bindings WHERE username=?",
                        (clean_auth,),
                    ).fetchall()
                }
                for lrow in legacy_rows:
                    nid = lrow["node_id"]
                    if nid in existing_nodes:
                        continue
                    bound_srv = (lrow["server_username"] or "").strip() or legacy_server_user
                    if bound_srv.lower() in FORBIDDEN_SYSTEM_SERVER_USERNAMES:
                        continue
                    self._conn.execute(
                        """
                        INSERT INTO user_node_bindings(
                            username, node_id, node_instance_id, uid, verified_at,
                            server_username, auth_provider, linked_legacy_user, updated_at
                        )
                        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            clean_auth,
                            nid,
                            lrow["node_instance_id"] or "",
                            lrow["uid"]
                            if (
                                type(lrow["uid"]) is int
                                and MIN_NON_SYSTEM_UID <= lrow["uid"] <= MAX_NON_SYSTEM_UID
                            )
                            else -1,
                            lrow["verified_at"] or now,
                            bound_srv,
                            clean_provider,
                            clean_legacy,
                            now,
                        ),
                    )
                    existing_nodes.add(nid)
                    adopted += 1
                if clean_legacy == clean_auth:
                    self._conn.execute(
                        """
                        UPDATE user_node_bindings
                        SET auth_provider=?, linked_legacy_user=?, updated_at=?
                        WHERE username=?
                        """,
                        (clean_provider, clean_legacy, now, clean_auth),
                    )

                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            bindings = self.list_user_node_bindings(username=clean_auth)

        return {
            "username": clean_auth,
            "auth_provider": clean_provider,
            "linked_legacy_user": clean_legacy,
            "linked_at": link_record["linked_at"],
            "legacy_role": legacy["role"],
            "legacy_server_username": legacy_server_user,
            "adopted_bindings": adopted,
            "bindings": bindings,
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

    # ---------------- personal API keys --------------------------------
    def create_api_key(
        self,
        *,
        auth_subject: str,
        auth_provider: str = "forward-auth",
        name: str,
        role: str = "viewer",
        expires_in_days: int | None = None,
        audit_actor: str | None = None,
        max_active_keys_per_user: int = 20,
    ) -> dict[str, Any]:
        subject = str(auth_subject or "").strip()
        if not subject:
            raise ValueError("auth_subject is required")
        clean_name = validate_api_key_name(name)
        provider = validate_auth_provider(auth_provider)
        if provider in ("none", "api-key"):
            raise ValueError(f"API keys cannot be bound to auth_provider {provider!r}")
        clean_role = str(role or "viewer").strip().lower()
        if clean_role not in ("admin", "writer", "viewer"):
            raise ValueError(f"Invalid role: {role!r}")
        if expires_in_days is not None:
            if type(expires_in_days) is not int or expires_in_days < 1 or expires_in_days > 365:
                raise ValueError("expires_in_days must be an integer between 1 and 365")

        key_id = f"key_{secrets.token_hex(8)}"
        raw = f"rexp_{secrets.token_hex(24)}"
        key_prefix = raw[:12]
        key_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        created_dt = datetime.now(timezone.utc)
        created_at = created_dt.isoformat(timespec="seconds")
        expires_at = (
            (created_dt + timedelta(days=expires_in_days)).isoformat(timespec="seconds")
            if expires_in_days is not None
            else None
        )
        actor = str(audit_actor or subject).strip() or subject
        audit_detail = json.dumps(
            {
                "keyId": key_id,
                "authSubject": subject,
                "authProvider": provider,
                "name": clean_name,
                "keyPrefix": key_prefix,
                "role": clean_role,
                "expiresAt": expires_at,
            },
            ensure_ascii=False,
        )

        with self._lock:
            if self._closed:
                raise RuntimeError("HubStore is closed")
            if max_active_keys_per_user > 0:
                cnt_row = self._conn.execute(
                    """
                    SELECT COUNT(*) AS c FROM user_api_keys
                    WHERE auth_subject = ? AND auth_provider = ? AND revoked_at IS NULL
                      AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    (subject, provider, created_at),
                ).fetchone()
                if cnt_row is not None and int(cnt_row["c"]) >= int(max_active_keys_per_user):
                    raise ValueError(
                        f"Active API key limit reached ({max_active_keys_per_user}); revoke unused keys first"
                    )
            try:
                self._conn.execute(
                    """
                    INSERT INTO user_api_keys(
                        id, auth_subject, auth_provider, name, key_prefix, key_hash, role, created_at, expires_at, last_used_at, revoked_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                    """,
                    (key_id, subject, provider, clean_name, key_prefix, key_hash, clean_role, created_at, expires_at),
                )
                self._conn.execute(
                    "INSERT INTO audit_log(at, actor, role, action, target_node, target_run, detail) VALUES(?, ?, ?, ?, NULL, NULL, ?)",
                    (created_at, actor, clean_role, "auth.api_key.create", audit_detail),
                )
                self._conn.commit()
            except Exception:
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                raise

        return {
            "id": key_id,
            "authSubject": subject,
            "authProvider": provider,
            "name": clean_name,
            "keyPrefix": key_prefix,
            "role": clean_role,
            "createdAt": created_at,
            "expiresAt": expires_at,
            "lastUsedAt": None,
            "revokedAt": None,
            "apiKey": raw,
        }

    def list_api_keys(
        self,
        *,
        auth_subject: str | None = None,
        auth_provider: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if auth_subject is not None:
            clauses.append("auth_subject = ?")
            params.append(str(auth_subject).strip())
        if auth_provider is not None:
            clauses.append("auth_provider = ?")
            params.append(str(auth_provider).strip().lower())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, auth_subject, auth_provider, name, key_prefix, role, created_at, expires_at, last_used_at, revoked_at
            FROM user_api_keys
            {where_sql}
            ORDER BY created_at DESC, id DESC
        """
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [
            {
                "id": row["id"],
                "authSubject": row["auth_subject"],
                "authProvider": row["auth_provider"],
                "name": row["name"],
                "keyPrefix": row["key_prefix"],
                "role": row["role"],
                "createdAt": row["created_at"],
                "expiresAt": row["expires_at"],
                "lastUsedAt": row["last_used_at"],
                "revokedAt": row["revoked_at"],
            }
            for row in rows
        ]

    def revoke_api_key(
        self,
        key_id: str,
        *,
        auth_subject: str | None = None,
        is_admin: bool = False,
        auth_provider: str | None = None,
        audit_actor: str | None = None,
        audit_role: str | None = None,
    ) -> bool:
        clean_id = str(key_id or "").strip()
        if not clean_id:
            return False
        clean_subject = str(auth_subject).strip() if auth_subject is not None else None
        clean_provider = str(auth_provider).strip().lower() if auth_provider is not None else None
        with self._lock:
            row = self._conn.execute(
                "SELECT id, auth_subject, auth_provider, role, revoked_at FROM user_api_keys WHERE id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return False
            if clean_provider is not None and str(row["auth_provider"] or "").strip().lower() != clean_provider:
                return False
            if not is_admin and (not clean_subject or row["auth_subject"] != clean_subject):
                return False
            if row["revoked_at"] is None:
                revoked_at = now_iso()
                actor = str(audit_actor or clean_subject or ("admin" if is_admin else "system")).strip() or "system"
                eff_role = str(audit_role or ("admin" if is_admin else (row["role"] or "viewer"))).strip().lower()
                audit_detail = json.dumps(
                    {
                        "keyId": row["id"],
                        "authSubject": row["auth_subject"],
                        "authProvider": row["auth_provider"],
                        "isAdmin": bool(is_admin),
                    },
                    ensure_ascii=False,
                )
                try:
                    self._conn.execute(
                        "UPDATE user_api_keys SET revoked_at = ? WHERE id = ?",
                        (revoked_at, row["id"]),
                    )
                    self._conn.execute(
                        "INSERT INTO audit_log(at, actor, role, action, target_node, target_run, detail) VALUES(?, ?, ?, ?, NULL, NULL, ?)",
                        (revoked_at, actor, eff_role, "auth.api_key.revoke", audit_detail),
                    )
                    self._conn.commit()
                except Exception:
                    try:
                        self._conn.rollback()
                    except Exception:
                        pass
                    raise
                with self._last_used_lock:
                    self._last_used_mono.pop(str(row["id"]), None)
            return True

    def revoke_user_api_keys(
        self,
        auth_subject: str,
        *,
        audit_actor: str | None = None,
    ) -> int:
        """Bulk-revoke all active personal API keys belonging to `auth_subject`."""
        subject = str(auth_subject or "").strip()
        if not subject:
            return 0
        ts_iso = now_iso()
        actor = str(audit_actor or subject).strip() or subject
        with self._lock:
            if self._closed:
                return 0
            revoked_ids = [
                str(r["id"])
                for r in self._conn.execute(
                    "SELECT id FROM user_api_keys WHERE auth_subject = ? AND revoked_at IS NULL",
                    (subject,),
                ).fetchall()
            ]
            if not revoked_ids:
                return 0
            cur = self._conn.execute(
                "UPDATE user_api_keys SET revoked_at = ? WHERE auth_subject = ? AND revoked_at IS NULL",
                (ts_iso, subject),
            )
            count = int(cur.rowcount or 0)
            if count > 0:
                self._conn.execute(
                    "INSERT INTO audit_log(at, actor, role, action, target_node, target_run, detail) VALUES(?, ?, ?, ?, NULL, NULL, ?)",
                    (
                        ts_iso,
                        actor,
                        "admin",
                        "auth.api_key.revoke_user",
                        json.dumps({"authSubject": subject, "revokedCount": count}, ensure_ascii=False),
                    ),
                )
            self._conn.commit()
            with self._last_used_lock:
                for key_id in revoked_ids:
                    self._last_used_mono.pop(key_id, None)
            return count

    def verify_api_key(
        self,
        raw_key: str,
        *,
        expected_provider: str | None = None,
    ) -> dict[str, Any] | None:
        if not isinstance(raw_key, str) or not _API_KEY_RAW_RE.fullmatch(raw_key):
            return None
        key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute(
                """
                SELECT id, auth_subject, auth_provider, name, role, expires_at, last_used_at, revoked_at
                FROM user_api_keys
                WHERE key_hash = ?
                """,
                (key_hash,),
            ).fetchone()
            if row is None:
                return None
            row_id = str(row["id"])
            auth_subject = str(row["auth_subject"])
            auth_provider = str(row["auth_provider"] or "")
            name = str(row["name"])
            role = str(row["role"] or "")
            expires_at = row["expires_at"]
            prev_used = row["last_used_at"]
            revoked_at = row["revoked_at"]

        if revoked_at is not None:
            return None
        if role not in ("viewer", "writer", "admin"):
            return None
        if expected_provider is not None:
            exp_prov = str(expected_provider).strip().lower()
            if not exp_prov or auth_provider.strip().lower() != exp_prov:
                return None
        if isinstance(expires_at, str) and expires_at.strip():
            try:
                exp_dt = datetime.fromisoformat(expires_at.strip().replace("Z", "+00:00"))
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) >= exp_dt:
                    return None
            except ValueError:
                return None

        now_mono = time.monotonic()
        should_touch = False
        with self._last_used_lock:
            next_due = self._last_used_mono.get(row_id)
            if next_due is None:
                skip_s = 0.0
                if isinstance(prev_used, str) and prev_used.strip():
                    try:
                        prev_dt = datetime.fromisoformat(prev_used.strip().replace("Z", "+00:00"))
                        if prev_dt.tzinfo is None:
                            prev_dt = prev_dt.replace(tzinfo=timezone.utc)
                        elapsed = (datetime.now(timezone.utc) - prev_dt).total_seconds()
                        if 0.0 <= elapsed < 60.0:
                            skip_s = 60.0 - elapsed
                    except ValueError:
                        skip_s = 0.0
                if skip_s > 0.0:
                    self._last_used_mono[row_id] = now_mono + skip_s
                else:
                    self._last_used_mono[row_id] = now_mono + 60.0
                    should_touch = True
            elif now_mono >= next_due:
                self._last_used_mono[row_id] = now_mono + 60.0
                should_touch = True
            if len(self._last_used_mono) > 4096:
                self._last_used_mono = {k: v for k, v in self._last_used_mono.items() if v > now_mono}

        if should_touch and not self._closed:
            ts_iso = now_iso()
            if str(self.db_path) != ":memory:":
                touch_conn: sqlite3.Connection | None = None
                try:
                    touch_conn = sqlite3.connect(str(self.db_path), timeout=1.0)
                    touch_conn.execute("PRAGMA busy_timeout = 1000;")
                    touch_conn.execute("PRAGMA synchronous = NORMAL;")
                    touch_conn.execute(
                        "UPDATE user_api_keys SET last_used_at = ? WHERE id = ?",
                        (ts_iso, row_id),
                    )
                    touch_conn.commit()
                except sqlite3.OperationalError:
                    with self._last_used_lock:
                        self._last_used_mono[row_id] = time.monotonic() + 30.0
                finally:
                    if touch_conn is not None:
                        try:
                            touch_conn.close()
                        except Exception:
                            pass
            else:
                try:
                    with self._lock:
                        if not self._closed:
                            self._conn.execute(
                                "UPDATE user_api_keys SET last_used_at = ? WHERE id = ?",
                                (ts_iso, row_id),
                            )
                            self._conn.commit()
                except sqlite3.OperationalError:
                    with self._last_used_lock:
                        self._last_used_mono[row_id] = time.monotonic() + 30.0
                    try:
                        with self._lock:
                            self._conn.rollback()
                    except Exception:
                        pass

        return {
            "id": row_id,
            "auth_subject": auth_subject,
            "auth_provider": auth_provider,
            "name": name,
            "role": role,
        }
