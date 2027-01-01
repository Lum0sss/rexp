"""Module plugin & SQLite-backed scheduler for Google Colab (`google-colab-cli`).

Provides `ColabScheduler` supporting:
- `ephemeral` execution via `colab run`
- `pooled` execution via `colab ssh -s <session> -- <cmd>` with idle auto-`stop`
- CCU balance & burn-rate guard (`minCcuBalance`, `maxBurnRate`)
- Per-account concurrency limits (queueing + optional hard rejection)
- Mandatory `confirm=true` guard on job cancellation

Mounts REST routes under `/api/plugins/colab/*`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from rexp.hub.kernel.contracts import parse_strict_bool, parse_strict_int
from rexp.hub.kernel.host import RouteError
from rexp.hub.kernel.ownership import caller_identity
from rexp.hub.plugins.providers.colab import (
    ColabCliUnavailableError,
    ColabConcurrencyError,
    ColabGuardError,
    ColabNotConfiguredError,
    ColabProvider,
    tightest_max_burn_rate,
    validate_colab_accelerator,
    validate_colab_ident,
    validate_non_negative_finite,
    validate_optional_positive_rate,
)

TERMINAL_JOB_STATES = frozenset({"completed", "failed", "cancelled"})
VALID_JOB_MODES = frozenset({"ephemeral", "pooled"})


class ColabForbiddenPathError(PermissionError):
    """Raised when a submitted script path is not inside configured `allowedScriptRoots`."""


class ColabForbiddenError(PermissionError):
    """Raised when a non-admin caller attempts to access or mutate another user's Colab job or session."""


def _is_colab_session_already_gone_error(exc: BaseException) -> bool:
    """Return True when `colab stop` reports the session no longer exists on the server."""
    msg = str(exc or "").strip().lower()
    return any(
        needle in msg
        for needle in (
            "not found",
            "no active session",
            "does not exist",
            "already stopped",
        )
    )


def _now_ms() -> int:
    return int(time.time() * 1000)


def _require_authenticated(req: dict[str, Any]) -> Any:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    return user


def _require_writer(req: dict[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", None) == "viewer":
        raise RouteError(403, "Write access denied for viewer role", code="FORBIDDEN")
    return user


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=2.0)
        return
    except Exception:
        pass
    try:
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _popen_kwargs() -> dict[str, Any]:
    kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
        "shell": False,
    }
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kw["start_new_session"] = True
    return kw


def _infer_sqlite_path(ctx: Any, cfg: Mapping[str, Any]) -> str:
    explicit = str(cfg.get("sqlitePath") or cfg.get("dbPath") or "").strip()
    if explicit:
        return explicit
    store = getattr(ctx, "store", None)
    conn = getattr(store, "_conn", None)
    if conn is not None:
        try:
            rows = conn.execute("PRAGMA database_list").fetchall()
            for row in rows:
                file_path = str(row[2] or "").strip()
                if file_path:
                    return str(Path(file_path).parent / "colab_scheduler.db")
        except Exception:
            pass
    return ":memory:"


class ColabScheduler:
    """SQLite-persisted Google Colab job scheduler with ephemeral & pooled modes."""

    def __init__(
        self,
        provider: ColabProvider,
        *,
        db_path: str | Path = ":memory:",
        work_dir: str | Path | None = None,
        allowed_script_roots: Sequence[str | Path] | None = None,
        min_ccu_balance: float = 0.0,
        max_burn_rate: float | None = None,
        max_concurrency_per_account: int | None = None,
        default_idle_timeout_s: float = 300.0,
        reap_interval_s: float = 5.0,
        max_log_chars: int = 200_000,
        auto_start: bool = True,
        slurm_lease_checker: Callable[[str, str], bool] | None = None,
        slurm_manager_getter: Callable[[], Any] | None = None,
    ) -> None:
        self.provider = provider
        self.db_path = str(db_path)
        self._slurm_lease_checker = slurm_lease_checker
        self._slurm_manager_getter = slurm_manager_getter
        self.min_ccu_balance = validate_non_negative_finite(min_ccu_balance, "minCcuBalance")
        self.max_burn_rate = validate_optional_positive_rate(max_burn_rate, "maxBurnRate")
        self.max_concurrency_per_account = (
            max(1, int(max_concurrency_per_account)) if max_concurrency_per_account is not None else None
        )
        self.default_idle_timeout_s = max(0.0, float(default_idle_timeout_s))
        self.reap_interval_s = max(0.02, float(reap_interval_s))
        self.max_log_chars = max(4096, int(max_log_chars))
        self.allowed_script_roots: tuple[Path, ...] = tuple(
            Path(str(r)).expanduser().resolve()
            for r in (allowed_script_roots or ())
            if str(r or "").strip()
        )

        if work_dir is not None:
            self._work_dir = Path(work_dir)
            self._work_dir.mkdir(parents=True, exist_ok=True)
            self._owns_work_dir = False
        else:
            self._work_dir = Path(tempfile.mkdtemp(prefix="rexp-colab-work-"))
            self._owns_work_dir = True

        self._db_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._cond = threading.Condition(self._state_lock)
        self._stop_event = threading.Event()
        self._closed = False

        self._running_by_account: dict[str, set[str]] = {}
        self._pending_sessions_by_account: dict[str, int] = {}
        self._job_caller_is_admin: dict[str, bool] = {}
        self._account_locks: dict[str, threading.RLock] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._cancelled_jobs: set[str] = set()
        self._worker_threads: set[threading.Thread] = set()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._recover_interrupted_rows()

        self._reaper_thread: threading.Thread | None = None
        if auto_start:
            self.start()

    def _init_schema(self) -> None:
        with self._db_lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS colab_jobs (
                    job_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    account TEXT NOT NULL,
                    gpu TEXT,
                    tpu TEXT,
                    high_mem INTEGER NOT NULL DEFAULT 0,
                    session_name TEXT,
                    script_path TEXT,
                    command TEXT NOT NULL,
                    args_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL,
                    exit_code INTEGER,
                    error TEXT,
                    logs TEXT NOT NULL DEFAULT '',
                    ccu_balance_at_submit REAL,
                    idle_timeout_s REAL NOT NULL DEFAULT 300.0,
                    min_ccu_balance REAL NOT NULL DEFAULT 0.0,
                    max_burn_rate REAL,
                    created_at_ms INTEGER NOT NULL,
                    started_at_ms INTEGER,
                    finished_at_ms INTEGER,
                    updated_at_ms INTEGER NOT NULL,
                    submitted_by TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_colab_jobs_acct_status
                    ON colab_jobs (account, status, created_at_ms);
                CREATE INDEX IF NOT EXISTS idx_colab_jobs_created
                    ON colab_jobs (created_at_ms DESC);

                CREATE TABLE IF NOT EXISTS colab_pooled_sessions (
                    account TEXT NOT NULL,
                    session_name TEXT NOT NULL,
                    gpu TEXT,
                    tpu TEXT,
                    high_mem INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    active_job_id TEXT,
                    idle_timeout_s REAL NOT NULL DEFAULT 300.0,
                    created_at_ms INTEGER NOT NULL,
                    last_used_at_ms INTEGER NOT NULL,
                    stopped_at_ms INTEGER,
                    created_by TEXT,
                    PRIMARY KEY (account, session_name)
                );
                CREATE INDEX IF NOT EXISTS idx_colab_pool_acct_status
                    ON colab_pooled_sessions (account, status, last_used_at_ms);

                CREATE TABLE IF NOT EXISTS colab_session_owners (
                    account TEXT NOT NULL,
                    session_name TEXT NOT NULL,
                    created_by TEXT,
                    created_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (account, session_name)
                );
                """
            )
            cols = {
                str(r[1])
                for r in self._conn.execute("PRAGMA table_info(colab_jobs)").fetchall()
            }
            if "max_burn_rate" not in cols:
                self._conn.execute("ALTER TABLE colab_jobs ADD COLUMN max_burn_rate REAL")
            pool_info = self._conn.execute("PRAGMA table_info(colab_pooled_sessions)").fetchall()
            pool_cols = {str(r[1]) for r in pool_info}
            if "created_by" not in pool_cols:
                self._conn.execute("ALTER TABLE colab_pooled_sessions ADD COLUMN created_by TEXT")
                pool_info = self._conn.execute("PRAGMA table_info(colab_pooled_sessions)").fetchall()
            pool_pk = [str(r[1]) for r in sorted((r for r in pool_info if int(r[5] or 0) > 0), key=lambda r: int(r[5]))]
            if pool_pk != ["account", "session_name"]:
                self._conn.executescript(
                    """
                    CREATE TABLE colab_pooled_sessions_v2 (
                        account TEXT NOT NULL,
                        session_name TEXT NOT NULL,
                        gpu TEXT,
                        tpu TEXT,
                        high_mem INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL,
                        active_job_id TEXT,
                        idle_timeout_s REAL NOT NULL DEFAULT 300.0,
                        created_at_ms INTEGER NOT NULL,
                        last_used_at_ms INTEGER NOT NULL,
                        stopped_at_ms INTEGER,
                        created_by TEXT,
                        PRIMARY KEY (account, session_name)
                    );
                    INSERT OR REPLACE INTO colab_pooled_sessions_v2 (
                        account, session_name, gpu, tpu, high_mem, status,
                        active_job_id, idle_timeout_s, created_at_ms, last_used_at_ms, stopped_at_ms, created_by
                    )
                    SELECT account, session_name, gpu, tpu, high_mem, status,
                           active_job_id, idle_timeout_s, created_at_ms, last_used_at_ms, stopped_at_ms, created_by
                      FROM colab_pooled_sessions;
                    DROP TABLE colab_pooled_sessions;
                    ALTER TABLE colab_pooled_sessions_v2 RENAME TO colab_pooled_sessions;
                    CREATE INDEX IF NOT EXISTS idx_colab_pool_acct_status
                        ON colab_pooled_sessions (account, status, last_used_at_ms);
                    """
                )
            owner_info = self._conn.execute("PRAGMA table_info(colab_session_owners)").fetchall()
            owner_pk = [str(r[1]) for r in sorted((r for r in owner_info if int(r[5] or 0) > 0), key=lambda r: int(r[5]))]
            if owner_pk != ["account", "session_name"]:
                self._conn.executescript(
                    """
                    CREATE TABLE colab_session_owners_v2 (
                        account TEXT NOT NULL,
                        session_name TEXT NOT NULL,
                        created_by TEXT,
                        created_at_ms INTEGER NOT NULL,
                        PRIMARY KEY (account, session_name)
                    );
                    INSERT OR REPLACE INTO colab_session_owners_v2 (account, session_name, created_by, created_at_ms)
                    SELECT account, session_name, created_by, created_at_ms FROM colab_session_owners;
                    DROP TABLE colab_session_owners;
                    ALTER TABLE colab_session_owners_v2 RENAME TO colab_session_owners;
                    """
                )
            self._conn.commit()

    def _recover_interrupted_rows(self) -> None:
        now = _now_ms()
        with self._db_lock:
            self._conn.execute(
                """
                UPDATE colab_jobs
                   SET status = 'failed',
                       error = COALESCE(NULLIF(error, ''), 'Interrupted before completion'),
                       finished_at_ms = COALESCE(finished_at_ms, ?),
                       updated_at_ms = ?
                 WHERE status = 'running'
                """,
                (now, now),
            )
            self._conn.execute(
                """
                UPDATE colab_pooled_sessions
                   SET status = 'ready',
                       active_job_id = NULL,
                       last_used_at_ms = CASE WHEN status = 'stopping' THEN last_used_at_ms ELSE ? END
                 WHERE status IN ('busy', 'stopping')
                """,
                (now,),
            )
            self._conn.commit()

    def start(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            if self._reaper_thread is not None and self._reaper_thread.is_alive():
                return
            self._stop_event.clear()
            t = threading.Thread(target=self._reaper_loop, name="rexp-colab-reaper", daemon=True)
            self._reaper_thread = t
            t.start()

    def _reaper_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.reap_interval_s):
            if self._stop_event.is_set():
                break
            try:
                self.reap_idle_sessions()
            except Exception:
                continue

    def _account_limit(self, account: str) -> int:
        prov_limit = self.provider.get_account_max_concurrency(account)
        if self.max_concurrency_per_account is not None:
            return min(self.max_concurrency_per_account, prov_limit) if prov_limit > 0 else self.max_concurrency_per_account
        return max(1, prov_limit)

    def _effective_min_ccu(self, account: str, requested: Any = None) -> float:
        acct_min = self.provider.get_account_min_ccu(account)
        req_min = validate_non_negative_finite(requested, "minCcuBalance") if requested is not None else 0.0
        return max(0.0, self.min_ccu_balance, acct_min, req_min)

    def _effective_max_burn_rate(self, account: str, requested: Any = None) -> float | None:
        acct_burn = self.provider.get_account_max_burn_rate(account)
        return tightest_max_burn_rate(self.max_burn_rate, acct_burn, requested)

    def _resolve_allowed_script(self, script: str) -> str:
        raw = str(script or "").strip()
        if any(ch in raw for ch in ("\r", "\n", "\x00")):
            raise ColabForbiddenPathError("Script path contains invalid control characters")
        if not self.allowed_script_roots:
            raise ColabForbiddenPathError(
                "Submitting server-side script paths requires explicitly configured allowedScriptRoots"
            )
        resolved = Path(raw).expanduser().resolve(strict=False)
        if not any(resolved.is_relative_to(root) for root in self.allowed_script_roots):
            raise ColabForbiddenPathError(
                f"Script path is outside configured allowedScriptRoots: {raw!r}"
            )
        if not resolved.is_file():
            raise ValueError(f"Script file does not exist: {raw}")
        return str(resolved)

    def _account_lock(self, account: str) -> threading.RLock:
        with self._state_lock:
            lk = self._account_locks.get(account)
            if lk is None:
                lk = threading.RLock()
                self._account_locks[account] = lk
            return lk

    def _count_occupied_locked(self, acct_name: str, live_names: set[str]) -> tuple[int, int]:
        """Compute `(occupied_slots, limit)` while caller holds `self._state_lock`."""
        limit = self._account_limit(acct_name)
        running_ids = set(self._running_by_account.get(acct_name, set()))
        pending_sessions = self._pending_sessions_by_account.get(acct_name, 0)
        with self._db_lock:
            if self._closed:
                tracked_names: set[str] = set()
                running_rows: list[sqlite3.Row] = []
            else:
                pool_rows = self._conn.execute(
                    "SELECT session_name FROM colab_pooled_sessions WHERE account = ? AND status IN ('ready', 'busy', 'stopping', 'slurm_attached')",
                    (acct_name,),
                ).fetchall()
                tracked_names = {str(r["session_name"]) for r in pool_rows}
                if running_ids:
                    placeholders = ",".join("?" for _ in running_ids)
                    running_rows = self._conn.execute(
                        f"SELECT job_id, session_name FROM colab_jobs WHERE job_id IN ({placeholders})",
                        tuple(running_ids),
                    ).fetchall()
                else:
                    running_rows = []

        union_sessions = live_names | tracked_names
        extra_running_jobs = sum(
            1
            for r in running_rows
            if not (r["session_name"] and str(r["session_name"]) in union_sessions)
        )
        # Account for running jobs whose DB row was not yet returned or had no session_name
        missing_rows = max(0, len(running_ids) - len(running_rows))
        occupied = len(union_sessions) + extra_running_jobs + missing_rows + pending_sessions
        return occupied, limit

    def count_active_sessions_and_jobs(self, account: str) -> tuple[int, int]:
        """Return `(occupied_slots, account_limit)` counting live sessions, tracked pools, pending creations & running jobs."""
        acct_name = self.provider.resolve_account(account)["name"]
        live_sessions = self.provider.list_active_sessions_for_account(account=acct_name)
        live_names = {str(s["name"]) for s in live_sessions}
        with self._state_lock:
            return self._count_occupied_locked(acct_name, live_names)

    def create_session(
        self,
        *,
        name: str | None = None,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        account: str | None = None,
        min_ccu_balance: float | None = None,
        max_burn_rate: float | None = None,
        pooled: bool = False,
        idle_timeout_s: float | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """Atomically verify account concurrency, reserve slot, create session, and register metadata."""
        acct_name = self.provider.resolve_account(account)["name"]
        eff_min = self._effective_min_ccu(acct_name, min_ccu_balance)
        eff_max_burn = self._effective_max_burn_rate(acct_name, max_burn_rate)

        with self._account_lock(acct_name):
            live_sessions = self.provider.list_active_sessions_for_account(account=acct_name)
            live_names = {str(s["name"]) for s in live_sessions}
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("ColabScheduler is closed")
                occupied, limit = self._count_occupied_locked(acct_name, live_names)
                if occupied >= limit:
                    raise ColabConcurrencyError(
                        f"Account '{acct_name}' already has {occupied}/{limit} active session(s)/job(s); "
                        "stop or wait for completion before creating another session"
                    )
                self._pending_sessions_by_account[acct_name] = (
                    self._pending_sessions_by_account.get(acct_name, 0) + 1
                )

            created_ok = False
            try:
                res = self.provider.create_session(
                    name=name,
                    gpu=gpu,
                    tpu=tpu,
                    high_mem=high_mem,
                    account=acct_name,
                    min_ccu_balance=eff_min if eff_min > 0.0 else None,
                    max_burn_rate=eff_max_burn,
                )
                self.record_session_owner(res["name"], account=res["account"], created_by=created_by)
                if pooled:
                    res["pooledSession"] = self.register_pooled_session(
                        res["name"],
                        account=res["account"],
                        gpu=res.get("gpu"),
                        tpu=res.get("tpu"),
                        high_mem=bool(res.get("highMem")),
                        idle_timeout_s=idle_timeout_s,
                        created_by=created_by,
                    )
                created_ok = True
                return res
            finally:
                with self._state_lock:
                    remaining = self._pending_sessions_by_account.get(acct_name, 0) - 1
                    if remaining > 0:
                        self._pending_sessions_by_account[acct_name] = remaining
                    else:
                        self._pending_sessions_by_account.pop(acct_name, None)
                    if not created_ok:
                        self._dispatch_account_locked(acct_name)
                    self._cond.notify_all()

    def _get_session_owner_locked(
        self,
        session_name: str,
        *,
        account: str | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """Return `(created_by, pooled_status, account)` while holding `_state_lock` and `_db_lock`."""
        if self._closed:
            return None, None, None
        clean_acct = str(account or "").strip() or None
        if clean_acct is not None:
            prow = self._conn.execute(
                "SELECT account, status, created_by FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                (clean_acct, session_name),
            ).fetchone()
            orow = self._conn.execute(
                "SELECT account, created_by FROM colab_session_owners WHERE account = ? AND session_name = ?",
                (clean_acct, session_name),
            ).fetchone()
        else:
            prows = self._conn.execute(
                "SELECT account, status, created_by FROM colab_pooled_sessions WHERE session_name = ?",
                (session_name,),
            ).fetchall()
            orows = self._conn.execute(
                "SELECT account, created_by FROM colab_session_owners WHERE session_name = ?",
                (session_name,),
            ).fetchall()
            distinct_accts = {str(r["account"]) for r in prows} | {str(r["account"]) for r in orows}
            if len(distinct_accts) > 1:
                return None, None, None
            prow = prows[0] if prows else None
            orow = orows[0] if orows else None
        owner: str | None = None
        if prow is not None and "created_by" in prow.keys() and prow["created_by"]:
            owner = str(prow["created_by"]).strip() or None
        elif orow is not None and orow["created_by"]:
            owner = str(orow["created_by"]).strip() or None
        status = str(prow["status"]) if prow is not None else None
        acct = (
            str(prow["account"])
            if prow is not None
            else (str(orow["account"]) if orow is not None else None)
        )
        return owner, status, acct

    def _has_active_slurm_lease_or_jobs(self, account: str, session_name: str) -> bool:
        """Fail-closed check whether `(account, session_name)` is leased to Slurm or has active Slurm jobs."""
        clean_acct = str(account or "").strip()
        clean_sess = str(session_name or "").strip()
        if not clean_sess:
            return False
        with self._db_lock:
            if not self._closed:
                row = self._conn.execute(
                    "SELECT status FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                    (clean_acct, clean_sess),
                ).fetchone()
                if row is not None and str(row["status"]) == "slurm_attached":
                    return True
        if self._slurm_lease_checker is not None:
            try:
                if bool(self._slurm_lease_checker(clean_acct, clean_sess)):
                    return True
            except Exception:
                return True
        if self._slurm_manager_getter is not None:
            try:
                mgr = self._slurm_manager_getter()
            except Exception:
                return True
            if mgr is not None and hasattr(mgr, "get_attachment"):
                candidate_ids = [f"{clean_acct}:{clean_sess}"]
                try:
                    if clean_acct == self.provider.resolve_account(None)["name"]:
                        candidate_ids.append(clean_sess)
                except Exception:
                    pass
                for cid in candidate_ids:
                    try:
                        att = mgr.get_attachment("colab", cid)
                    except Exception:
                        return True
                    if isinstance(att, Mapping) and str(att.get("status") or "").strip().lower() in (
                        "attached",
                        "attaching",
                    ):
                        node_name = str(att.get("nodeName") or "").strip()
                        if node_name and hasattr(mgr, "find_active_jobs_on_node"):
                            try:
                                active_jobs = mgr.find_active_jobs_on_node(node_name)
                                if active_jobs:
                                    return True
                            except Exception:
                                return True
                        # An active Slurm attachment itself holds a lease on this runtime
                        return True
        return False

    def mark_session_slurm_attached(
        self,
        session_name: str,
        *,
        account: str | None = None,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        idle_timeout_s: float | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """Acquire a `slurm_attached` lease on a Colab session so idle reaping cannot stop it."""
        clean_sess = validate_colab_ident(session_name, "session")
        acct_name = self.provider.resolve_account(account)["name"]
        eff_idle = (
            max(0.0, float(idle_timeout_s))
            if idle_timeout_s is not None
            else self.default_idle_timeout_s
        )
        now = _now_ms()
        with self._account_lock(acct_name):
            with self._state_lock:
                with self._db_lock:
                    if self._closed:
                        raise RuntimeError("ColabScheduler is closed")
                    existing = self._conn.execute(
                        "SELECT status FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                        (acct_name, clean_sess),
                    ).fetchone()
                    if existing is not None and str(existing["status"]) in ("busy", "stopping"):
                        raise RuntimeError(
                            f"Colab session '{acct_name}:{clean_sess}' is currently {existing['status']!r} "
                            "and cannot acquire a slurm_attached lease"
                        )
                    self._conn.execute(
                        """
                        INSERT INTO colab_pooled_sessions (
                            account, session_name, gpu, tpu, high_mem, status,
                            active_job_id, idle_timeout_s, created_at_ms, last_used_at_ms, stopped_at_ms, created_by
                        ) VALUES (?, ?, ?, ?, ?, 'slurm_attached', NULL, ?, ?, ?, NULL, ?)
                        ON CONFLICT(account, session_name) DO UPDATE SET
                            status = 'slurm_attached',
                            active_job_id = NULL,
                            last_used_at_ms = excluded.last_used_at_ms,
                            stopped_at_ms = NULL,
                            created_by = COALESCE(excluded.created_by, colab_pooled_sessions.created_by)
                        """,
                        (
                            acct_name,
                            clean_sess,
                            gpu,
                            tpu,
                            1 if high_mem else 0,
                            eff_idle,
                            now,
                            now,
                            str(created_by).strip() or None if created_by else None,
                        ),
                    )
                    self._conn.commit()
                    row = self._conn.execute(
                        "SELECT * FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                        (acct_name, clean_sess),
                    ).fetchone()
                    assert row is not None
                    return self._row_to_pooled_session(row)

    def release_session_slurm_attached(
        self,
        session_name: str,
        *,
        account: str | None = None,
        mark_stopped: bool = False,
    ) -> dict[str, Any] | None:
        """Release a `slurm_attached` lease back to `ready` (or `stopped`), resetting idle timer cleanly."""
        clean_sess = validate_colab_ident(session_name, "session")
        acct_name = self.provider.resolve_account(account)["name"]
        now = _now_ms()
        with self._account_lock(acct_name):
            with self._state_lock:
                with self._db_lock:
                    if self._closed:
                        return None
                    if mark_stopped:
                        cur = self._conn.execute(
                            """
                            UPDATE colab_pooled_sessions
                               SET status = 'stopped',
                                   active_job_id = NULL,
                                   stopped_at_ms = ?
                             WHERE account = ? AND session_name = ? AND status = 'slurm_attached'
                            """,
                            (now, acct_name, clean_sess),
                        )
                    else:
                        cur = self._conn.execute(
                            """
                            UPDATE colab_pooled_sessions
                               SET status = 'ready',
                                   active_job_id = NULL,
                                   last_used_at_ms = ?
                             WHERE account = ? AND session_name = ? AND status = 'slurm_attached'
                            """,
                            (now, acct_name, clean_sess),
                        )
                    self._conn.commit()
                    if cur.rowcount != 1:
                        return None
                    row = self._conn.execute(
                        "SELECT * FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                        (acct_name, clean_sess),
                    ).fetchone()
                self._dispatch_account_locked(acct_name)
                self._cond.notify_all()
                return self._row_to_pooled_session(row) if row is not None else None

    def _drain_idle_pooled_sessions_for_account(
        self,
        account: str,
        *,
        owner_only: str | None = None,
    ) -> list[str]:
        """Stop idle `ready` pooled sessions on `account` (scoped to `owner_only` for non-admins)."""
        candidates: list[str] = []
        with self._state_lock:
            with self._db_lock:
                if self._closed:
                    return []
                if owner_only is not None:
                    rows = self._conn.execute(
                        "SELECT session_name FROM colab_pooled_sessions WHERE account = ? AND status = 'ready' AND created_by = ?",
                        (account, owner_only),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT session_name FROM colab_pooled_sessions WHERE account = ? AND status = 'ready'",
                        (account,),
                    ).fetchall()
                raw_names = [str(r["session_name"]) for r in rows]

        for sess_name in raw_names:
            if self._has_active_slurm_lease_or_jobs(account, sess_name):
                continue
            with self._state_lock:
                with self._db_lock:
                    if self._closed:
                        break
                    cur = self._conn.execute(
                        "UPDATE colab_pooled_sessions SET status = 'stopping' WHERE account = ? AND session_name = ? AND status = 'ready'",
                        (account, sess_name),
                    )
                    if cur.rowcount == 1:
                        self._conn.commit()
                        candidates.append(sess_name)

        stopped: list[str] = []
        failed: list[tuple[str, str]] = []
        for sess_name in candidates:
            try:
                self.provider.stop_session(sess_name, account=account)
            except Exception as exc:
                if _is_colab_session_already_gone_error(exc):
                    self.mark_session_stopped(sess_name, account=account, dispatch=False)
                    stopped.append(sess_name)
                    continue
                self.restore_session_ready(sess_name, account=account)
                failed.append((sess_name, str(exc)))
                continue
            self.mark_session_stopped(sess_name, account=account, dispatch=False)
            stopped.append(sess_name)
        if failed:
            details = "; ".join(f"{name}: {err}" for name, err in failed)
            raise RuntimeError(f"Failed to stop idle pooled session(s) on account '{account}': {details}")
        return stopped

    def _row_to_job(self, row: sqlite3.Row) -> dict[str, Any]:
        try:
            args = json.loads(row["args_json"] or "[]")
        except ValueError:
            args = []
        raw_max_burn = row["max_burn_rate"] if "max_burn_rate" in row.keys() else None
        return {
            "jobId": row["job_id"],
            "name": row["name"],
            "mode": row["mode"],
            "account": row["account"],
            "gpu": row["gpu"],
            "tpu": row["tpu"],
            "highMem": bool(row["high_mem"]),
            "sessionName": row["session_name"],
            "script": row["script_path"],
            "command": row["command"],
            "args": args if isinstance(args, list) else [],
            "status": row["status"],
            "exitCode": row["exit_code"],
            "error": row["error"],
            "ccuBalanceAtSubmit": row["ccu_balance_at_submit"],
            "idleTimeoutSeconds": float(row["idle_timeout_s"]),
            "minCcuBalance": float(row["min_ccu_balance"]),
            "maxBurnRate": float(raw_max_burn) if raw_max_burn is not None else None,
            "createdAt": int(row["created_at_ms"]),
            "startedAt": int(row["started_at_ms"]) if row["started_at_ms"] is not None else None,
            "finishedAt": int(row["finished_at_ms"]) if row["finished_at_ms"] is not None else None,
            "updatedAt": int(row["updated_at_ms"]),
            "submittedBy": row["submitted_by"],
        }

    def _row_to_pooled_session(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "name": row["session_name"],
            "account": row["account"],
            "gpu": row["gpu"],
            "tpu": row["tpu"],
            "highMem": bool(row["high_mem"]),
            "status": row["status"],
            "activeJobId": row["active_job_id"],
            "idleTimeoutSeconds": float(row["idle_timeout_s"]),
            "createdAt": int(row["created_at_ms"]),
            "lastUsedAt": int(row["last_used_at_ms"]),
            "stoppedAt": int(row["stopped_at_ms"]) if row["stopped_at_ms"] is not None else None,
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._db_lock:
            if self._closed:
                return None
            row = self._conn.execute("SELECT * FROM colab_jobs WHERE job_id = ?", (str(job_id),)).fetchone()
            return self._row_to_job(row) if row is not None else None

    def list_jobs(
        self,
        *,
        status: str | None = None,
        account: str | None = None,
        mode: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(str(status).strip().lower())
        if account:
            clauses.append("account = ?")
            params.append(validate_colab_ident(account, "account"))
        if mode:
            m = str(mode).strip().lower()
            if m not in VALID_JOB_MODES:
                raise ValueError(f"Invalid mode: {mode!r} (expected 'ephemeral' or 'pooled')")
            clauses.append("mode = ?")
            params.append(m)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(500, int(limit)))
        params.append(lim)
        with self._db_lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                f"SELECT * FROM colab_jobs {where} ORDER BY created_at_ms DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def get_job_logs(
        self,
        job_id: str,
        *,
        tail: int = 200,
        caller_id: str | None = None,
        is_admin: bool = True,
    ) -> dict[str, Any]:
        with self._db_lock:
            if self._closed:
                raise KeyError(f"Colab job not found: {job_id}")
            row = self._conn.execute(
                "SELECT job_id, status, logs, exit_code, error, updated_at_ms, submitted_by FROM colab_jobs WHERE job_id = ?",
                (str(job_id),),
            ).fetchone()
        if row is None:
            raise KeyError(f"Colab job not found: {job_id}")
        if not is_admin:
            cid = str(caller_id or "").strip()
            owner_id = str(row["submitted_by"] or "").strip()
            if not cid or not owner_id or owner_id != cid:
                raise ColabForbiddenError(
                    "Only an admin or the job owner can read logs of this Colab job"
                )
        raw_logs = str(row["logs"] or "")
        all_lines = raw_logs.splitlines()
        max_lines = max(1, min(5000, int(tail)))
        truncated = len(all_lines) > max_lines
        selected = all_lines[-max_lines:] if truncated else all_lines
        return {
            "jobId": row["job_id"],
            "status": row["status"],
            "exitCode": row["exit_code"],
            "error": row["error"],
            "logs": "\n".join(selected),
            "lines": selected,
            "totalLines": len(all_lines),
            "truncated": truncated,
            "updatedAt": int(row["updated_at_ms"]),
        }

    def list_pooled_sessions(self, *, account: str | None = None, include_stopped: bool = False) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if account:
            clauses.append("account = ?")
            params.append(validate_colab_ident(account, "account"))
        if not include_stopped:
            clauses.append("status != 'stopped'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._db_lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                f"SELECT * FROM colab_pooled_sessions {where} ORDER BY last_used_at_ms DESC",
                params,
            ).fetchall()
            return [self._row_to_pooled_session(r) for r in rows]

    def register_pooled_session(
        self,
        session_name: str,
        *,
        account: str,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        idle_timeout_s: float | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        clean_name = validate_colab_ident(session_name, "session")
        clean_acct = validate_colab_ident(account, "account")
        now = _now_ms()
        idle_s = self.default_idle_timeout_s if idle_timeout_s is None else max(0.0, float(idle_timeout_s))
        with self._db_lock:
            self._conn.execute(
                """
                INSERT INTO colab_pooled_sessions (
                    account, session_name, gpu, tpu, high_mem, status,
                    active_job_id, idle_timeout_s, created_at_ms, last_used_at_ms, stopped_at_ms, created_by
                ) VALUES (?, ?, ?, ?, ?, 'ready', NULL, ?, ?, ?, NULL, ?)
                ON CONFLICT(account, session_name) DO UPDATE SET
                    gpu = excluded.gpu,
                    tpu = excluded.tpu,
                    high_mem = excluded.high_mem,
                    status = 'ready',
                    active_job_id = NULL,
                    idle_timeout_s = excluded.idle_timeout_s,
                    last_used_at_ms = excluded.last_used_at_ms,
                    stopped_at_ms = NULL,
                    created_by = COALESCE(excluded.created_by, colab_pooled_sessions.created_by)
                """,
                (clean_acct, clean_name, gpu, tpu, 1 if high_mem else 0, idle_s, now, now, created_by),
            )
            self._conn.execute(
                """
                INSERT INTO colab_session_owners (account, session_name, created_by, created_at_ms)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(account, session_name) DO UPDATE SET
                    created_by = COALESCE(excluded.created_by, colab_session_owners.created_by),
                    created_at_ms = excluded.created_at_ms
                """,
                (clean_acct, clean_name, created_by, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                (clean_acct, clean_name),
            ).fetchone()
            return self._row_to_pooled_session(row)

    def record_session_owner(self, session_name: str, *, account: str, created_by: str | None) -> None:
        clean_name = validate_colab_ident(session_name, "session")
        clean_acct = validate_colab_ident(account, "account")
        now = _now_ms()
        with self._db_lock:
            if self._closed:
                return
            self._conn.execute(
                """
                INSERT INTO colab_session_owners (account, session_name, created_by, created_at_ms)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(account, session_name) DO UPDATE SET
                    created_by = COALESCE(excluded.created_by, colab_session_owners.created_by),
                    created_at_ms = excluded.created_at_ms
                """,
                (clean_acct, clean_name, created_by, now),
            )
            self._conn.commit()

    def get_session_state(self, session_name: str, *, account: str | None = None) -> dict[str, Any]:
        clean_name = validate_colab_ident(session_name, "session")
        clean_acct = validate_colab_ident(account, "account") if account else None
        with self._state_lock:
            with self._db_lock:
                if self._closed:
                    return {"name": clean_name, "account": clean_acct, "status": None, "createdBy": None, "busy": False}
                if clean_acct is not None:
                    prow = self._conn.execute(
                        "SELECT * FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                        (clean_acct, clean_name),
                    ).fetchone()
                    orow = self._conn.execute(
                        "SELECT * FROM colab_session_owners WHERE account = ? AND session_name = ?",
                        (clean_acct, clean_name),
                    ).fetchone()
                    running_job = self._conn.execute(
                        "SELECT job_id FROM colab_jobs WHERE account = ? AND session_name = ? AND status = 'running' LIMIT 1",
                        (clean_acct, clean_name),
                    ).fetchone()
                else:
                    prows = self._conn.execute(
                        "SELECT * FROM colab_pooled_sessions WHERE session_name = ?",
                        (clean_name,),
                    ).fetchall()
                    orows = self._conn.execute(
                        "SELECT * FROM colab_session_owners WHERE session_name = ?",
                        (clean_name,),
                    ).fetchall()
                    distinct_accts = {str(r["account"]) for r in prows} | {str(r["account"]) for r in orows}
                    if len(distinct_accts) > 1:
                        return {
                            "name": clean_name,
                            "account": None,
                            "status": None,
                            "createdBy": None,
                            "busy": False,
                            "activeJobId": None,
                            "ambiguous": True,
                        }
                    prow = prows[0] if prows else None
                    orow = orows[0] if orows else None
                    running_job = self._conn.execute(
                        "SELECT job_id FROM colab_jobs WHERE session_name = ? AND status = 'running' LIMIT 1",
                        (clean_name,),
                    ).fetchone()
        owner: str | None = None
        if prow is not None and "created_by" in prow.keys() and prow["created_by"]:
            owner = str(prow["created_by"])
        elif orow is not None and orow["created_by"]:
            owner = str(orow["created_by"])
        status = str(prow["status"]) if prow is not None else None
        busy = bool(status == "busy" or running_job is not None)
        return {
            "name": clean_name,
            "account": str(prow["account"]) if prow is not None else (str(orow["account"]) if orow is not None else None),
            "status": status,
            "createdBy": owner,
            "busy": busy,
            "activeJobId": (
                str(prow["active_job_id"])
                if (prow is not None and prow["active_job_id"])
                else (str(running_job["job_id"]) if running_job is not None else None)
            ),
        }

    def restore_session_ready(self, session_name: str, *, account: str | None = None) -> None:
        clean_acct = str(account or "").strip() or None
        with self._db_lock:
            if self._closed:
                return
            if clean_acct is not None:
                self._conn.execute(
                    """
                    UPDATE colab_pooled_sessions
                       SET status = CASE WHEN status IN ('stopping', 'busy') THEN 'ready' ELSE status END,
                           active_job_id = NULL
                     WHERE account = ? AND session_name = ?
                    """,
                    (clean_acct, str(session_name)),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE colab_pooled_sessions
                       SET status = CASE WHEN status IN ('stopping', 'busy') THEN 'ready' ELSE status END,
                           active_job_id = NULL
                     WHERE session_name = ?
                    """,
                    (str(session_name),),
                )
            self._conn.commit()

    def mark_session_stopped(
        self,
        session_name: str,
        *,
        account: str | None = None,
        dispatch: bool = True,
    ) -> None:
        now = _now_ms()
        clean_acct = str(account or "").strip() or None
        with self._state_lock:
            with self._db_lock:
                if self._closed:
                    return
                _, _, known_acct = self._get_session_owner_locked(str(session_name), account=clean_acct)
                eff_acct = str(clean_acct or known_acct or "").strip() or None
                if eff_acct is not None:
                    self._conn.execute(
                        """
                        UPDATE colab_pooled_sessions
                           SET status = 'stopped',
                               active_job_id = NULL,
                               stopped_at_ms = ?
                         WHERE account = ? AND session_name = ?
                        """,
                        (now, eff_acct, str(session_name)),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE colab_pooled_sessions
                           SET status = 'stopped',
                               active_job_id = NULL,
                               stopped_at_ms = ?
                         WHERE session_name = ?
                        """,
                        (now, str(session_name)),
                    )
                self._conn.commit()
            if dispatch and eff_acct:
                self._dispatch_account_locked(eff_acct)
                self._cond.notify_all()

    def summary(self) -> dict[str, Any]:
        with self._db_lock:
            if self._closed:
                return {"jobsByStatus": {}, "pooledSessions": {"ready": 0, "busy": 0, "stopped": 0}}
            job_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM colab_jobs GROUP BY status"
            ).fetchall()
            pool_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM colab_pooled_sessions GROUP BY status"
            ).fetchall()
        jobs_by_status = {str(r["status"]): int(r["cnt"]) for r in job_rows}
        pool_by_status = {str(r["status"]): int(r["cnt"]) for r in pool_rows}
        with self._state_lock:
            running_by_acct = {k: len(v) for k, v in self._running_by_account.items() if v}
        return {
            "dbPath": self.db_path,
            "minCcuBalance": self.min_ccu_balance,
            "maxBurnRate": self.max_burn_rate,
            "maxConcurrencyPerAccount": self.max_concurrency_per_account,
            "defaultIdleTimeoutSeconds": self.default_idle_timeout_s,
            "jobsByStatus": jobs_by_status,
            "runningByAccount": running_by_acct,
            "pooledSessions": pool_by_status,
        }

    def submit_job(
        self,
        *,
        mode: str = "ephemeral",
        command: str = "",
        script: str | None = None,
        args: Sequence[str] = (),
        name: str | None = None,
        account: str | None = None,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        session_name: str | None = None,
        idle_timeout_s: float | None = None,
        min_ccu_balance: float | None = None,
        max_burn_rate: float | None = None,
        reject_if_busy: bool = False,
        submitted_by: str | None = None,
        caller_id: str | None = None,
        is_admin: bool = True,
    ) -> dict[str, Any]:
        clean_mode = str(mode or "ephemeral").strip().lower()
        if clean_mode not in VALID_JOB_MODES:
            raise ValueError(f"Invalid Colab job mode: {mode!r} (expected 'ephemeral' or 'pooled')")

        clean_script = str(script or "").strip() or None
        clean_cmd = str(command or "").strip()
        if clean_mode == "pooled":
            if clean_script:
                raise ValueError(
                    "Local 'script' paths are only supported in 'ephemeral' mode (`colab run`); "
                    "pass a remote 'command' in 'pooled' mode (`colab ssh`)"
                )
            if not clean_cmd:
                raise ValueError("'command' is required for 'pooled' mode")
        else:
            if not clean_script and not clean_cmd:
                raise ValueError("Either 'command' or 'script' must be provided")
            if clean_script:
                clean_script = self._resolve_allowed_script(clean_script)

        clean_gpu = validate_colab_accelerator(gpu, "gpu") if gpu else None
        clean_tpu = validate_colab_accelerator(tpu, "tpu") if tpu else None
        if clean_gpu and clean_tpu:
            raise ValueError("Specify either gpu or tpu, not both")

        clean_session = validate_colab_ident(session_name, "session") if session_name else None
        acct_info = self.provider.resolve_account(account)
        acct_name = acct_info["name"]

        if not self.provider.is_cli_available():
            raise ColabCliUnavailableError("google-colab-cli (`colab`) binary is not available")
        if not self.provider.is_configured(account=acct_name):
            raise ColabNotConfiguredError(f"Colab OAuth token is not configured for account '{acct_name}'")

        eff_min_ccu = self._effective_min_ccu(acct_name, min_ccu_balance)
        eff_max_burn = self._effective_max_burn_rate(acct_name, max_burn_rate)
        guard = self.provider.check_ccu_guard(
            min_ccu_balance=eff_min_ccu,
            max_burn_rate=eff_max_burn,
            account=acct_name,
        )
        if not guard["allowed"]:
            raise ColabGuardError(guard["reason"])

        eff_idle_s = (
            self.default_idle_timeout_s
            if idle_timeout_s is None
            else validate_non_negative_finite(idle_timeout_s, "idleTimeoutSeconds")
        )
        job_id = f"colab-{uuid.uuid4().hex[:12]}"
        job_name = str(name or "").strip() or f"{clean_mode}-{job_id[-6:]}"
        args_list = [str(a) for a in (args or ())]
        ccu_bal = (guard.get("usage") or {}).get("ccuBalance")
        now = _now_ms()

        with self._state_lock:
            if self._closed:
                raise RuntimeError("ColabScheduler is closed")
            if clean_mode == "pooled" and clean_session and not is_admin:
                eff_caller = str(caller_id if caller_id is not None else (submitted_by or "")).strip()
                with self._db_lock:
                    sess_owner, sess_status, _ = self._get_session_owner_locked(clean_session, account=acct_name)
                if (sess_status is not None and sess_status != "stopped") or (
                    sess_status is None and sess_owner is not None
                ):
                    if not eff_caller or not sess_owner or sess_owner != eff_caller:
                        raise ColabForbiddenError(
                            "Only an admin or the session owner can submit to this pooled Colab session"
                        )
            limit = self._account_limit(acct_name)
            active = len(self._running_by_account.get(acct_name, set())) + self._pending_sessions_by_account.get(
                acct_name, 0
            )
            if reject_if_busy and active >= limit:
                raise ColabConcurrencyError(
                    f"Account '{acct_name}' concurrency limit reached ({active}/{limit})"
                )

            with self._db_lock:
                self._conn.execute(
                    """
                    INSERT INTO colab_jobs (
                        job_id, name, mode, account, gpu, tpu, high_mem, session_name,
                        script_path, command, args_json, status, exit_code, error, logs,
                        ccu_balance_at_submit, idle_timeout_s, min_ccu_balance, max_burn_rate,
                        created_at_ms, started_at_ms, finished_at_ms, updated_at_ms, submitted_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', NULL, NULL, '', ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                    """,
                    (
                        job_id,
                        job_name,
                        clean_mode,
                        acct_name,
                        clean_gpu,
                        clean_tpu,
                        1 if high_mem else 0,
                        clean_session,
                        clean_script,
                        clean_cmd or clean_script or "",
                        json.dumps(args_list, ensure_ascii=False),
                        ccu_bal,
                        eff_idle_s,
                        eff_min_ccu,
                        eff_max_burn,
                        now,
                        now,
                        submitted_by,
                    ),
                )
                self._conn.commit()
            self._job_caller_is_admin[job_id] = bool(is_admin)

            self._dispatch_account_locked(acct_name)
            self._cond.notify_all()

        job = self.get_job(job_id)
        assert job is not None
        return job

    def _dispatch_account_locked(self, account: str) -> None:
        if self._closed or self._stop_event.is_set():
            return
        limit = self._account_limit(account)
        running_set = self._running_by_account.setdefault(account, set())
        pending_sessions = self._pending_sessions_by_account.get(account, 0)
        while (len(running_set) + pending_sessions) < limit:
            with self._db_lock:
                row = self._conn.execute(
                    """
                    SELECT job_id FROM colab_jobs
                     WHERE account = ? AND status = 'queued'
                     ORDER BY created_at_ms ASC
                     LIMIT 1
                    """,
                    (account,),
                ).fetchone()
                if row is None:
                    break
                next_job_id = str(row["job_id"])
                now = _now_ms()
                self._conn.execute(
                    "UPDATE colab_jobs SET status = 'running', started_at_ms = ?, updated_at_ms = ? WHERE job_id = ?",
                    (now, now, next_job_id),
                )
                self._conn.commit()
            running_set.add(next_job_id)
            t = threading.Thread(
                target=self._run_job_thread,
                args=(next_job_id, account),
                name=f"rexp-colab-job-{next_job_id[-6:]}",
                daemon=True,
            )
            self._worker_threads.add(t)
            t.start()

    def _append_log(self, job_id: str, chunk: str) -> None:
        if not chunk:
            return
        now = _now_ms()
        with self._db_lock:
            if self._closed:
                return
            row = self._conn.execute("SELECT logs FROM colab_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return
            combined = str(row["logs"] or "") + chunk
            if len(combined) > self.max_log_chars:
                combined = combined[-self.max_log_chars :]
            self._conn.execute(
                "UPDATE colab_jobs SET logs = ?, updated_at_ms = ? WHERE job_id = ?",
                (combined, now, job_id),
            )
            self._conn.commit()

    def _acquire_pooled_session(
        self,
        *,
        job_id: str,
        account: str,
        gpu: str | None,
        tpu: str | None,
        high_mem: bool,
        requested_session: str | None,
        idle_timeout_s: float,
        min_ccu_balance: float = 0.0,
        max_burn_rate: float | None = None,
        created_by: str | None = None,
        caller_is_admin: bool = True,
    ) -> str:
        eff_caller = str(created_by or "").strip()
        with self._account_lock(account):
            now = _now_ms()
            with self._state_lock:
                with self._db_lock:
                    if requested_session:
                        if not caller_is_admin:
                            sess_owner, sess_status, _ = self._get_session_owner_locked(
                                requested_session, account=account
                            )
                            if (sess_status is not None and sess_status != "stopped") or (
                                sess_status is None and sess_owner is not None
                            ):
                                if not eff_caller or not sess_owner or sess_owner != eff_caller:
                                    raise ColabForbiddenError(
                                        "Only an admin or the session owner can use this pooled Colab session"
                                    )
                        if caller_is_admin:
                            row = self._conn.execute(
                                """
                                SELECT session_name FROM colab_pooled_sessions
                                 WHERE session_name = ? AND account = ? AND status = 'ready'
                                """,
                                (requested_session, account),
                            ).fetchone()
                        else:
                            row = self._conn.execute(
                                """
                                SELECT session_name FROM colab_pooled_sessions
                                 WHERE session_name = ? AND account = ? AND status = 'ready' AND created_by = ?
                                """,
                                (requested_session, account, eff_caller),
                            ).fetchone()
                    else:
                        if caller_is_admin:
                            row = self._conn.execute(
                                """
                                SELECT session_name FROM colab_pooled_sessions
                                 WHERE account = ?
                                   AND status = 'ready'
                                   AND COALESCE(gpu, '') = ?
                                   AND COALESCE(tpu, '') = ?
                                   AND high_mem = ?
                                 ORDER BY last_used_at_ms DESC
                                 LIMIT 1
                                """,
                                (account, gpu or "", tpu or "", 1 if high_mem else 0),
                            ).fetchone()
                        else:
                            row = self._conn.execute(
                                """
                                SELECT session_name FROM colab_pooled_sessions
                                 WHERE account = ?
                                   AND status = 'ready'
                                   AND created_by = ?
                                   AND COALESCE(gpu, '') = ?
                                   AND COALESCE(tpu, '') = ?
                                   AND high_mem = ?
                                 ORDER BY last_used_at_ms DESC
                                 LIMIT 1
                                """,
                                (account, eff_caller, gpu or "", tpu or "", 1 if high_mem else 0),
                            ).fetchone()
                    if row is not None:
                        sess_name = str(row["session_name"])
                        self._conn.execute(
                            """
                            UPDATE colab_pooled_sessions
                               SET status = 'busy',
                                   active_job_id = ?,
                                   idle_timeout_s = ?,
                                   last_used_at_ms = ?
                             WHERE account = ? AND session_name = ?
                            """,
                            (job_id, idle_timeout_s, now, account, sess_name),
                        )
                        self._conn.commit()
                        return sess_name

            # No matching idle pooled session: stop any mismatched idle pooled sessions owned by this caller
            # (or any idle pooled session for admin) so a Google account never exceeds its concurrency invariant.
            if caller_is_admin:
                self._drain_idle_pooled_sessions_for_account(account)
            else:
                self._drain_idle_pooled_sessions_for_account(account, owner_only=eff_caller)
                with self._state_lock:
                    with self._db_lock:
                        other_rows = self._conn.execute(
                            """
                            SELECT session_name FROM colab_pooled_sessions
                             WHERE account = ? AND status != 'stopped' AND COALESCE(created_by, '') != ?
                            """,
                            (account, eff_caller),
                        ).fetchall()
                    if len(other_rows) >= self._account_limit(account):
                        raise ColabConcurrencyError(
                            f"Account '{account}' currently has an active pooled session owned by another user"
                        )

            # Provision a new pooled session under per-account lock (outside state_lock)
            desired_name = requested_session or f"pool-{account}-{uuid.uuid4().hex[:8]}"
            created = self.provider.create_session(
                desired_name,
                gpu=gpu,
                tpu=tpu,
                high_mem=high_mem,
                account=account,
                min_ccu_balance=min_ccu_balance,
                max_burn_rate=max_burn_rate,
            )
            sess_name = str(created["name"])
            now2 = _now_ms()
            with self._db_lock:
                self._conn.execute(
                    """
                    INSERT INTO colab_pooled_sessions (
                        account, session_name, gpu, tpu, high_mem, status,
                        active_job_id, idle_timeout_s, created_at_ms, last_used_at_ms, stopped_at_ms, created_by
                    ) VALUES (?, ?, ?, ?, ?, 'busy', ?, ?, ?, ?, NULL, ?)
                    ON CONFLICT(account, session_name) DO UPDATE SET
                        status = 'busy',
                        active_job_id = excluded.active_job_id,
                        idle_timeout_s = excluded.idle_timeout_s,
                        last_used_at_ms = excluded.last_used_at_ms,
                        stopped_at_ms = NULL,
                        created_by = COALESCE(excluded.created_by, colab_pooled_sessions.created_by)
                    """,
                    (account, sess_name, gpu, tpu, 1 if high_mem else 0, job_id, idle_timeout_s, now2, now2, created_by),
                )
                self._conn.execute(
                    """
                    INSERT INTO colab_session_owners (account, session_name, created_by, created_at_ms)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(account, session_name) DO UPDATE SET
                        created_by = COALESCE(excluded.created_by, colab_session_owners.created_by),
                        created_at_ms = excluded.created_at_ms
                    """,
                    (account, sess_name, created_by, now2),
                )
                self._conn.commit()
            return sess_name

    def _release_pooled_session(
        self,
        session_name: str,
        job_id: str,
        *,
        account: str | None = None,
    ) -> None:
        now = _now_ms()
        clean_acct = str(account or "").strip() or None
        with self._state_lock:
            with self._db_lock:
                if self._closed:
                    return
                if clean_acct is not None:
                    self._conn.execute(
                        """
                        UPDATE colab_pooled_sessions
                           SET status = CASE WHEN status = 'busy' THEN 'ready' ELSE status END,
                               active_job_id = CASE WHEN active_job_id = ? THEN NULL ELSE active_job_id END,
                               last_used_at_ms = ?
                         WHERE account = ? AND session_name = ?
                        """,
                        (job_id, now, clean_acct, session_name),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE colab_pooled_sessions
                           SET status = CASE WHEN status = 'busy' THEN 'ready' ELSE status END,
                               active_job_id = CASE WHEN active_job_id = ? THEN NULL ELSE active_job_id END,
                               last_used_at_ms = ?
                         WHERE session_name = ?
                        """,
                        (job_id, now, session_name),
                    )
                self._conn.commit()

    def _run_job_thread(self, job_id: str, account: str) -> None:
        temp_script: Path | None = None
        acquired_session: str | None = None
        final_status = "failed"
        exit_code: int | None = None
        error_msg: str | None = None

        try:
            job = self.get_job(job_id)
            if job is None:
                return

            with self._state_lock:
                if job_id in self._cancelled_jobs:
                    final_status = "cancelled"
                    return
                caller_is_admin = self._job_caller_is_admin.get(job_id, True)

            # Re-check CCU guard before launching queued/pending workload (including persisted maxBurnRate)
            min_ccu = self._effective_min_ccu(account, job.get("minCcuBalance"))
            eff_max_burn = self._effective_max_burn_rate(account, job.get("maxBurnRate"))
            if min_ccu > 0.0 or eff_max_burn is not None:
                guard = self.provider.check_ccu_guard(
                    min_ccu_balance=min_ccu,
                    max_burn_rate=eff_max_burn,
                    account=account,
                )
                if not guard["allowed"]:
                    error_msg = guard["reason"]
                    final_status = "failed"
                    return

            mode = job["mode"]
            if mode == "ephemeral":
                # Serialize drain + live-session check + process launch against concurrent create_session
                with self._account_lock(account):
                    self._drain_idle_pooled_sessions_for_account(
                        account,
                        owner_only=None if caller_is_admin else str(job.get("submittedBy") or ""),
                    )
                    live_sessions = self.provider.list_active_sessions_for_account(account=account)
                    limit = self._account_limit(account)
                    if len(live_sessions) >= limit:
                        raise ColabConcurrencyError(
                            f"Account '{account}' already has {len(live_sessions)}/{limit} active live session(s); "
                            "cannot start concurrent ephemeral `colab run`"
                        )
                    script_path = job.get("script")
                    if not script_path:
                        temp_script = self._work_dir / f"{job_id}.py"
                        temp_script.write_text(str(job["command"]), encoding="utf-8")
                        script_path = str(temp_script)
                    argv, env = self.provider.build_run_argv(
                        script_path,
                        args=job.get("args") or (),
                        gpu=job.get("gpu"),
                        tpu=job.get("tpu"),
                        high_mem=bool(job.get("highMem")),
                        session_name=job.get("sessionName"),
                        account=account,
                    )
                    with self._state_lock:
                        if job_id in self._cancelled_jobs:
                            final_status = "cancelled"
                            return
                        proc = subprocess.Popen(argv, env=env, **_popen_kwargs())
                        self._procs[job_id] = proc
            else:
                acquired_session = self._acquire_pooled_session(
                    job_id=job_id,
                    account=account,
                    gpu=job.get("gpu"),
                    tpu=job.get("tpu"),
                    high_mem=bool(job.get("highMem")),
                    requested_session=job.get("sessionName"),
                    idle_timeout_s=float(job.get("idleTimeoutSeconds") or self.default_idle_timeout_s),
                    min_ccu_balance=min_ccu,
                    max_burn_rate=eff_max_burn,
                    created_by=job.get("submittedBy"),
                    caller_is_admin=caller_is_admin,
                )
                with self._db_lock:
                    self._conn.execute(
                        "UPDATE colab_jobs SET session_name = ?, updated_at_ms = ? WHERE job_id = ?",
                        (acquired_session, _now_ms(), job_id),
                    )
                    self._conn.commit()
                cmd_args = job.get("args") or []
                cmd_spec: str | list[str]
                if cmd_args:
                    cmd_spec = [str(job["command"]), *[str(a) for a in cmd_args]]
                else:
                    cmd_spec = str(job["command"])
                argv, env = self.provider.build_ssh_exec_argv(
                    acquired_session,
                    cmd_spec,
                    account=account,
                )
                with self._state_lock:
                    if job_id in self._cancelled_jobs:
                        final_status = "cancelled"
                        return
                    proc = subprocess.Popen(argv, env=env, **_popen_kwargs())
                    self._procs[job_id] = proc

            if proc.stdout is not None:
                for line in proc.stdout:
                    self._append_log(job_id, line)
            rc = proc.wait()
            exit_code = int(rc)
            with self._state_lock:
                was_cancelled = job_id in self._cancelled_jobs
            if was_cancelled:
                final_status = "cancelled"
            elif rc == 0:
                final_status = "completed"
            else:
                final_status = "failed"
                error_msg = f"colab {mode} exited with code {rc}"
        except Exception as exc:
            with self._state_lock:
                was_cancelled = job_id in self._cancelled_jobs
            if was_cancelled:
                final_status = "cancelled"
            else:
                final_status = "failed"
                error_msg = str(exc)
                self._append_log(job_id, f"[rexp-colab-error] {exc}\n")
        finally:
            if temp_script is not None:
                try:
                    temp_script.unlink(missing_ok=True)
                except OSError:
                    pass
            if acquired_session is not None:
                self._release_pooled_session(acquired_session, job_id, account=account)
            now = _now_ms()
            with self._state_lock:
                self._procs.pop(job_id, None)
                self._cancelled_jobs.discard(job_id)
                self._job_caller_is_admin.pop(job_id, None)
                running_set = self._running_by_account.get(account)
                if running_set is not None:
                    running_set.discard(job_id)
                with self._db_lock:
                    if not self._closed:
                        self._conn.execute(
                            """
                            UPDATE colab_jobs
                               SET status = ?,
                                   exit_code = ?,
                                   error = ?,
                                   finished_at_ms = ?,
                                   updated_at_ms = ?
                             WHERE job_id = ?
                            """,
                            (final_status, exit_code, error_msg, now, now, job_id),
                        )
                        self._conn.commit()
                self._dispatch_account_locked(account)
                self._worker_threads.discard(threading.current_thread())
                self._cond.notify_all()

    def cancel_job(
        self,
        job_id: str,
        *,
        stop_pooled_session: bool = False,
        caller_id: str | None = None,
        is_admin: bool = True,
    ) -> dict[str, Any]:
        proc_to_kill: subprocess.Popen[str] | None = None
        sess_to_stop: tuple[str, str] | None = None

        with self._state_lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Colab job not found: {job_id}")
            if not is_admin:
                cid = str(caller_id or "").strip()
                owner_id = str(job.get("submittedBy") or "").strip()
                if not cid or not owner_id or owner_id != cid:
                    raise ColabForbiddenError(
                        "Only an admin or the job owner can cancel this Colab job"
                    )
                if stop_pooled_session and job.get("sessionName"):
                    with self._db_lock:
                        sess_owner, _, _ = self._get_session_owner_locked(
                            str(job["sessionName"]), account=str(job["account"])
                        )
                    if not sess_owner or sess_owner != cid:
                        raise ColabForbiddenError(
                            "Only an admin or the session owner can stop the pooled Colab session"
                        )
            if job["status"] in TERMINAL_JOB_STATES:
                return {"ok": True, "alreadyTerminal": True, "job": job}

            now = _now_ms()
            if job["status"] == "queued":
                with self._db_lock:
                    self._conn.execute(
                        """
                        UPDATE colab_jobs
                           SET status = 'cancelled',
                               error = 'Cancelled by user',
                               finished_at_ms = ?,
                               updated_at_ms = ?
                         WHERE job_id = ?
                        """,
                        (now, now, job_id),
                    )
                    self._conn.commit()
                self._job_caller_is_admin.pop(job_id, None)
                self._cond.notify_all()
                updated = self.get_job(job_id)
                assert updated is not None
                return {"ok": True, "alreadyTerminal": False, "job": updated}

            # Running job
            self._cancelled_jobs.add(job_id)
            proc_to_kill = self._procs.get(job_id)
            if stop_pooled_session and job.get("sessionName"):
                sess_to_stop = (str(job["sessionName"]), str(job["account"]))

        if proc_to_kill is not None:
            _terminate_proc(proc_to_kill)

        # Wait briefly for worker thread to persist cancelled state
        deadline = time.monotonic() + 3.0
        with self._state_lock:
            while time.monotonic() < deadline:
                cur = self.get_job(job_id)
                if cur is not None and cur["status"] in TERMINAL_JOB_STATES:
                    break
                self._cond.wait(timeout=0.05)

        session_stopped: bool | None = None
        session_stop_error: str | None = None
        session_stop_reason: str | None = None
        if sess_to_stop is not None:
            s_name, s_acct = sess_to_stop
            with self._account_lock(s_acct):
                claimed = False
                if not self._has_active_slurm_lease_or_jobs(s_acct, s_name):
                    with self._state_lock:
                        with self._db_lock:
                            if not self._closed:
                                cur = self._conn.execute(
                                    "UPDATE colab_pooled_sessions SET status = 'stopping' WHERE account = ? AND session_name = ? AND status = 'ready'",
                                    (s_acct, s_name),
                                )
                                self._conn.commit()
                                claimed = cur.rowcount == 1
                if not claimed:
                    session_stopped = False
                    session_stop_reason = "session_reassigned"
                else:
                    try:
                        self.provider.stop_session(s_name, account=s_acct)
                    except Exception as exc:
                        if _is_colab_session_already_gone_error(exc):
                            self.mark_session_stopped(s_name, account=s_acct)
                            session_stopped = True
                        else:
                            self.restore_session_ready(s_name, account=s_acct)
                            session_stopped = False
                            session_stop_error = str(exc)
                    else:
                        self.mark_session_stopped(s_name, account=s_acct)
                        session_stopped = True

        final_job = self.get_job(job_id)
        assert final_job is not None
        out: dict[str, Any] = {"ok": True, "alreadyTerminal": False, "job": final_job}
        if session_stopped is not None:
            out["sessionStopped"] = session_stopped
        if session_stop_reason is not None:
            out["reason"] = session_stop_reason
        if session_stop_error is not None:
            out["sessionStopError"] = session_stop_error
        return out

    def reap_idle_sessions(self, *, now_ms: int | None = None) -> list[str]:
        now = now_ms if now_ms is not None else _now_ms()
        snapshot: list[tuple[str, str]] = []
        with self._state_lock:
            with self._db_lock:
                if self._closed:
                    return []
                rows = self._conn.execute(
                    "SELECT session_name, account, idle_timeout_s, last_used_at_ms FROM colab_pooled_sessions WHERE status = 'ready'"
                ).fetchall()
                for row in rows:
                    idle_ms = int(round(float(row["idle_timeout_s"]) * 1000.0))
                    if now - int(row["last_used_at_ms"]) >= idle_ms:
                        snapshot.append((str(row["session_name"]), str(row["account"])))

        stopped: list[str] = []
        for sess_name, acct in snapshot:
            if self._has_active_slurm_lease_or_jobs(acct, sess_name):
                continue
            with self._account_lock(acct):
                if self._has_active_slurm_lease_or_jobs(acct, sess_name):
                    continue
                claimed = False
                with self._state_lock:
                    with self._db_lock:
                        if self._closed:
                            break
                        cur_row = self._conn.execute(
                            "SELECT status, idle_timeout_s, last_used_at_ms FROM colab_pooled_sessions WHERE account = ? AND session_name = ?",
                            (acct, sess_name),
                        ).fetchone()
                        if cur_row is not None and str(cur_row["status"]) == "ready":
                            idle_ms = int(round(float(cur_row["idle_timeout_s"]) * 1000.0))
                            if now - int(cur_row["last_used_at_ms"]) >= idle_ms:
                                cur = self._conn.execute(
                                    "UPDATE colab_pooled_sessions SET status = 'stopping' WHERE account = ? AND session_name = ? AND status = 'ready'",
                                    (acct, sess_name),
                                )
                                self._conn.commit()
                                claimed = cur.rowcount == 1
                if not claimed:
                    continue
                try:
                    self.provider.stop_session(sess_name, account=acct)
                except Exception as exc:
                    if _is_colab_session_already_gone_error(exc):
                        self.mark_session_stopped(sess_name, account=acct)
                        stopped.append(sess_name)
                        continue
                    self.restore_session_ready(sess_name, account=acct)
                    continue
                self.mark_session_stopped(sess_name, account=acct)
                stopped.append(sess_name)
        return stopped

    def wait_for_job(self, job_id: str, timeout_s: float = 30.0) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        with self._state_lock:
            while True:
                job = self.get_job(job_id)
                if job is None:
                    raise KeyError(f"Colab job not found: {job_id}")
                if job["status"] in TERMINAL_JOB_STATES:
                    return job
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for Colab job {job_id} (status={job['status']})")
                self._cond.wait(timeout=min(0.1, remaining))

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._stop_event.set()
            procs = list(self._procs.values())
            threads = list(self._worker_threads)
            reaper = self._reaper_thread
        for p in procs:
            _terminate_proc(p)
        if reaper is not None and reaper.is_alive():
            reaper.join(timeout=2.0)
        for t in threads:
            if t.is_alive():
                t.join(timeout=2.0)
        with self._state_lock:
            self._closed = True
            with self._db_lock:
                try:
                    self._conn.close()
                except Exception:
                    pass
        if self._owns_work_dir:
            try:
                for p in self._work_dir.glob("*"):
                    p.unlink(missing_ok=True)
                self._work_dir.rmdir()
            except OSError:
                pass


class ColabModulePlugin:
    """ModulePlugin mounting `/api/plugins/colab/*` routes backed by `ColabScheduler`."""

    id = "colab"
    name = "Google Colab Scheduler"
    version = "0.2.0"
    description = (
        "Google Colab 任务调度与会话管理模块（支持 ephemeral `colab run`、"
        "pooled `colab ssh` 复用与空闲自动停止、CCU 守卫与每账号并发限流）。"
    )

    def __init__(
        self,
        *,
        provider: ColabProvider | None = None,
        scheduler: ColabScheduler | None = None,
        db_path: str | Path | None = None,
        work_dir: str | Path | None = None,
        allowed_script_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._explicit_provider = provider
        self._explicit_scheduler = scheduler
        self._explicit_db_path = db_path
        self._explicit_work_dir = work_dir
        self._explicit_allowed_script_roots = allowed_script_roots
        self._lock = threading.RLock()
        self._scheduler: ColabScheduler | None = scheduler

    def _get_provider(self, ctx: Any) -> ColabProvider | None:
        if self._explicit_provider is not None:
            return self._explicit_provider
        if ctx is not None and hasattr(ctx, "get_provider"):
            return ctx.get_provider("colab")
        return None

    def get_active_scheduler(self) -> ColabScheduler | None:
        with self._lock:
            sched = self._explicit_scheduler or self._scheduler
            if sched is not None and not sched._closed:
                return sched
            return None

    def _get_scheduler(self, ctx: Any) -> ColabScheduler:
        with self._lock:
            if self._explicit_scheduler is not None:
                return self._explicit_scheduler
            if self._scheduler is not None and not self._scheduler._closed:
                return self._scheduler
            prov = self._get_provider(ctx)
            if prov is None:
                raise RouteError(503, "Colab provider is disabled or not registered", code="COLAB_UNAVAILABLE")
            cfg = ctx.get_plugin_config() if (ctx is not None and hasattr(ctx, "get_plugin_config")) else {}
            cfg = dict(cfg or {})
            db_path = self._explicit_db_path if self._explicit_db_path is not None else _infer_sqlite_path(ctx, cfg)
            min_ccu = validate_non_negative_finite(cfg.get("minCcuBalance") or 0.0, "minCcuBalance")
            max_burn = validate_optional_positive_rate(cfg.get("maxBurnRate"), "maxBurnRate")
            max_conc = int(cfg["maxConcurrencyPerAccount"]) if cfg.get("maxConcurrencyPerAccount") is not None else None
            idle_s = float(cfg.get("idleTimeoutSeconds", 300.0))
            reap_s = float(cfg.get("reapIntervalSeconds", 5.0))
            roots_src = (
                self._explicit_allowed_script_roots
                if self._explicit_allowed_script_roots is not None
                else (cfg.get("allowedScriptRoots") or cfg.get("allowed_script_roots") or ())
            )
            if isinstance(roots_src, (str, Path)):
                roots_list: Sequence[str | Path] = (roots_src,)
            else:
                roots_list = tuple(roots_src)

            def _resolve_slurm_manager() -> Any:
                host = getattr(ctx, "host", None) if ctx is not None else None
                modules = getattr(host, "modules", None) if host is not None else None
                if isinstance(modules, Mapping):
                    entry = modules.get("cloud")
                    plugin = entry.get("plugin") if isinstance(entry, Mapping) else entry
                    if plugin is not None:
                        return getattr(plugin, "_slurm_manager", None)
                return None

            self._scheduler = ColabScheduler(
                prov,
                db_path=db_path,
                work_dir=self._explicit_work_dir,
                allowed_script_roots=roots_list,
                min_ccu_balance=min_ccu,
                max_burn_rate=max_burn,
                max_concurrency_per_account=max_conc,
                default_idle_timeout_s=idle_s,
                reap_interval_s=reap_s,
                slurm_manager_getter=_resolve_slurm_manager,
            )
            return self._scheduler

    def _record_event(self, ctx: Any, *, level: str, message: str, detail: Mapping[str, Any] | None = None) -> None:
        store = getattr(ctx, "store", None)
        if store is not None and hasattr(store, "record_event"):
            try:
                store.record_event(level=level, source="module:colab", message=message, meta=dict(detail or {}))
            except Exception:
                pass

    def _translate_error(self, exc: Exception, *, concurrency_status: int = 429) -> RouteError:
        if isinstance(exc, RouteError):
            return exc
        if isinstance(exc, ColabForbiddenPathError):
            return RouteError(403, str(exc), code="FORBIDDEN_SCRIPT_PATH")
        if isinstance(exc, ColabForbiddenError):
            return RouteError(403, str(exc), code="FORBIDDEN")
        if isinstance(exc, (ColabCliUnavailableError, ColabNotConfiguredError)):
            return RouteError(503, str(exc), code="COLAB_UNAVAILABLE")
        if isinstance(exc, ColabGuardError):
            return RouteError(409, str(exc), code="CCU_GUARD_REJECTED")
        if isinstance(exc, ColabConcurrencyError):
            return RouteError(concurrency_status, str(exc), code="CONCURRENCY_LIMIT_EXCEEDED")
        if isinstance(exc, KeyError):
            return RouteError(404, str(exc), code="NOT_FOUND")
        if isinstance(exc, ValueError):
            return RouteError(400, str(exc), code="INVALID_REQUEST")
        return RouteError(502, str(exc), code="COLAB_CLI_ERROR")

    def register_routes(self, router: Any, ctx: Any) -> None:
        def get_status(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov = self._get_provider(ctx)
            if prov is None:
                return {
                    "id": self.id,
                    "enabled": False,
                    "configured": False,
                    "cliAvailable": False,
                    "message": "Colab provider is disabled or not registered",
                }
            st = prov.provider_status()
            st["enabled"] = True
            sched = self._get_scheduler(ctx)
            st["scheduler"] = sched.summary()
            q = req.get("query") or {}
            include_usage = parse_strict_bool(q.get("includeUsage"), "includeUsage", default=False)
            if include_usage and st.get("configured"):
                try:
                    st["usage"] = prov.get_usage(account=q.get("account") or None)
                except Exception as exc:
                    st["usageError"] = str(exc)
            return st

        def list_sessions(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov = self._get_provider(ctx)
            if prov is None:
                return {
                    "configured": False,
                    "cliAvailable": False,
                    "sessions": [],
                    "pooledSessions": [],
                    "message": "Colab provider is disabled or not registered",
                }
            q = req.get("query") or {}
            acct = str(q.get("account") or "").strip() or None
            refresh = str(q.get("refresh") or q.get("forceRefresh") or "").strip().lower() in ("1", "true", "yes")
            try:
                live = prov.list_sessions(account=acct, force_refresh=refresh)
                sched = self._get_scheduler(ctx)
                live["pooledSessions"] = sched.list_pooled_sessions(account=acct, include_stopped=True)
                return live
            except Exception as exc:
                raise self._translate_error(exc) from exc

        def create_session(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            prov = self._get_provider(ctx)
            if prov is None:
                raise RouteError(503, "Colab provider is disabled or not registered", code="COLAB_UNAVAILABLE")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                high_mem = parse_strict_bool(
                    body.get("highMem") if "highMem" in body else body.get("high_mem"),
                    "highMem",
                    default=False,
                )
                min_ccu_raw = body.get("minCcuBalance")
                if min_ccu_raw is None:
                    min_ccu_raw = body.get("min_ccu_balance")
                min_ccu = (
                    validate_non_negative_finite(min_ccu_raw, "minCcuBalance")
                    if min_ccu_raw is not None
                    else None
                )
                max_burn_raw = body.get("maxBurnRate")
                if max_burn_raw is None:
                    max_burn_raw = body.get("max_burn_rate")
                max_burn = validate_optional_positive_rate(max_burn_raw, "maxBurnRate")
                sched = self._get_scheduler(ctx)
                pooled = parse_strict_bool(body.get("pooled"), "pooled", default=False)
                idle_s = (
                    validate_non_negative_finite(body["idleTimeoutSeconds"], "idleTimeoutSeconds")
                    if pooled and body.get("idleTimeoutSeconds") is not None
                    else None
                )
                owner_id = str(getattr(user, "user_id", "") or "").strip() or None
                res = sched.create_session(
                    name=body.get("name") or body.get("sessionName"),
                    gpu=body.get("gpu"),
                    tpu=body.get("tpu"),
                    high_mem=high_mem,
                    account=body.get("account"),
                    min_ccu_balance=min_ccu,
                    max_burn_rate=max_burn,
                    pooled=pooled,
                    idle_timeout_s=idle_s,
                    created_by=owner_id,
                )
            except Exception as exc:
                raise self._translate_error(exc, concurrency_status=409) from exc

            self._record_event(
                ctx,
                level="info",
                message=f"Colab session '{res['name']}' created on account '{res['account']}' by {getattr(user, 'user_id', 'user')}",
                detail={"session": res["name"], "account": res["account"], "gpu": res.get("gpu")},
            )
            return res

        def stop_session(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            prov = self._get_provider(ctx)
            if prov is None:
                raise RouteError(503, "Colab provider is disabled or not registered", code="COLAB_UNAVAILABLE")
            sess_name = req["params"]["name"]
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            if body.get("confirm") is not True:
                raise RouteError(
                    400,
                    "Stopping a Colab session requires explicit confirm=true",
                    code="CONFIRMATION_REQUIRED",
                )
            q = req.get("query") or {}
            acct = body.get("account") or q.get("account")
            sched = self._get_scheduler(ctx)
            try:
                resolved_acct = prov.resolve_account(acct)["name"]
                sess_state = sched.get_session_state(sess_name, account=resolved_acct)
            except Exception as exc:
                raise self._translate_error(exc) from exc

            is_admin = getattr(user, "role", None) == "admin"
            caller_id = str(getattr(user, "user_id", "") or "").strip()
            owner_id = str(sess_state.get("createdBy") or "").strip()
            owned_acct = str(sess_state.get("account") or "").strip()
            if not is_admin:
                if not owner_id or owner_id != caller_id:
                    raise RouteError(
                        403,
                        "Only an admin or the session owner can stop this Colab session",
                        code="FORBIDDEN",
                    )
                if not owned_acct or owned_acct != resolved_acct:
                    raise RouteError(
                        403,
                        "Session ownership does not match the requested Colab account",
                        code="FORBIDDEN",
                    )
            if sess_state.get("busy"):
                raise RouteError(
                    409,
                    f"Colab session '{sess_name}' is busy with an active job; cancel the job before stopping",
                    code="SESSION_BUSY",
                )

            try:
                res = prov.stop_session(sess_name, account=resolved_acct)
                sched.mark_session_stopped(res["name"], account=res.get("account") or resolved_acct)
            except Exception as exc:
                raise self._translate_error(exc) from exc

            self._record_event(
                ctx,
                level="info",
                message=f"Colab session '{res['name']}' stopped by {getattr(user, 'user_id', 'user')}",
                detail={"session": res["name"], "account": res["account"]},
            )
            return res

        def list_jobs(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            sched = self._get_scheduler(ctx)
            q = req.get("query") or {}
            try:
                limit = parse_strict_int(q.get("limit") or 50, "limit")
                jobs = sched.list_jobs(
                    status=q.get("status") or None,
                    account=q.get("account") or None,
                    mode=q.get("mode") or None,
                    limit=limit,
                )
            except Exception as exc:
                raise self._translate_error(exc) from exc
            return {"jobs": jobs, "total": len(jobs)}

        def submit_job(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            sched = self._get_scheduler(ctx)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                high_mem = parse_strict_bool(
                    body.get("highMem") if "highMem" in body else body.get("high_mem"),
                    "highMem",
                    default=False,
                )
                reject_if_busy = parse_strict_bool(
                    body.get("rejectIfBusy") if "rejectIfBusy" in body else body.get("reject_if_busy"),
                    "rejectIfBusy",
                    default=False,
                )
                raw_args = body.get("args")
                if raw_args is None:
                    args_list: list[str] = []
                elif isinstance(raw_args, list):
                    args_list = [str(x) for x in raw_args]
                else:
                    raise ValueError("args must be a JSON array of strings")
                idle_raw = body.get("idleTimeoutSeconds")
                if idle_raw is None:
                    idle_raw = body.get("idle_timeout_s")
                idle_s = (
                    validate_non_negative_finite(idle_raw, "idleTimeoutSeconds")
                    if idle_raw is not None
                    else None
                )
                min_ccu_raw = body.get("minCcuBalance")
                if min_ccu_raw is None:
                    min_ccu_raw = body.get("min_ccu_balance")
                min_ccu = (
                    validate_non_negative_finite(min_ccu_raw, "minCcuBalance")
                    if min_ccu_raw is not None
                    else None
                )
                max_burn_raw = body.get("maxBurnRate")
                if max_burn_raw is None:
                    max_burn_raw = body.get("max_burn_rate")
                max_burn = validate_optional_positive_rate(max_burn_raw, "maxBurnRate")

                caller_id, _, is_admin = caller_identity(user)
                job = sched.submit_job(
                    mode=str(body.get("mode") or "ephemeral"),
                    command=str(body.get("command") or ""),
                    script=body.get("script"),
                    args=args_list,
                    name=body.get("name"),
                    account=body.get("account"),
                    gpu=body.get("gpu"),
                    tpu=body.get("tpu"),
                    high_mem=high_mem,
                    session_name=body.get("sessionName") or body.get("session_name"),
                    idle_timeout_s=idle_s,
                    min_ccu_balance=min_ccu,
                    max_burn_rate=max_burn,
                    reject_if_busy=reject_if_busy,
                    submitted_by=caller_id or getattr(user, "user_id", "user"),
                    caller_id=caller_id,
                    is_admin=is_admin,
                )
            except Exception as exc:
                raise self._translate_error(exc) from exc

            self._record_event(
                ctx,
                level="info",
                message=f"Colab job '{job['jobId']}' ({job['mode']}) submitted on '{job['account']}'",
                detail={"jobId": job["jobId"], "mode": job["mode"], "account": job["account"]},
            )
            return {"ok": True, "job": job}

        def get_job_logs(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            sched = self._get_scheduler(ctx)
            job_id = req["params"]["jobId"]
            q = req.get("query") or {}
            caller_id, _, is_admin = caller_identity(user)
            try:
                tail = parse_strict_int(q.get("tail") or 200, "tail")
                return sched.get_job_logs(job_id, tail=tail, caller_id=caller_id, is_admin=is_admin)
            except Exception as exc:
                raise self._translate_error(exc) from exc

        def cancel_job(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            if body.get("confirm") is not True:
                raise RouteError(
                    400,
                    "Cancelling a Colab job requires explicit confirm=true",
                    code="CONFIRMATION_REQUIRED",
                )
            sched = self._get_scheduler(ctx)
            job_id = req["params"]["jobId"]
            try:
                stop_sess = parse_strict_bool(
                    body.get("stopSession") if "stopSession" in body else body.get("stop_session"),
                    "stopSession",
                    default=False,
                )
            except Exception as exc:
                raise self._translate_error(exc) from exc

            caller_id, _, is_admin = caller_identity(user)
            try:
                result = sched.cancel_job(
                    job_id,
                    stop_pooled_session=stop_sess,
                    caller_id=caller_id,
                    is_admin=is_admin,
                )
            except Exception as exc:
                raise self._translate_error(exc) from exc

            self._record_event(
                ctx,
                level="warn",
                message=f"Colab job '{job_id}' cancelled by {getattr(user, 'user_id', 'user')}",
                detail={"jobId": job_id, "stopSession": stop_sess},
            )
            return result

        router.get("/api/plugins/colab/status", get_status)
        router.get("/api/plugins/colab/sessions", list_sessions)
        router.post("/api/plugins/colab/sessions", create_session)
        router.post("/api/plugins/colab/sessions/:name/stop", stop_session)
        router.get("/api/plugins/colab/jobs", list_jobs)
        router.post("/api/plugins/colab/jobs/submit", submit_job)
        router.get("/api/plugins/colab/jobs/:jobId/logs", get_job_logs)
        router.post("/api/plugins/colab/jobs/:jobId/cancel", cancel_job)

    def stop(self) -> None:
        sched_to_close: ColabScheduler | None = None
        with self._lock:
            if self._scheduler is not None:
                sched_to_close = self._scheduler
                if self._scheduler is not self._explicit_scheduler:
                    self._scheduler = None
        if sched_to_close is not None:
            sched_to_close.close()
