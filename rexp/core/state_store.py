"""SQLite-backed state store (WAL mode) for platform/run/node/env records."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Iterable, Optional

from rexp.core.paths import Paths
from rexp.core.process import is_process_alive, is_process_group_alive
from rexp.core.states import ACTIVE_RUN_STATUSES, ExperimentStatus, PlatformStatus, QUEUED_STATUSES


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


RUNS_COLUMNS = [
    "run_id", "project", "version", "experiment_name", "description", "total_samples", "status", "target_node",
    "environment", "seed", "config_snapshot", "resources", "submitted_at",
    "started_at", "finished_at", "pid", "exit_code", "error_message",
    "wait_reason", "git_commit", "prev_run_id", "progress", "checkpoint_meta",
    "heartbeat_at", "python_executable", "evaluation_results", "resume_requested",
    "allocated_gpu_ids", "run_kind",
]


class StateStore:
    def __init__(self, paths: Paths):
        self.paths = paths
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(paths.state_db()), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self.init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS platform_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    status TEXT NOT NULL,
                    started_at TEXT,
                    stopped_at TEXT,
                    scheduler_pid INTEGER,
                    last_error TEXT
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    version TEXT NOT NULL,
                    experiment_name TEXT,
                    description TEXT,
                    total_samples INTEGER,
                    status TEXT NOT NULL,
                    target_node TEXT DEFAULT 'auto',
                    environment TEXT,
                    seed INTEGER DEFAULT 42,
                    config_snapshot TEXT,
                    resources TEXT,
                    submitted_at TEXT,
                    started_at TEXT,
                    finished_at TEXT,
                    pid INTEGER,
                    exit_code INTEGER,
                    error_message TEXT,
                    wait_reason TEXT,
                    git_commit TEXT,
                    prev_run_id TEXT,
                    progress REAL,
                    checkpoint_meta TEXT,
                    heartbeat_at TEXT,
                    python_executable TEXT,
                    evaluation_results TEXT,
                    resume_requested INTEGER DEFAULT 0,
                    allocated_gpu_ids TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
                CREATE INDEX IF NOT EXISTS idx_runs_project ON runs(project, version);
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    hostname TEXT,
                    gpu_name TEXT,
                    gpu_count INTEGER DEFAULT 0,
                    gpu_vram_mb INTEGER DEFAULT 0,
                    gpu_driver TEXT,
                    gpu_devices TEXT,
                    cpu_cores INTEGER,
                    ram_gb REAL,
                    cuda TEXT,
                    python TEXT,
                    torch TEXT,
                    os TEXT,
                    platform_version TEXT,
                    status TEXT,
                    created_at TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS env_cache (
                    name TEXT PRIMARY KEY,
                    python TEXT,
                    python_version TEXT,
                    torch TEXT,
                    cuda TEXT,
                    cuda_available INTEGER,
                    detected_at TEXT
                );
                """
            )
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(nodes)").fetchall()}
            if "gpu_driver" not in cols:
                self._conn.execute("ALTER TABLE nodes ADD COLUMN gpu_driver TEXT")
            if "gpu_devices" not in cols:
                self._conn.execute("ALTER TABLE nodes ADD COLUMN gpu_devices TEXT")
            if "accelerator_backend" not in cols:
                self._conn.execute("ALTER TABLE nodes ADD COLUMN accelerator_backend TEXT")
            run_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(runs)").fetchall()}
            if "run_kind" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN run_kind TEXT NOT NULL DEFAULT 'experiment'")
            if "description" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN description TEXT")
            if "total_samples" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN total_samples INTEGER")
            if "allocated_gpu_ids" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN allocated_gpu_ids TEXT")
            env_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(env_cache)").fetchall()}
            for column in ("packages", "package_inventory_error"):
                if column not in env_cols:
                    self._conn.execute(f"ALTER TABLE env_cache ADD COLUMN {column} TEXT")
            for column, kind in (("torch_npu", "TEXT"), ("npu_available", "INTEGER"),
                                 ("npu_device_count", "INTEGER"), ("npu_error", "TEXT")):
                if column not in env_cols:
                    self._conn.execute(f"ALTER TABLE env_cache ADD COLUMN {column} {kind}")
            self._conn.commit()

    # ---- helpers -----------------------------------------------------
    def _execute(self, sql: str, params: tuple = ()) -> None:
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    def _query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    # ---- platform state ----------------------------------------------
    def set_platform_status(
        self,
        status: PlatformStatus | str,
        started_at: Optional[str] = None,
        stopped_at: Optional[str] = None,
        scheduler_pid: Optional[int] = None,
        last_error: Optional[str] = None,
    ) -> None:
        fields = {"status": status.value if isinstance(status, PlatformStatus) else str(status)}
        if started_at is not None:
            fields["started_at"] = started_at
        if stopped_at is not None:
            fields["stopped_at"] = stopped_at
        if scheduler_pid is not None:
            fields["scheduler_pid"] = scheduler_pid
        if last_error is not None:
            fields["last_error"] = last_error
        with self._lock:
            row = self._conn.execute("SELECT id FROM platform_state WHERE id = 1").fetchone()
            if row:
                sets = ", ".join(f"{k}=?" for k in fields)
                self._conn.execute(f"UPDATE platform_state SET {sets} WHERE id = 1", list(fields.values()))
            else:
                cols = ", ".join(fields)
                ph = ", ".join("?" for _ in fields)
                self._conn.execute(f"INSERT INTO platform_state (id, {cols}) VALUES (1, {ph})", list(fields.values()))
            self._conn.commit()

    def get_platform_status(self) -> Optional[dict]:
        rows = self._query("SELECT * FROM platform_state WHERE id = 1")
        return rows[0] if rows else None

    def claim_scheduler(self, pid: int) -> bool:
        """Allow only one live scheduler to own dispatch, even on concurrent starts."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                state = self._conn.execute(
                    "SELECT status,scheduler_pid FROM platform_state WHERE id = 1"
                ).fetchone()
                if state and state[0] not in (PlatformStatus.OFF.value, PlatformStatus.ERROR.value):
                    if state[1] is None or is_process_alive(state[1]):
                        self._conn.rollback()
                        return False
                if state:
                    self._conn.execute(
                        "UPDATE platform_state SET status=?,started_at=?,scheduler_pid=?,last_error=NULL "
                        "WHERE id=1", (PlatformStatus.RUNNING.value, now_iso(), pid),
                    )
                else:
                    self._conn.execute(
                        "INSERT INTO platform_state (id,status,started_at,scheduler_pid) "
                        "VALUES (1,?,?,?)", (PlatformStatus.RUNNING.value, now_iso(), pid),
                    )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    # ---- runs --------------------------------------------------------
    def add_run(self, rec: dict) -> None:
        rec = dict(rec)
        rec.setdefault("status", ExperimentStatus.PENDING.value)
        rec.setdefault("resources", "{}")
        cols = [c for c in RUNS_COLUMNS if c in rec]
        sql = f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
        self._execute(sql, tuple(rec[c] for c in cols))

    def update_run(self, run_id: str, **fields) -> None:
        fields = {k: v for k, v in fields.items() if k in RUNS_COLUMNS}
        if not fields:
            return
        sets = ", ".join(f"{k}=?" for k in fields)
        self._execute(f"UPDATE runs SET {sets} WHERE run_id = ?", (*fields.values(), run_id))

    def enqueue_resume(self, run_id: str, progress: float) -> bool:
        """Queue a paused run atomically, without reviving a concurrent cancellation."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE runs SET status=?,resume_requested=1,progress=?,pid=NULL,"
                "allocated_gpu_ids=NULL,wait_reason=NULL,started_at=NULL,finished_at=NULL,"
                "heartbeat_at=NULL,error_message=NULL,exit_code=NULL "
                "WHERE run_id=? AND status IN (?,?)",
                (ExperimentStatus.PENDING.value, progress, run_id,
                 ExperimentStatus.PAUSED.value, ExperimentStatus.RECOVERABLE.value),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def reserve_run(self, run_id: str, scheduler_pid: int, gpu_ids: list[int],
                    cpu_cores: int, ram_gb: float, node_cpu: int, node_ram: float) -> bool:
        """Claim one queued run for the current scheduler before spawning it."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                owner = self._conn.execute(
                    "SELECT scheduler_pid FROM platform_state WHERE id = 1"
                ).fetchone()
                row = self._conn.execute(
                    "SELECT status FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if (not owner or owner[0] != scheduler_pid or not row or
                        row[0] not in {s.value for s in QUEUED_STATUSES}):
                    self._conn.rollback()
                    return False
                reserved_cpu = 0
                reserved_ram = 0.0
                for holder in self._conn.execute(
                    "SELECT run_id,status,pid,allocated_gpu_ids,resources FROM runs WHERE run_id != ?",
                    (run_id,),
                ):
                    if not ((holder[2] and is_process_group_alive(holder[2])) or
                            (holder[1] in {s.value for s in ACTIVE_RUN_STATUSES} and not holder[2])):
                        continue
                    resources = json.loads(holder[4] or "{}")
                    reserved_cpu += resources.get("cpu_cores", 0)
                    reserved_ram += resources.get("ram_gb", 0)
                    if gpu_ids and resources.get("gpu_count", 0) > 0:
                        # Old runs have no assignment: conservatively treat every card as busy.
                        assigned = json.loads(holder[3]) if holder[3] is not None else None
                        if assigned is None or set(assigned).intersection(gpu_ids):
                            self._conn.rollback()
                            return False
                if reserved_cpu + cpu_cores > node_cpu or reserved_ram + ram_gb > node_ram:
                    self._conn.rollback()
                    return False
                self._conn.execute(
                    "UPDATE runs SET status = ?, allocated_gpu_ids = ?, wait_reason = NULL "
                    "WHERE run_id = ?",
                    (ExperimentStatus.RUNNING.value, json.dumps(gpu_ids), run_id),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def finish_run_launch(self, run_id: str, pid: int, python_executable: str) -> bool:
        """Publish the child PID without undoing a concurrent cancellation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT status FROM runs WHERE run_id=?", (run_id,)
                ).fetchone()
                active = bool(row and row[0] == ExperimentStatus.RUNNING.value)
                if active:
                    self._conn.execute(
                        "UPDATE runs SET pid=?,started_at=?,heartbeat_at=?,wait_reason=NULL,"
                        "resume_requested=0,python_executable=? WHERE run_id=?",
                        (pid, now_iso(), now_iso(), python_executable, run_id),
                    )
                else:
                    self._conn.execute("UPDATE runs SET pid=? WHERE run_id=?", (pid, run_id))
                self._conn.commit()
                return active
            except Exception:
                self._conn.rollback()
                raise

    def get_run(self, run_id: str) -> Optional[dict]:
        rows = self._query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        return rows[0] if rows else None

    def list_runs(
        self,
        status: Optional[str | Iterable[str]] = None,
        project: Optional[str] = None,
        version: Optional[str] = None,
        limit: Optional[int] = None,
        newest_first: bool = False,
    ) -> list[dict]:
        where, params = [], []
        if status is not None:
            statuses = [status] if isinstance(status, str) else list(status)
            where.append("status IN (" + ", ".join("?" for _ in statuses) + ")")
            params.extend(s.value if isinstance(s, ExperimentStatus) else str(s) for s in statuses)
        if project:
            where.append("project = ?")
            params.append(project)
        if version:
            where.append("version = ?")
            params.append(version)
        sql = "SELECT * FROM runs"
        if where:
            sql += " WHERE " + " AND ".join(where)
        if limit is not None:
            if limit < 1:
                raise ValueError("run limit must be positive")
            # Select the newest matching rows; callers may request newest-first display.
            # rowid resolves same-second submissions in actual insertion order.
            sql += " ORDER BY submitted_at DESC, rowid DESC LIMIT ?"
            params.append(limit)
            rows = self._query(sql, tuple(params))
            return rows if newest_first else list(reversed(rows))
        sql += " ORDER BY submitted_at DESC, rowid DESC" if newest_first else " ORDER BY submitted_at ASC, run_id ASC"
        return self._query(sql, tuple(params))

    def next_run_id(self, project: str, version: str) -> str:
        rows = self._query("SELECT run_id FROM runs")
        nums = []
        for r in rows:
            rid = r["run_id"]
            if rid.startswith("run_"):
                try:
                    nums.append(int(rid[4:]))
                except ValueError:
                    pass
        return f"run_{max(nums, default=0) + 1:03d}"

    # ---- nodes -------------------------------------------------------
    def upsert_node(self, **fields) -> None:
        fields = dict(fields)
        node_id = fields.get("node_id")
        if not node_id:
            raise ValueError("node_id is required")
        now = now_iso()
        with self._lock:
            row = self._conn.execute("SELECT node_id FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if row:
                fields["updated_at"] = now
                sets = ", ".join(f"{k}=?" for k in fields)
                self._conn.execute(f"UPDATE nodes SET {sets} WHERE node_id = ?", (*fields.values(), node_id))
            else:
                fields["created_at"] = now
                fields["updated_at"] = now
                cols = ", ".join(fields)
                ph = ", ".join("?" for _ in fields)
                self._conn.execute(f"INSERT INTO nodes ({cols}) VALUES ({ph})", list(fields.values()))
            self._conn.commit()

    def get_node(self, node_id: str) -> Optional[dict]:
        rows = self._query("SELECT * FROM nodes WHERE node_id = ?", (node_id,))
        return rows[0] if rows else None

    def list_nodes(self) -> list[dict]:
        return self._query("SELECT * FROM nodes ORDER BY node_id")

    # ---- env cache ---------------------------------------------------
    def set_env_cache(
        self,
        name: str,
        python: Optional[str] = None,
        python_version: Optional[str] = None,
        torch: Optional[str] = None,
        cuda: Optional[str] = None,
        cuda_available: Optional[int] = None,
        detected_at: Optional[str] = None,
        packages: Optional[dict[str, str]] = None,
        package_inventory_error: Optional[str] = None,
        torch_npu: Optional[str] = None,
        npu_available: Optional[int] = None,
        npu_device_count: Optional[int] = None,
        npu_error: Optional[str] = None,
    ) -> None:
        fields = {
            "python": python,
            "python_version": python_version,
            "torch": torch,
            "cuda": cuda,
            "cuda_available": cuda_available,
            "detected_at": detected_at or now_iso(),
            "packages": json.dumps(packages, ensure_ascii=False) if packages is not None else None,
            "package_inventory_error": package_inventory_error,
            "torch_npu": torch_npu,
            "npu_available": npu_available,
            "npu_device_count": npu_device_count,
            "npu_error": npu_error,
        }
        with self._lock:
            row = self._conn.execute("SELECT name FROM env_cache WHERE name = ?", (name,)).fetchone()
            if row:
                sets = ", ".join(f"{k}=?" for k in fields)
                self._conn.execute(f"UPDATE env_cache SET {sets} WHERE name = ?", (*fields.values(), name))
            else:
                cols = ", ".join(["name", *fields])
                ph = ", ".join("?" for _ in range(len(fields) + 1))
                self._conn.execute(f"INSERT INTO env_cache ({cols}) VALUES ({ph})", (name, *fields.values()))
            self._conn.commit()

    def get_env_cache(self, name: str) -> Optional[dict]:
        rows = self._query("SELECT * FROM env_cache WHERE name = ?", (name,))
        return rows[0] if rows else None

    def delete_env_cache(self, name: str) -> None:
        self._execute("DELETE FROM env_cache WHERE name = ?", (name,))

    def list_env_cache(self) -> list[dict]:
        return self._query("SELECT * FROM env_cache ORDER BY name")
