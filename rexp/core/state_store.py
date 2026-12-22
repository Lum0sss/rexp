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
    "heartbeat_at", "python_executable", "evaluation_results", "resume_requested", "resume_on_start",
    "priority", "owner_uid", "owner_name", "yield_resume", "yield_target", "source_directory", "run_dir",
    "allocated_gpu_ids", "allocated_device_uuids", "run_kind", "queue_order", "tune_yield", "research_topic", "study", "stage",
]


class StateStore:
    def __new__(cls, paths):
        import os
        if os.environ.get("REXP_LAB_WORKER_SOCKET"):
            from rexp.server.lab_client import WorkerStore
            return WorkerStore(paths)
        return super().__new__(cls)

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
                CREATE TABLE IF NOT EXISTS dispatch_clock (sequence INTEGER PRIMARY KEY AUTOINCREMENT);
                CREATE TABLE IF NOT EXISTS lab_dispatch (
                    id INTEGER PRIMARY KEY CHECK(id=1), plan TEXT, reservations TEXT NOT NULL DEFAULT '{}'
                );
                INSERT OR IGNORE INTO lab_dispatch(id) VALUES(1);
                CREATE TABLE IF NOT EXISTS tune_leases (
                    lease_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, trial_id TEXT NOT NULL,
                    pid INTEGER NOT NULL, controller_pid INTEGER NOT NULL, status TEXT NOT NULL,
                    queue_order INTEGER NOT NULL, resources TEXT NOT NULL, allocated_gpu_ids TEXT,
                    wait_reason TEXT, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tune_leases_run ON tune_leases(run_id,status);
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
            if "accelerator_probe_error" not in cols:
                self._conn.execute("ALTER TABLE nodes ADD COLUMN accelerator_probe_error TEXT")
            run_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(runs)").fetchall()}
            for column, definition in (("queue_order", "INTEGER"), ("tune_yield", "INTEGER"), ("resume_on_start", "INTEGER NOT NULL DEFAULT 0")):
                if column not in run_cols:
                    self._conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {definition}")
            for row in self._conn.execute("SELECT run_id FROM runs WHERE queue_order IS NULL ORDER BY rowid").fetchall():
                order = self._conn.execute("INSERT INTO dispatch_clock DEFAULT VALUES").lastrowid
                self._conn.execute("UPDATE runs SET queue_order=? WHERE run_id=?", (order, row[0]))
            for column, definition in (("priority", "INTEGER NOT NULL DEFAULT 0"),
                                       ("owner_uid", "INTEGER"), ("owner_name", "TEXT"),
                                       ("yield_resume", "INTEGER NOT NULL DEFAULT 0"), ("yield_target", "TEXT"),
                                       ("source_directory", "TEXT"), ("run_dir", "TEXT")):
                if column not in run_cols:
                    self._conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {definition}")
            self._conn.execute("CREATE TABLE IF NOT EXISTS lab_workers (run_id TEXT PRIMARY KEY, token_hash TEXT NOT NULL, uid INTEGER NOT NULL)")
            for column in ("research_topic", "study", "stage"):

                if column not in run_cols:
                    self._conn.execute(f"ALTER TABLE runs ADD COLUMN {column} TEXT")
            if "run_kind" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN run_kind TEXT NOT NULL DEFAULT 'experiment'")
            if "description" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN description TEXT")
            if "total_samples" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN total_samples INTEGER")
            if "allocated_gpu_ids" not in run_cols:
                self._conn.execute("ALTER TABLE runs ADD COLUMN allocated_gpu_ids TEXT")
            for table_name in ("runs", "tune_leases"):
                columns = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table_name})")}
                if 'allocated_device_uuids' not in columns:
                    self._conn.execute(f"ALTER TABLE {table_name} ADD COLUMN allocated_device_uuids TEXT")
            env_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(env_cache)").fetchall()}
            for column in ("packages", "package_inventory_error"):
                if column not in env_cols:
                    self._conn.execute(f"ALTER TABLE env_cache ADD COLUMN {column} TEXT")
            for column, kind in (("torch_npu", "TEXT"), ("npu_available", "INTEGER"),
                                 ("npu_device_count", "INTEGER"), ("npu_error", "TEXT"),
                                 ('torch_musa', 'TEXT'), ('musa_available', 'INTEGER'),
                                 ('musa_device_count', 'INTEGER'), ('musa_error', 'TEXT')):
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
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                rec["queue_order"] = self._conn.execute("INSERT INTO dispatch_clock DEFAULT VALUES").lastrowid
                from rexp.core.schemas import ExperimentConfig
                config = ExperimentConfig.from_yaml_text(rec["config_snapshot"]) if rec.get("config_snapshot") else None
                rec["tune_yield"] = int(config.tune.yield_to_normal) if config and config.tune else None
                cols = [c for c in RUNS_COLUMNS if c in rec]
                self._conn.execute(f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", tuple(rec[c] for c in cols))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def update_run(self, run_id: str, **fields) -> None:
        fields = {k: v for k, v in fields.items() if k in RUNS_COLUMNS}
        if not fields:
            return
        sets = ", ".join(f"{k}=?" for k in fields)
        self._execute(f"UPDATE runs SET {sets} WHERE run_id = ?", (*fields.values(), run_id))

    def update_run_if_status(self, run_id: str, statuses: tuple[str, ...], **fields) -> bool:
        """Apply a state transition without overwriting a concurrent terminal state."""
        fields = {k: v for k, v in fields.items() if k in RUNS_COLUMNS}
        if not fields or not statuses:
            return False
        sets = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE runs SET {sets} WHERE run_id=? AND status IN ({','.join('?' for _ in statuses)})",
                (*fields.values(), run_id, *statuses),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def enqueue_resume(self, run_id: str, progress: float, *, keep_order=False) -> bool:
        """Queue a paused run atomically, without reviving a concurrent cancellation."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE runs SET status=?,resume_requested=1,resume_on_start=0,progress=?,pid=NULL,"
                "allocated_gpu_ids=NULL,allocated_device_uuids=NULL,wait_reason=NULL,started_at=NULL,finished_at=NULL,"
                "heartbeat_at=NULL,error_message=NULL,exit_code=NULL,yield_resume=0,yield_target=NULL "
                "WHERE run_id=? AND status IN (?,?)",
                (ExperimentStatus.PENDING.value, progress, run_id,
                 ExperimentStatus.PAUSED.value, ExperimentStatus.RECOVERABLE.value),
            )
            if cursor.rowcount and not keep_order:
                order = self._conn.execute("INSERT INTO dispatch_clock DEFAULT VALUES").lastrowid
                self._conn.execute("UPDATE runs SET queue_order=? WHERE run_id=?", (order, run_id))
            self._conn.commit()
            return cursor.rowcount == 1

    def reserve_run(self, run_id: str, scheduler_pid: int, gpu_ids: list[int],
                    cpu_cores: int, ram_gb: float, node_cpu: int, node_ram: float, device_uuids: list[str] | None = None) -> bool:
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
                if not self._capacity_available(gpu_ids, cpu_cores, ram_gb, node_cpu, node_ram, exclude_run=run_id, device_uuids=device_uuids):
                    self._conn.rollback()
                    return False
                self._conn.execute(
                    "UPDATE runs SET status = ?, allocated_gpu_ids = ?, allocated_device_uuids = ?, wait_reason = NULL "
                    "WHERE run_id = ?",
                    (ExperimentStatus.RUNNING.value, json.dumps(gpu_ids), json.dumps(device_uuids) if device_uuids is not None else None, run_id),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def exited_process_candidates(self):
        return self._query(
            "SELECT run_id,pid,status,finished_at,allocated_gpu_ids FROM runs "
            "WHERE (status='CANCELLED' AND finished_at IS NULL) OR (allocated_gpu_ids IS NOT NULL AND pid IS NOT NULL)"
        )

    def resource_holders(self, exclude_run=None):
        holders = []
        active = tuple(status.value for status in ACTIVE_RUN_STATUSES)
        for run in self._query("SELECT * FROM runs WHERE pid IS NOT NULL OR status IN (?,?)", active):
            if run['run_id'] == exclude_run or run.get('run_kind') == 'tune':
                continue
            if ((run.get('pid') and is_process_group_alive(run['pid'])) or
                    (run['status'] in {s.value for s in ACTIVE_RUN_STATUSES} and not run.get('pid'))):
                holders.append(run)
        for lease in self.trial_leases():
            if lease['status'] in {'GRANTED', 'RELEASING'}:
                holders.append({**lease, 'run_id': f"{lease['run_id']}/{lease['trial_id']}"})
        return holders

    def _capacity_available(self, gpu_ids, cpu, ram, node_cpu, node_ram, exclude_run=None, device_uuids=None):
        holders = self.resource_holders(exclude_run)
        for holder in holders:
            res = json.loads(holder.get('resources') or '{}')
            ids = holder.get('allocated_gpu_ids')
            if gpu_ids and res.get('gpu_count', 0):
                pinned = holder.get('allocated_device_uuids')
                if device_uuids is not None and pinned is not None:
                    if set(device_uuids).intersection(json.loads(pinned)):
                        return False
                elif ids is None or set(gpu_ids).intersection(json.loads(ids)):
                    return False
        return (sum(json.loads(h.get('resources') or '{}').get('cpu_cores', 0) for h in holders) + cpu <= node_cpu and
                sum(json.loads(h.get('resources') or '{}').get('ram_gb', 0) for h in holders) + ram <= node_ram)

    def trial_leases(self, run_id=None):
        sql = "SELECT * FROM tune_leases WHERE status != 'RELEASED'"
        return self._query(sql + (" AND run_id=?" if run_id else "") + " ORDER BY queue_order", (run_id,) if run_id else ())

    def request_trial(self, lease_id, run_id, trial_id, pid, controller_pid, resources):
        with self._lock:
            try:
                self._conn.execute('BEGIN IMMEDIATE')
                order = self._conn.execute('INSERT INTO dispatch_clock DEFAULT VALUES').lastrowid
                self._conn.execute("INSERT INTO tune_leases (lease_id,run_id,trial_id,pid,controller_pid,status,queue_order,resources,created_at) VALUES (?,?,?,?,?,'REQUESTED',?,?,?)",
                                   (lease_id, run_id, trial_id, pid, controller_pid, order, json.dumps(resources), now_iso()))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def get_trial_lease(self, lease_id):
        rows = self._query('SELECT * FROM tune_leases WHERE lease_id=?', (lease_id,))
        return rows[0] if rows else None

    def update_trial_lease(self, lease_id, *, status=None, wait_reason=None):
        if status:
            self._execute('UPDATE tune_leases SET status=?,wait_reason=? WHERE lease_id=?', (status, wait_reason, lease_id))
        else:
            self._execute('UPDATE tune_leases SET wait_reason=? WHERE lease_id=?', (wait_reason, lease_id))

    def trial_fits_pool(self, lease, gpu_count, parent=None):
        from rexp.core.schemas import ExperimentConfig

        parent = parent or self.get_run(lease["run_id"])
        if not parent or parent["status"] != ExperimentStatus.RUNNING.value:
            return False
        if not is_process_alive(lease["pid"]) or not is_process_alive(lease["controller_pid"]):
            return False
        config = ExperimentConfig.from_yaml_text(parent["config_snapshot"])
        siblings = [json.loads(row["resources"]) for row in self.trial_leases(parent["run_id"])
                    if row["status"] in {"GRANTED", "RELEASING"}]
        resources = json.loads(lease["resources"])
        limits = config.resources
        return (len(siblings) < config.tune.max_concurrent_trials
                and sum(row["gpu_count"] for row in siblings) + gpu_count <= limits.gpu_count
                and sum(row["cpu_cores"] for row in siblings) + resources["cpu_cores"] <= limits.cpu_cores
                and sum(row["ram_gb"] for row in siblings) + resources["ram_gb"] <= limits.ram_gb)

    def reserve_trial(self, lease_id, scheduler_pid, gpu_ids, node_cpu, node_ram, device_uuids=None):
        with self._lock:
            try:
                self._conn.execute('BEGIN IMMEDIATE')
                state = self.get_platform_status() or {}
                lease = self.get_trial_lease(lease_id)
                run = self.get_run(lease['run_id']) if lease else None
                if (state.get('scheduler_pid') != scheduler_pid or not lease or lease['status'] != 'REQUESTED' or
                        not run or run['status'] != ExperimentStatus.RUNNING.value or not is_process_alive(lease['pid']) or
                        not is_process_alive(lease['controller_pid'])):
                    self._conn.rollback()
                    return False
                res = json.loads(lease['resources'])
                if (not self.trial_fits_pool(lease, len(gpu_ids), run) or
                        not self._capacity_available(gpu_ids, res['cpu_cores'], res['ram_gb'], node_cpu, node_ram, device_uuids=device_uuids)):
                    self._conn.rollback()
                    return False
                self._conn.execute("UPDATE tune_leases SET status='GRANTED',allocated_gpu_ids=?,allocated_device_uuids=?,wait_reason=NULL WHERE lease_id=?", (json.dumps(gpu_ids), json.dumps(device_uuids) if device_uuids is not None else None, lease_id))
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def set_tune_yield(self, run_id, enabled):
        with self._lock:
            row = self.get_run(run_id)
            if not row or row.get('run_kind') != 'tune':
                raise ValueError(f'{run_id} is not a parameter search')
            self._execute('UPDATE runs SET tune_yield=? WHERE run_id=?', (int(enabled), run_id))
            return {'run_id': run_id, 'yield_to_normal': enabled, 'trial_priority': int(row.get('priority') or 0) + int(enabled),
                    'effective': 'next_dispatch'}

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
        return self._search_allocations(rows)[0] if rows else None

    def list_runs(
        self,
        status: Optional[str | Iterable[str]] = None,
        project: Optional[str] = None,
        version: Optional[str] = None,
        limit: Optional[int] = None,
        newest_first: bool = False,
        search: Optional[str] = None,
        research_topic: Optional[str] = None,
        stage: Optional[str] = None,
        *, owner_uid: int | None = None, owner_name: str | None = None, kind: str | None = None,
    ) -> list[dict]:
        where, params = [], []
        if owner_uid is not None:
            where.append("owner_uid=? AND owner_name=?")
            params.extend((owner_uid, owner_name))
        elif owner_name is not None:
            where.append("owner_name=?")
            params.append(owner_name)
        if kind is not None:
            where.append("run_kind=?")
            params.append(kind)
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
        if research_topic:
            where.append("research_topic = ?")
            params.append(research_topic)
        if stage:
            where.append("stage = ?")
            params.append(stage)
        # instr treats %, _ and quotes literally; filters apply before LIMIT.
        for term in (search or "").lower().split():
            fields = ("run_id", "project", "version", "experiment_name", "description", "research_topic", "study")
            where.append("(" + " OR ".join(f"instr(lower(coalesce({field}, '')), ?) > 0" for field in fields) + ")")
            params.extend([term] * len(fields))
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
            rows = self._search_allocations(self._query(sql, tuple(params)))
            return rows if newest_first else list(reversed(rows))
        sql += " ORDER BY submitted_at DESC, rowid DESC" if newest_first else " ORDER BY submitted_at ASC, run_id ASC"
        return self._search_allocations(self._query(sql, tuple(params)))

    def run_page(self, *, page=1, page_size=30, search="", status="all", kind="all", owner_uid=None, owner_name=None):
        if type(page) is not int or page < 1 or type(page_size) is not int or not 1 <= page_size <= 100:
            raise ValueError("Invalid page or page_size")
        where, values = [], []
        if owner_uid is not None:
            where.append("owner_uid=?"); values.append(owner_uid)
        if owner_name is not None:
            where.append("owner_name=?"); values.append(owner_name)
        if status == "active":
            where.append("status NOT IN ('COMPLETED','FAILED','CANCELLED')")
        elif status != "all":
            where.append("status=?"); values.append(status)
        if kind != "all":
            if kind not in ("experiment", "tune"):
                raise ValueError("Invalid run kind")
            where.append("run_kind=?"); values.append(kind)
        for term in search.lower().split():
            where.append("instr(lower(coalesce(description,'') || ' ' || run_id || ' ' || project || ' ' || coalesce(owner_name,'')),?)>0")
            values.append(term)
        clause = " WHERE " + " AND ".join(where) if where else ""
        total = self._query("SELECT count(*) AS total FROM runs" + clause, tuple(values))[0]["total"]
        page = min(page, max(1, (total + page_size - 1) // page_size))
        rows = self._query("SELECT * FROM runs" + clause + " ORDER BY submitted_at DESC,rowid DESC LIMIT ? OFFSET ?",
                           (*values, page_size, (page-1)*page_size))
        return {"schema_version": 1, "runs": self._search_allocations(rows), "page": page,
                "page_size": page_size, "total": total}

    def yielded_runs(self):
        return self._query("SELECT * FROM runs WHERE yield_resume=1 AND status IN ('PAUSED','RECOVERABLE')")

    def lab_dispatch_state(self):
        row = self._query("SELECT plan,reservations FROM lab_dispatch WHERE id=1")[0]
        return (json.loads(row["plan"]) if row["plan"] else None, json.loads(row["reservations"]))

    def set_lab_plan(self, plan):
        # Only one confirmed priority run can hold cards on a node at a time.
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE lab_dispatch SET plan=? WHERE id=1 AND plan IS NULL", (json.dumps(plan),))
            self._conn.commit()
            return cursor.rowcount == 1

    def clear_lab_plan(self, plan_id):
        self._execute("UPDATE lab_dispatch SET plan=NULL WHERE id=1 AND json_extract(plan,'$.id')=?", (plan_id,))

    def save_reservations(self, reservations):
        value = json.dumps(reservations, sort_keys=True)
        self._execute("UPDATE lab_dispatch SET reservations=? WHERE id=1 AND reservations<>?", (value, value))

    def run_counts(self, owner_uid=None, owner_name=None):
        if owner_uid is not None:
            clause, args = " WHERE owner_uid=? AND owner_name=?", (owner_uid, owner_name)
        elif owner_name is not None:
            clause, args = " WHERE owner_name=?", (owner_name,)
        else:
            clause, args = "", ()
        return {row["status"]: row["count"] for row in self._query(
            "SELECT status,count(*) AS count FROM runs" + clause + " GROUP BY status", args)}

    def _search_allocations(self, rows):
        searches = {r['run_id']: r for r in rows if r.get('run_kind') == 'tune'}
        if searches:
            devices = {key: set() for key in searches}
            for lease in self.trial_leases():
                if lease['run_id'] in devices and lease['status'] in {'GRANTED', 'RELEASING'}:
                    devices[lease['run_id']].update(json.loads(lease['allocated_gpu_ids'] or '[]'))
            for key, row in searches.items():
                row['allocated_gpu_ids'] = json.dumps(sorted(devices[key]))
        return rows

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
        torch_musa: Optional[str] = None,
        musa_available: Optional[int] = None,
        musa_device_count: Optional[int] = None,
        musa_error: Optional[str] = None,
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
            'torch_musa': torch_musa,
            'musa_available': musa_available,
            'musa_device_count': musa_device_count,
            'musa_error': musa_error,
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
