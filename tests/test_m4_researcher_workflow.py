"""Comprehensive ZERO-MOCK unit & integration tests for Milestone 4 Stream A (all 8 researcher upgrades).

Covers:
1. Feature #8: Per-file `md5` alongside `sha256` in `rexp/hub/job_staging.py` (including CRLF byte preservation).
2. Feature #1: Consistent cloud node log reading (`/root/autodl-tmp/rexp-users/<user>` + cold SSH fallback).
3. Feature #3: Candidate node set (`candidate_nodes` / `candidateNodes`) expansion in submit & update.
4. Feature #4: Project tag (`project`, `rexp:<kind>:proj=<p>`, `job_meta.project` migration) + node reservations.
5. Feature #2b: Modify pending jobs (`PATCH /api/plugins/jobs/:jobId` + `scontrol update` argv & mock mutation).
6. Feature #5: Job wait endpoint (`POST /api/plugins/jobs/wait` — `any`, `all`, timeout, ownership).
7. Feature #6: Live per-job GPU SM utilization, VRAM & power joined from `TelemetryStore` on `slurm_jobs`.
8. Feature #7: Node environment / model dir / recommended Python inventory (`capabilities` + `cloud/instances`).
"""
from __future__ import annotations

import errno
import gc
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import tarfile
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Mapping
import unittest

from rexp.hub.job_staging import (
    build_deterministic_tar_gz,
    pack_local_path_to_tar_gz,
    validate_and_inspect_tar_gz,
)
from rexp.hub.kernel.contracts import (
    AuthContext,
    STRICT_PENDING_SLURM_STATES,
    SubmitJobSpec,
    format_rexp_comment,
    is_strictly_pending_slurm_job,
    parse_rexp_comment,
)
from rexp.hub.kernel.host import RouteError, Router
from rexp.hub.kernel import ownership as ownership_mod
from rexp.hub.kernel.ownership import resolve_caller_identities
from rexp.hub.kernel.registry import DEFAULT_PLUGIN_MANIFEST, PluginRegistry
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.modules.cloud import CloudModulePlugin
from rexp.hub.plugins.modules import jobs as jobs_mod
from rexp.hub.plugins.modules.jobs import (
    JobsModulePlugin,
    _ENV_PROBE_CACHE,
    _expand_candidate_nodes,
    _extract_job_gpu_metrics,
    _find_store_node_for_slurm,
    acquire_waiter_slot,
    finalize_wait_result,
    get_job_wait_broker,
    poll_jobs_wait_once,
    release_waiter_slot,
    resolve_node_env_profile,
    validate_wait_request,
)
from rexp.hub.plugins.modules.zones import ZonesModulePlugin
from rexp.hub.plugins.providers.mock import MockProvider
from rexp.hub.plugins.schedulers import slurm as slurm_mod
from rexp.hub.plugins.schedulers.slurm import (
    JobNotPendingError,
    MockSlurmSchedulerPlugin,
    SlurmSchedulerPlugin,
    build_sbatch_argv,
    build_update_job_argv,
    is_safe_default_workdir_log_root,
    parse_sacct_json,
    parse_squeue_json,
    resolve_local_os_user,
)
from rexp.hub.store import HubStore


# ---------------------------------------------------------------------------
# Lightweight real-protocol test harnesses (no mock library stubs)
# ---------------------------------------------------------------------------


class _RecordingSshRunner:
    """Deterministic SSH transport double implementing SshRunner.exec()."""

    def __init__(self, handler=None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    def exec(self, target: Mapping[str, Any], command: str, *, timeout_s: float = 10.0) -> dict[str, Any]:
        call = {"target": dict(target), "command": command, "timeout_s": timeout_s}
        self.calls.append(call)
        if callable(self._handler):
            return self._handler(target, command, timeout_s)
        return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}


class _InMemoryCloudSlurmManager:
    """Minimal real attachment & ssh_config_path holder matching CloudSlurmManager interface."""

    def __init__(self, *, ssh_config_path: str | Path = "", attachments: list[dict[str, Any]] | None = None) -> None:
        self.enabled = True
        self.ssh_config_path = Path(ssh_config_path) if ssh_config_path else None
        self.jump_host = ""
        self._attachments = list(attachments or [])

    def list_attachments(self, *, include_detached: bool = False) -> list[dict[str, Any]]:
        if include_detached:
            return [dict(a) for a in self._attachments]
        return [dict(a) for a in self._attachments if a.get("status") != "detached"]

    def is_op_active_on_current_thread(self) -> bool:
        return False

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None


class _LocalTestHub:
    """Self-contained real Hub context wiring TelemetryStore, PluginRegistry, Router, and real plugins."""

    def __init__(
        self,
        *,
        scheduler: Any = None,
        inline_overrides: Mapping[str, Any] | None = None,
        ssh_runner: Any = None,
        sqlite_path: str | Path = ":memory:",
        cloud_manager: Any = None,
        include_mock_provider: bool = False,
        zones_plugin: ZonesModulePlugin | None = None,
        hub_store: Any = None,
    ) -> None:
        self.store = TelemetryStore(sqlite_path=str(sqlite_path))
        self._hub_store = hub_store
        self.registry = PluginRegistry(inline_overrides=inline_overrides or {})
        self.scheduler = scheduler if scheduler is not None else MockSlurmSchedulerPlugin()
        self.ssh_runner = ssh_runner if ssh_runner is not None else _RecordingSshRunner()
        self.router = Router()
        self.providers: dict[str, Any] = {}
        if include_mock_provider:
            self.providers["mock"] = MockProvider()
        self.modules: dict[str, dict[str, Any]] = {}
        self.runtime_host = "127.0.0.1"
        self.runtime_port = 8765
        self.runtime_scheme = "http"

        self.jobs_plugin = JobsModulePlugin()
        self.modules["jobs"] = {"plugin": self.jobs_plugin}

        self.cloud_plugin = CloudModulePlugin(slurm_manager=cloud_manager)
        self.modules["cloud"] = {"plugin": self.cloud_plugin}

        if zones_plugin is not None:
            self.zones_plugin = zones_plugin
            self.modules["zones"] = {"plugin": zones_plugin}
        else:
            self.zones_plugin = None

        self.jobs_plugin.register_routes(self.router, self)
        self.cloud_plugin.register_routes(self.router, self)

    @property
    def host(self) -> "_LocalTestHub":
        return self

    @property
    def plugin_host(self) -> "_LocalTestHub":
        return self

    def is_module_enabled(self, mod_id: str) -> bool:
        return mod_id in self.modules

    def get_scheduler(self) -> Any:
        return self.scheduler

    def get_hub_store(self) -> Any:
        return self._hub_store

    def get_provider(self, pid: str) -> Any:
        return self.providers.get(pid)

    def get_plugin_config(self) -> dict[str, Any]:
        return self.registry.get_plugin_config("modules", "cloud") or {}

    def close(self) -> None:
        self.jobs_plugin.stop()
        self.store.close()


ADMIN_USER = AuthContext(user_id="admin", name="Admin", role="admin", strategy="forward-auth")
ALICE_WRITER = AuthContext(user_id="alice", name="Alice", role="writer", strategy="forward-auth")
BOB_WRITER = AuthContext(user_id="bob", name="Bob", role="writer", strategy="forward-auth")
VIEWER_USER = AuthContext(user_id="viewer", name="Viewer", role="viewer", strategy="forward-auth")


class TestFeature8StageFileMd5(unittest.TestCase):
    def test_stage_endpoint_and_helpers_emit_accurate_md5_and_preserve_crlf(self) -> None:
        crlf_content = "alpha=1\r\nbeta=2\r\n"
        crlf_bytes = crlf_content.encode("utf-8")
        lf_bytes = b"alpha=1\nbeta=2\n"
        self.assertNotEqual(hashlib.md5(crlf_bytes).hexdigest(), hashlib.md5(lf_bytes).hexdigest())

        archive, manifest = build_deterministic_tar_gz(
            [{"path": "cfg/env.ini", "content": crlf_content}]
        )
        self.assertEqual(manifest[0]["md5"], hashlib.md5(crlf_bytes).hexdigest())
        self.assertEqual(manifest[0]["sha256"], hashlib.sha256(crlf_bytes).hexdigest())

        _sha, _sz, inspected = validate_and_inspect_tar_gz(archive)
        self.assertEqual(inspected, manifest)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
            self.assertEqual(tf.extractfile("cfg/env.ini").read(), crlf_bytes)

        with tempfile.TemporaryDirectory() as tmp:
            src_file = Path(tmp) / "script.sh"
            src_file.write_bytes(crlf_bytes)
            packed, packed_manifest = pack_local_path_to_tar_gz(src_file)
            self.assertEqual(packed_manifest[0]["md5"], hashlib.md5(crlf_bytes).hexdigest())
            self.assertEqual(validate_and_inspect_tar_gz(packed)[2], packed_manifest)

            hub = _LocalTestHub(
                inline_overrides={"plugins": {"modules": {"jobs": {"stageDir": str(Path(tmp) / "stages")}}}}
            )
            try:
                ok, res = hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/stage",
                    body={"files": [{"path": "train.py", "content": crlf_content}]},
                    user=ALICE_WRITER,
                )
                self.assertTrue(ok)
                self.assertTrue(res["ok"])
                self.assertEqual(len(res["files"]), 1)
                self.assertEqual(res["files"][0]["md5"], hashlib.md5(crlf_bytes).hexdigest())
                self.assertEqual(res["files"][0]["sha256"], hashlib.sha256(crlf_bytes).hexdigest())
            finally:
                hub.close()


class TestFeature1CloudNodeLogs(unittest.TestCase):
    def test_is_safe_default_workdir_log_root_cloud_nvme_rules(self) -> None:
        # Allowed: user's own private AutoDL NVMe workspace and subdirectories
        self.assertTrue(
            is_safe_default_workdir_log_root(
                "/root/autodl-tmp/rexp-users/alice",
                hub_protected_dirs=["/root", "/root/.rexp-hub"],
                sudo_user="alice",
            )
        )
        self.assertTrue(
            is_safe_default_workdir_log_root(
                "/root/autodl-tmp/rexp-users/alice/exp1/run42",
                hub_protected_dirs=["/root", "/root/.rexp-hub"],
                sudo_user="alice",
            )
        )

        # Rejected: bare /root, .ssh, .bash_history, parent dirs, other users, traversal, missing/root sudo_user
        for bad_dir, su in (
            ("/root", "alice"),
            ("/root/.ssh", "alice"),
            ("/root/.bash_history", "alice"),
            ("/root/autodl-tmp", "alice"),
            ("/root/autodl-tmp/rexp-users", "alice"),
            ("/root/autodl-tmp/rexp-users/bob", "alice"),
            ("/root/autodl-tmp/rexp-users/bob/exp1", "alice"),
            ("/root/autodl-tmp/rexp-users/alice/.ssh", "alice"),
            ("/root/autodl-tmp/rexp-users/alice/../bob", "alice"),
            ("/root/autodl-tmp/rexp-users/alice", None),
            ("/root/autodl-tmp/rexp-users/root", "root"),
        ):
            self.assertFalse(
                is_safe_default_workdir_log_root(bad_dir, sudo_user=su),
                msg=f"Expected rejection for workdir={bad_dir!r} sudo_user={su!r}",
            )

    def test_slurm_submit_as_user_uses_cloud_nvme_workdir_log_path(self) -> None:
        captured: list[list[str]] = []

        def _fake_runner(argv: list[str], extra_env: dict[str, str] | None = None):
            del extra_env
            captured.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="777\n", stderr="")

        sched = SlurmSchedulerPlugin(runner=_fake_runner, submit_as_user=True, log_dir="/tmp")
        # Safe user NVMe workspace -> logs directly inside workdir
        spec_ok = SubmitJobSpec(
            name="cloud-nvme-job",
            command="python train.py",
            user="alice",
            workdir="/root/autodl-tmp/rexp-users/alice/exp1",
        ).validate()
        res_ok = sched.submit_job(spec_ok)
        self.assertEqual(res_ok["details"]["stdout"], "/root/autodl-tmp/rexp-users/alice/exp1/rexp-slurm-777.out")
        self.assertIn("--output=/root/autodl-tmp/rexp-users/alice/exp1/rexp-slurm-%j.out", captured[-1])

        # Other user's NVMe workspace -> falls back to /tmp
        spec_other = SubmitJobSpec(
            name="other-user-dir",
            command="python train.py",
            user="alice",
            workdir="/root/autodl-tmp/rexp-users/bob/exp1",
        ).validate()
        res_other = sched.submit_job(spec_other)
        self.assertEqual(res_other["details"]["stdout"], "/tmp/rexp-slurm-777.out")

    def test_cloud_job_logs_reads_tmp_and_owner_nvme_and_falls_back_to_cloud_manager_ssh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ssh_cfg = Path(tmp) / "cloud_ssh_config"
            ssh_cfg.write_text(
                "Host cloud-autodl-99\n"
                "  HostName example.invalid\n"
                "  Port 22022\n"
                "  User root\n",
                encoding="utf-8",
            )

            job_records = {
                "501": {
                    "job_id": 501,
                    "name": "tmp-log-job",
                    "user_name": "alice",
                    "partition": "zone-cloud",
                    "job_state": ["RUNNING"],
                    "nodes": "cloud-autodl-99",
                    "batch_host": "cloud-autodl-99",
                    "current_working_directory": "/tmp",
                    "standard_output": "/tmp/rexp-slurm-501.out",
                    "comment": "rexp:command",
                },
                "502": {
                    "job_id": 502,
                    "name": "nvme-log-job",
                    "user_name": "alice",
                    "partition": "zone-cloud",
                    "job_state": ["RUNNING"],
                    "nodes": "cloud-autodl-99",
                    "batch_host": "cloud-autodl-99",
                    "current_working_directory": "/root/autodl-tmp/rexp-users/alice",
                    "standard_output": "/root/autodl-tmp/rexp-users/alice/rexp-slurm-502.out",
                    "comment": "rexp:command",
                },
                "503": {
                    "job_id": 503,
                    "name": "cross-user-log-job",
                    "user_name": "alice",
                    "partition": "zone-cloud",
                    "job_state": ["RUNNING"],
                    "nodes": "cloud-autodl-99",
                    "batch_host": "cloud-autodl-99",
                    "current_working_directory": "/root/autodl-tmp/rexp-users/bob",
                    "standard_output": "/root/autodl-tmp/rexp-users/bob/rexp-slurm-503.out",
                    "comment": "rexp:command",
                },
            }

            def _slurm_runner(argv: list[str], extra_env=None):
                del extra_env
                if argv[:2] == ["squeue", "-j"]:
                    jid = argv[2]
                    rec = job_records.get(jid)
                    return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"jobs": [rec] if rec else []}), stderr="")
                return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")

            def _ssh_exec(target: Mapping[str, Any], cmd: str, timeout_s: float) -> dict[str, Any]:
                del timeout_s
                if "rexp-slurm-501.out" in cmd:
                    return {"ok": True, "returncode": 0, "stdout": "cloud tmp line 1\ncloud tmp line 2\n", "stderr": ""}
                if "rexp-slurm-502.out" in cmd:
                    return {"ok": True, "returncode": 0, "stdout": "nvme epoch 1 loss=0.42\n", "stderr": ""}
                return {"ok": False, "returncode": 42, "stdout": "", "stderr": "REXP_LOG_NOT_FOUND"}

            ssh_runner = _RecordingSshRunner(handler=_ssh_exec)
            cloud_mgr = _InMemoryCloudSlurmManager(
                ssh_config_path=ssh_cfg,
                attachments=[
                    {
                        "provider": "autodl",
                        "instanceId": "inst-99",
                        "nodeName": "cloud-autodl-99",
                        "partition": "zone-cloud",
                        "status": "attached",
                        "sshHost": "example.invalid",
                        "sshPort": 22022,
                        "sshUser": "root",
                    }
                ],
            )
            sched = SlurmSchedulerPlugin(runner=_slurm_runner, log_dir="/scratch")
            hub = _LocalTestHub(scheduler=sched, ssh_runner=ssh_runner, cloud_manager=cloud_mgr)
            try:
                # Notice: `cloud-autodl-99` is NOT in `hub.store` at all (simulating cold startup/standby)!
                self.assertIsNone(hub.store.get_node("cloud-autodl-99"))
                resolved = _find_store_node_for_slurm(hub.store, "cloud-autodl-99", ctx=hub)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved["ssh"]["alias"], "cloud-autodl-99")
                self.assertEqual(resolved["ssh"]["configFile"], str(ssh_cfg))

                # 1. /tmp log read via SSH fallback
                ok1, res1 = hub.router.dispatch("GET", "/api/plugins/jobs/501/logs", user=ALICE_WRITER)
                self.assertTrue(ok1)
                self.assertEqual(res1["content"], "cloud tmp line 1\ncloud tmp line 2")
                self.assertEqual(ssh_runner.calls[-1]["target"]["alias"], "cloud-autodl-99")

                # 2. Owner NVMe workspace log read via SSH fallback
                ok2, res2 = hub.router.dispatch("GET", "/api/plugins/jobs/502/logs", user=ALICE_WRITER)
                self.assertTrue(ok2)
                self.assertEqual(res2["content"], "nvme epoch 1 loss=0.42")
                self.assertIn("/root/autodl-tmp/rexp-users/alice", ssh_runner.calls[-1]["command"])

                # 3. Other user's NVMe workspace MUST be blocked (403 FORBIDDEN_LOG_PATH)
                with self.assertRaises(RouteError) as err_ctx:
                    hub.router.dispatch("GET", "/api/plugins/jobs/503/logs", user=ADMIN_USER)
                self.assertEqual(err_ctx.exception.status, 403)
                self.assertEqual(err_ctx.exception.code, "FORBIDDEN_LOG_PATH")
            finally:
                hub.close()


class TestFeature3CandidateNodes(unittest.TestCase):
    def test_submit_spec_validation_for_candidate_nodes(self) -> None:
        spec = SubmitJobSpec.from_dict(
            {"name": "cand-spec", "command": "python train.py", "candidateNodes": ["node-flagship", "node-main"]}
        )
        self.assertEqual(spec.candidate_nodes, ["node-flagship", "node-main"])
        self.assertEqual(spec.to_dict()["candidateNodes"], ["node-flagship", "node-main"])

        # Both nodelist and candidate_nodes -> ValueError
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict(
                {
                    "name": "conflict",
                    "command": "echo hi",
                    "nodelist": ["node-flagship"],
                    "candidateNodes": ["node-main"],
                }
            )

        # Overlap between candidate_nodes and exclude_nodes -> ValueError
        with self.assertRaises(ValueError):
            SubmitJobSpec.from_dict(
                {
                    "name": "overlap",
                    "command": "echo hi",
                    "candidate_nodes": ["node-flagship", "node-main"],
                    "exclude_nodes": ["node-main"],
                }
            )

    def test_expand_candidate_nodes_and_submit_auto_partition_and_exclude(self) -> None:
        hub = _LocalTestHub()
        try:
            # Auto-infer partition zone-a and exclude node-mixed-a
            eff_part, eff_excl = _expand_candidate_nodes(
                hub.scheduler,
                ["node-flagship", "node-main"],
                partition=None,
                exclude_nodes=[],
            )
            self.assertEqual(eff_part, "zone-a")
            self.assertEqual(eff_excl, ["node-mixed-a"])

            # Submit via HTTP route with candidateNodes
            ok, res = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={
                    "name": "any-idle-job",
                    "command": "python train.py",
                    "candidateNodes": ["node-flagship", "node-main"],
                    "gpuCount": 1,
                },
                user=ADMIN_USER,
            )
            self.assertTrue(ok)
            argv = res["details"]["argv"]
            self.assertIn("--partition=zone-a", argv)
            self.assertIn("--exclude=node-mixed-a", argv)
            self.assertFalse(any(a.startswith("--nodelist=") for a in argv))

            # Unknown candidate node -> 400 INVALID_CANDIDATE_NODES
            with self.assertRaises(RouteError) as bad_node:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={"name": "bad-cand", "command": "echo 1", "candidateNodes": ["nonexistent-node"]},
                    user=ADMIN_USER,
                )
            self.assertEqual(bad_node.exception.status, 400)
            self.assertEqual(bad_node.exception.code, "INVALID_CANDIDATE_NODES")

            # Disjoint partitions without explicit partition -> 400 INVALID_CANDIDATE_NODES
            with self.assertRaises(RouteError) as bad_part:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={"name": "disjoint", "command": "echo 1", "candidateNodes": ["node-flagship", "node-win-b"]},
                    user=ADMIN_USER,
                )
            self.assertEqual(bad_part.exception.status, 400)
            self.assertEqual(bad_part.exception.code, "INVALID_CANDIDATE_NODES")
        finally:
            hub.close()


class TestFeature4ProjectTagAndReservations(unittest.TestCase):
    def test_comment_helpers_and_slurm_parsers_round_trip(self) -> None:
        self.assertEqual(format_rexp_comment("command"), "rexp:command")
        self.assertEqual(format_rexp_comment("command", "llm-sft"), "rexp:command:proj=llm-sft")
        self.assertEqual(parse_rexp_comment("rexp:command"), ("command", None))
        self.assertEqual(parse_rexp_comment("rexp:interactive:proj=vision-v2"), ("interactive", "vision-v2"))
        self.assertEqual(parse_rexp_comment("unrelated-comment"), (None, None))

        spec = SubmitJobSpec(name="proj-job", command="python run.py", project="llm-sft").validate()
        argv = build_sbatch_argv(spec)
        self.assertIn("--comment=rexp:command:proj=llm-sft", argv)

        sq = parse_squeue_json(
            {"jobs": [{"job_id": 201, "name": "proj-job", "job_state": ["RUNNING"], "comment": "rexp:command:proj=llm-sft"}]}
        )
        self.assertEqual(sq[0]["project"], "llm-sft")

        sa = parse_sacct_json(
            {
                "jobs": [
                    {
                        "job_id": 201,
                        "name": "proj-job",
                        "state": {"current": ["COMPLETED"]},
                        "comment": {"job": "rexp:experiment:proj=llm-sft"},
                    }
                ]
            }
        )
        self.assertEqual(sa[0]["project"], "llm-sft")

    def test_store_additive_job_meta_project_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_telemetry.db"
            # Create a legacy DB WITHOUT the `project` column
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE job_meta (
                  job_id TEXT PRIMARY KEY,
                  stdout TEXT,
                  stderr TEXT,
                  node TEXT,
                  job_kind TEXT,
                  user_name TEXT,
                  workdir TEXT,
                  submitted_at INTEGER NOT NULL,
                  meta_json TEXT
                );
                INSERT INTO job_meta (job_id, stdout, node, job_kind, user_name, workdir, submitted_at)
                VALUES ('42', '/tmp/rexp-slurm-42.out', 'node-main', 'command', 'alice', '/tmp', 1700000000000);
                """
            )
            conn.commit()
            conn.close()

            store = TelemetryStore(sqlite_path=str(db_path))
            try:
                old_rec = store.get_job_meta("42")
                self.assertIsNotNone(old_rec)
                self.assertIsNone(old_rec["project"])

                store.save_job_meta("43", node="node-flagship", project="proj-alpha", user="alice")
                rec43 = store.get_job_meta("43")
                self.assertEqual(rec43["project"], "proj-alpha")
                all_meta = store.get_all_job_meta(limit=50)
                self.assertEqual(all_meta["43"]["project"], "proj-alpha")
            finally:
                store.close()

    def test_reservations_crud_capabilities_and_submit_enforcement(self) -> None:
        hub = _LocalTestHub()
        try:
            # Viewer cannot create reservation
            with self.assertRaises(RouteError) as v_err:
                hub.router.dispatch(
                    "PUT",
                    "/api/plugins/jobs/reservations/node-flagship",
                    body={"project": "proj-alpha"},
                    user=VIEWER_USER,
                )
            self.assertEqual(v_err.exception.status, 403)

            # Alice reserves node-flagship for proj-alpha
            ok, put_res = hub.router.dispatch(
                "PUT",
                "/api/plugins/jobs/reservations/node-flagship",
                body={"project": "proj-alpha", "note": "deadline training"},
                user=ALICE_WRITER,
            )
            self.assertTrue(ok)
            self.assertEqual(put_res["reservation"]["project"], "proj-alpha")
            self.assertEqual(put_res["reservation"]["reservedBy"], "alice")

            # Bob (non-admin writer) cannot overwrite or release Alice's reservation
            with self.assertRaises(RouteError) as bob_put:
                hub.router.dispatch(
                    "PUT",
                    "/api/plugins/jobs/reservations/node-flagship",
                    body={"project": "proj-beta"},
                    user=BOB_WRITER,
                )
            self.assertEqual(bob_put.exception.status, 403)
            with self.assertRaises(RouteError) as bob_del:
                hub.router.dispatch("DELETE", "/api/plugins/jobs/reservations/node-flagship", user=BOB_WRITER)
            self.assertEqual(bob_del.exception.status, 403)

            # Viewer can list reservations and inspect capabilities
            ok_list, list_res = hub.router.dispatch("GET", "/api/plugins/jobs/reservations", user=VIEWER_USER)
            self.assertTrue(ok_list)
            self.assertEqual(len(list_res["reservations"]), 1)

            ok_cap, cap_res = hub.router.dispatch("GET", "/api/plugins/jobs/capabilities", user=VIEWER_USER)
            self.assertTrue(ok_cap)
            cap_by_name = {n["name"]: n for n in cap_res["nodes"]}
            self.assertEqual(cap_by_name["node-flagship"]["reservedProject"], "proj-alpha")
            self.assertEqual(cap_by_name["node-flagship"]["reservation"]["note"], "deadline training")
            self.assertIsNone(cap_by_name["node-main"]["reservedProject"])

            # 1. Explicit nodelist with wrong project -> 409 NODE_RESERVED_FOR_PROJECT
            with self.assertRaises(RouteError) as res_conflict:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={
                        "name": "steal-gpu",
                        "command": "python train.py",
                        "nodelist": ["node-flagship"],
                        "project": "proj-beta",
                    },
                    user=BOB_WRITER,
                )
            self.assertEqual(res_conflict.exception.status, 409)
            self.assertEqual(res_conflict.exception.code, "NODE_RESERVED_FOR_PROJECT")
            self.assertIn("node-flagship", res_conflict.exception.message)
            self.assertIn("proj-alpha", res_conflict.exception.message)

            # 2. Non-admin cannot pass ignoreReservation=True
            with self.assertRaises(RouteError) as non_admin_ov:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={
                        "name": "try-override",
                        "command": "python train.py",
                        "nodelist": ["node-flagship"],
                        "project": "proj-beta",
                        "ignoreReservation": True,
                    },
                    user=BOB_WRITER,
                )
            self.assertEqual(non_admin_ov.exception.status, 403)

            # 3. Admin override with ignoreReservation=True succeeds
            ok_ov, _ = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={
                    "name": "admin-override",
                    "command": "python train.py",
                    "nodelist": ["node-flagship"],
                    "project": "proj-beta",
                    "ignoreReservation": True,
                },
                user=ADMIN_USER,
            )
            self.assertTrue(ok_ov)

            # 4. Matching project succeeds and exposes `project` in jobs/list & jobs/history
            ok_match, match_res = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={
                    "name": "alpha-run",
                    "command": "python alpha.py",
                    "nodelist": ["node-flagship"],
                    "project": "proj-alpha",
                },
                user=ALICE_WRITER,
            )
            self.assertTrue(ok_match)
            alpha_jid = match_res["jobId"]

            # 5. Multi-candidate where one is reserved -> reserved node auto-excluded, free candidate runs
            ok_cand, cand_res = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={
                    "name": "beta-cand",
                    "command": "python beta.py",
                    "candidateNodes": ["node-flagship", "node-main"],
                    "project": "proj-beta",
                },
                user=BOB_WRITER,
            )
            self.assertTrue(ok_cand)
            self.assertIn("--exclude=node-flagship,node-mixed-a", cand_res["details"]["argv"])
            self.assertEqual(cand_res["details"]["assignedNode"], "node-main")

            # 6. ALL candidateNodes reserved for another project -> 409 NODE_RESERVED_FOR_PROJECT
            with self.assertRaises(RouteError) as all_res_err:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={
                        "name": "beta-all-blocked",
                        "command": "python beta.py",
                        "candidateNodes": ["node-flagship"],
                        "project": "proj-beta",
                    },
                    user=BOB_WRITER,
                )
            self.assertEqual(all_res_err.exception.status, 409)
            self.assertEqual(all_res_err.exception.code, "NODE_RESERVED_FOR_PROJECT")

            # 7. Partition-wide submission auto-excludes node-flagship for proj-beta
            ok_part, part_res = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={
                    "name": "beta-partition",
                    "command": "python beta.py",
                    "partition": "zone-a",
                    "project": "proj-beta",
                },
                user=BOB_WRITER,
            )
            self.assertTrue(ok_part)
            self.assertIn("--exclude=node-flagship", part_res["details"]["argv"])

            # Verify `project` on jobs/list & jobs/history after cancelling alpha_jid
            _, jobs_res = hub.router.dispatch("GET", "/api/plugins/jobs/list", user=ADMIN_USER)
            alpha_job = next(j for j in jobs_res["jobs"] if j["jobId"] == alpha_jid)
            self.assertEqual(alpha_job["project"], "proj-alpha")

            hub.router.dispatch("POST", f"/api/plugins/jobs/{alpha_jid}/cancel", user=ALICE_WRITER)
            _, hist_res = hub.router.dispatch("GET", "/api/plugins/jobs/history", user=ADMIN_USER)
            hist_alpha = next(j for j in hist_res["jobs"] if j["jobId"] == alpha_jid)
            self.assertEqual(hist_alpha["project"], "proj-alpha")

            # Admin releases Alice's reservation
            ok_rel, rel_res = hub.router.dispatch("DELETE", "/api/plugins/jobs/reservations/node-flagship", user=ADMIN_USER)
            self.assertTrue(ok_rel)
            self.assertTrue(rel_res["released"])
        finally:
            hub.close()


class TestFeature2bModifyPendingJobs(unittest.TestCase):
    def test_build_update_job_argv_and_real_slurm_plugin_exec(self) -> None:
        argv = build_update_job_argv(
            "103",
            nodelist=[],
            exclude_nodes=["node-mixed-a"],
            partition="zone-a",
            time_limit="02:00:00",
        )
        self.assertEqual(
            argv,
            [
                "scontrol",
                "update",
                "JobId=103",
                "NodeList=",
                "ExcNodeList=node-mixed-a",
                "Partition=zone-a",
                "TimeLimit=02:00:00",
            ],
        )

        recorded: list[list[str]] = []

        def _runner(cmd: list[str], extra_env=None):
            del extra_env
            recorded.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        sched = SlurmSchedulerPlugin(runner=_runner, submit_as_user=True)
        res = sched.update_job("103", nodelist=["node-main"], exclude_nodes=[], user="alice")
        self.assertTrue(res["ok"])
        self.assertEqual(
            recorded[0],
            ["sudo", "-n", "-u", "alice", "scontrol", "update", "JobId=103", "NodeList=node-main", "ExcNodeList="],
        )

    def test_patch_pending_job_route_state_ownership_candidates_and_reservations(self) -> None:
        hub = _LocalTestHub()
        try:
            # Job 103 is pending (owner: carol, requiredNodes: node-mixed-a); Job 101 is running (owner: alice)
            # 1. Running job placement change -> 409 JOB_NOT_PENDING
            with self.assertRaises(RouteError) as not_pending:
                hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/101",
                    body={"nodelist": ["node-flagship"]},
                    user=ADMIN_USER,
                )
            self.assertEqual(not_pending.exception.status, 409)
            self.assertEqual(not_pending.exception.code, "JOB_NOT_PENDING")

            # 2. Non-admin modifying another user's pending job -> 403 FORBIDDEN
            with self.assertRaises(RouteError) as wrong_owner:
                hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/103",
                    body={"nodelist": ["node-main"]},
                    user=ALICE_WRITER,
                )
            self.assertEqual(wrong_owner.exception.status, 403)

            # 3. Reservation enforcement on PATCH: reserve node-flagship for proj-alpha
            hub.router.dispatch(
                "PUT",
                "/api/plugins/jobs/reservations/node-flagship",
                body={"project": "proj-alpha"},
                user=ADMIN_USER,
            )
            with self.assertRaises(RouteError) as patch_res_err:
                hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/103",
                    body={"nodelist": ["node-flagship"]},
                    user=ADMIN_USER,
                )
            self.assertEqual(patch_res_err.exception.status, 409)
            self.assertEqual(patch_res_err.exception.code, "NODE_RESERVED_FOR_PROJECT")

            # 4. PATCH pending job 103 with candidateNodes clears old pinned node and excludes reserved + non-candidates
            ok, patch_res = hub.router.dispatch(
                "PATCH",
                "/api/plugins/jobs/103",
                body={"candidateNodes": ["node-flagship", "node-main"], "timeLimit": "03:00:00"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok)
            self.assertTrue(patch_res["ok"])
            self.assertEqual(patch_res["updated"]["nodelist"], [])
            self.assertEqual(patch_res["updated"]["candidateNodes"], ["node-main"])
            self.assertEqual(patch_res["updated"]["excludeNodes"], ["node-flagship", "node-mixed-a"])
            self.assertEqual(patch_res["updated"]["partition"], "zone-a")
            self.assertEqual(patch_res["updated"]["timeLimit"], "03:00:00")

            # Confirm mock job state mutated cleanly
            detail_103 = hub.scheduler.get_job_detail("103")
            self.assertEqual(detail_103["requiredNodes"], "")
            self.assertEqual(detail_103["excludedNodes"], "node-flagship,node-mixed-a")
            self.assertEqual(detail_103["timeLimitMin"], 180)
        finally:
            hub.close()


class TestFeature5JobWaitEndpoint(unittest.TestCase):
    def test_wait_any_all_timeout_and_ownership(self) -> None:
        hub = _LocalTestHub()
        try:
            # 1. `any` returns immediately when job 100 is already in history while 101 is still running
            ok_any, res_any = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/wait",
                body={"jobIds": ["100", "101"], "mode": "any", "timeoutSeconds": 5, "pollIntervalSeconds": 0.5},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_any)
            self.assertFalse(res_any["timedOut"])
            self.assertEqual(res_any["mode"], "any")
            self.assertEqual([c["jobId"] for c in res_any["completed"]], ["100"])
            self.assertEqual(res_any["completed"][0]["state"], "completed")
            self.assertEqual(res_any["completed"][0]["exitCode"], 0)
            self.assertEqual(res_any["completed"][0]["node"], "node-mixed-a")
            self.assertEqual([r["jobId"] for r in res_any["remaining"]], ["101"])

            # 2. `all` blocks until remaining job finishes in a background thread
            _, sub_res = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={"name": "wait-me", "command": "python run.py", "project": "proj-wait"},
                user=ALICE_WRITER,
            )
            wait_jid = sub_res["jobId"]

            def _finish_soon() -> None:
                time.sleep(0.25)
                hub.scheduler.cancel_job(wait_jid)

            t = threading.Thread(target=_finish_soon, daemon=True)
            t.start()
            ok_all, res_all = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/wait",
                body={"jobIds": [wait_jid], "mode": "all", "timeoutSeconds": 5, "pollIntervalSeconds": 0.5},
                user=ALICE_WRITER,
            )
            t.join(timeout=2.0)
            self.assertTrue(ok_all)
            self.assertFalse(res_all["timedOut"])
            self.assertEqual(len(res_all["completed"]), 1)
            self.assertEqual(res_all["completed"][0]["jobId"], wait_jid)
            self.assertEqual(res_all["completed"][0]["state"], "cancelled")
            self.assertEqual(res_all["completed"][0]["project"], "proj-wait")
            self.assertEqual(res_all["remaining"], [])

            # 3. Timeout on active job 101
            ok_to, res_to = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/wait",
                body={"jobIds": ["101"], "mode": "all", "timeoutSeconds": 1, "pollIntervalSeconds": 0.5},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_to)
            self.assertTrue(res_to["timedOut"])
            self.assertEqual(res_to["completed"], [])
            self.assertEqual([r["jobId"] for r in res_to["remaining"]], ["101"])

            # 4. Non-admin ownership check: bob cannot wait on alice's job 101
            with self.assertRaises(RouteError) as own_err:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/wait",
                    body={"jobIds": ["101"], "mode": "any", "timeoutSeconds": 1},
                    user=BOB_WRITER,
                )
            self.assertEqual(own_err.exception.status, 403)
        finally:
            hub.close()


class TestFeature6LiveJobGpuMetrics(unittest.TestCase):
    def test_running_jobs_join_live_gpu_sm_vram_power_from_store(self) -> None:
        hub = _LocalTestHub()
        try:
            now = int(time.time() * 1000)
            hub.store.upsert_node({"id": "main-host", "provider": "static-ssh", "slurmNode": "node-main", "zone": "zone-a"})
            hub.store.upsert_node({"id": "node-flagship", "provider": "static-ssh", "slurmNode": "node-flagship", "zone": "zone-a"})

            # Populate live GPU & pmon process metrics for node-main (job 101 owns GPUs 0..3)
            hub.store.update_processes(
                "main-host",
                [
                    {"gpuUuid": "GPU-M0", "pid": 1001, "name": "torchrun", "user": "alice", "usedMiB": 20000, "smPct": 90.0, "memPct": 60.0},
                    {"gpuUuid": "GPU-M1", "pid": 1002, "name": "torchrun", "user": "alice", "usedMiB": 21000, "smPct": 80.0, "memPct": 58.0},
                    {"gpuUuid": "GPU-M2", "pid": 1003, "name": "torchrun", "user": "alice", "usedMiB": 22000, "smPct": 85.0, "memPct": 62.0},
                    {"gpuUuid": "GPU-M3", "pid": 1004, "name": "torchrun", "user": "alice", "usedMiB": 19000, "smPct": 95.0, "memPct": 64.0},
                ],
                now_ms=now,
                pmon_available=True,
            )
            hub.store.update_gpus(
                "main-host",
                [
                    {"index": 0, "uuid": "GPU-M0", "name": "RTX 3090", "util": 88, "memUsedMiB": 20000, "memTotalMiB": 24576, "powerW": 320.5, "powerLimitW": 350.0, "tempC": 71, "pmonAvailable": True},
                    {"index": 1, "uuid": "GPU-M1", "name": "RTX 3090", "util": 79, "memUsedMiB": 21000, "memTotalMiB": 24576, "powerW": 310.0, "powerLimitW": 350.0, "tempC": 70, "pmonAvailable": True},
                    {"index": 2, "uuid": "GPU-M2", "name": "RTX 3090", "util": 84, "memUsedMiB": 22000, "memTotalMiB": 24576, "powerW": 330.2, "powerLimitW": 350.0, "tempC": 73, "pmonAvailable": True},
                    {"index": 3, "uuid": "GPU-M3", "name": "RTX 3090", "util": 92, "memUsedMiB": 19000, "memTotalMiB": 24576, "powerW": 340.3, "powerLimitW": 350.0, "tempC": 74, "pmonAvailable": True},
                    {"index": 4, "uuid": "GPU-M4", "name": "RTX 3090", "util": 0, "memUsedMiB": 10, "memTotalMiB": 24576, "powerW": 25.0, "powerLimitW": 350.0, "tempC": 35, "pmonAvailable": True},
                ],
                now_ms=now,
            )
            hub.store.update_slurm_node_state(
                "main-host",
                gpu_owners={str(i): {"source": "slurm", "jobId": "101"} for i in range(4)},
                gpus_total=8,
            )

            # Verify get_node_runtime_map maps both id and slurmNode alias
            rt_map = hub.store.get_node_runtime_map()
            self.assertIn("main-host", rt_map)
            self.assertIn("node-main", rt_map)
            self.assertEqual(len(rt_map["node-main"]["gpus"]), 5)

            ok, list_res = hub.router.dispatch("GET", "/api/plugins/jobs/list", user=ADMIN_USER)
            self.assertTrue(ok)
            by_id = {j["jobId"]: j for j in list_res["jobs"]}

            # Running job 101: 4 GPUs matched -> mean SM = (90+80+85+95)/4 = 87.5, sum power = 1301.0, sum mem = 82000.0
            j101 = by_id["101"]
            self.assertEqual(len(j101["gpuMetrics"]), 4)
            self.assertEqual(j101["gpuSmPct"], 87.5)
            self.assertEqual(j101["gpuPowerW"], 1301.0)
            self.assertEqual(j101["gpuMemUsedMiB"], 82000.0)
            self.assertEqual(j101["gpuMetrics"][0]["name"], "RTX 3090")
            self.assertTrue(j101["gpuMetrics"][0]["pmonAvailable"])

            # Queued job 103 & running job 102 (no GPU telemetry pushed on node-flagship yet) -> empty metrics
            self.assertEqual(by_id["103"]["gpuMetrics"], [])
            self.assertIsNone(by_id["103"]["gpuSmPct"])
            self.assertIsNone(by_id["103"]["gpuPowerW"])
            self.assertIsNone(by_id["103"]["gpuMemUsedMiB"])
            self.assertEqual(by_id["102"]["gpuMetrics"], [])
            self.assertIsNone(by_id["102"]["gpuSmPct"])
        finally:
            hub.close()


class TestFeature7NodeEnvInventory(unittest.TestCase):
    def test_registry_defaults_and_capabilities_plus_live_probe_and_cloud_instances(self) -> None:
        jobs_defaults = DEFAULT_PLUGIN_MANIFEST["plugins"]["modules"]["jobs"]
        self.assertEqual(jobs_defaults["nodeEnvironments"], {})
        self.assertEqual(jobs_defaults["envProbeTtlSeconds"], 300)

        def _probe_ssh(target: Mapping[str, Any], cmd: str, timeout_s: float) -> dict[str, Any]:
            del target, cmd, timeout_s
            return {
                "ok": True,
                "returncode": 0,
                "stdout": (
                    "PY:/root/autodl-tmp/torch-venv/bin/python\n"
                    "PY:/usr/bin/python3\n"
                    "DIR:/autodl-fs/data/models\n"
                    "MODEL:Qwen3-8B\n"
                    "MODEL:Llama-3.1-8B\n"
                ),
                "stderr": "",
            }

        ssh_runner = _RecordingSshRunner(handler=_probe_ssh)
        zones_plugin = ZonesModulePlugin()
        # Seed cached zone storage entries for zone-a (zero SSH latency)
        zones_plugin._cache[("zone-a", "/mnt/zone-shared", "local:node-flagship:100:")] = (
            time.monotonic(),
            {
                "subpath": "",
                "entries": [{"name": "models", "kind": "dir"}, {"name": "datasets", "kind": "dir"}],
            },
        )
        zones_plugin._cache[("zone-a", "/mnt/zone-shared", "local:node-flagship:100:models")] = (
            time.monotonic(),
            {
                "subpath": "models",
                "entries": [{"name": "Qwen2.5-7B-Instruct", "kind": "dir"}],
            },
        )

        cloud_mgr = _InMemoryCloudSlurmManager(
            attachments=[
                {
                    "provider": "autodl",
                    "instanceId": "autodl-mock-4090d",
                    "nodeName": "cloud-autodl-4090d",
                    "partition": "zone-cloud",
                    "status": "attached",
                }
            ]
        )

        overrides = {
            "plugins": {
                "modules": {
                    "jobs": {
                        "envProbeTtlSeconds": 300,
                        "nodeEnvironments": {
                            "node-flagship": {
                                "recommendedPython": "/opt/envs/flagship/bin/python",
                                "notes": "CUDA 12.8 Blackwell ready",
                            },
                            "zone-cloud": {
                                "recommendedPython": "/root/miniconda3/bin/python",
                                "modelDirs": ["/autodl-fs/data/models"],
                                "notes": "AutoDL container defaults",
                            },
                        },
                    },
                    "zones": {
                        "defaultMountPath": "/mnt/zone-shared",
                    },
                }
            }
        }

        hub = _LocalTestHub(
            inline_overrides=overrides,
            ssh_runner=ssh_runner,
            cloud_manager=cloud_mgr,
            include_mock_provider=True,
            zones_plugin=zones_plugin,
        )
        try:
            hub.store.upsert_node(
                {
                    "id": "node-flagship",
                    "provider": "static-ssh",
                    "slurmNode": "node-flagship",
                    "zone": "zone-a",
                    "ssh": {"alias": "node-flagship"},
                    "meta": {"envProfile": {"venvs": ["/opt/envs/flagship"]}},
                }
            )
            hub.store.upsert_node(
                {
                    "id": "node-main",
                    "provider": "static-ssh",
                    "slurmNode": "node-main",
                    "zone": "zone-a",
                    "ssh": {"alias": "node-main"},
                }
            )

            # 1. capabilities WITHOUT includeEnv -> static config + zone models with ZERO SSH calls!
            ok_cap, cap_res = hub.router.dispatch("GET", "/api/plugins/jobs/capabilities", user=VIEWER_USER)
            self.assertTrue(ok_cap)
            self.assertEqual(len(ssh_runner.calls), 0)
            nodes_by_name = {n["name"]: n for n in cap_res["nodes"]}

            fl_env = nodes_by_name["node-flagship"]["envProfile"]
            self.assertEqual(fl_env["recommendedPython"], "/opt/envs/flagship/bin/python")
            self.assertIn("/opt/envs/flagship", fl_env["venvs"])
            self.assertIn("/mnt/zone-shared/models", fl_env["modelDirs"])
            self.assertIn("Qwen2.5-7B-Instruct", fl_env["models"])
            self.assertEqual(fl_env["source"], "mixed")

            # 2. capabilities WITH ?includeEnv=1 -> runs SSH probe and caches within TTL
            ok_cap_live, cap_live_res = hub.router.dispatch(
                "GET",
                "/api/plugins/jobs/capabilities",
                query={"includeEnv": "1"},
                user=VIEWER_USER,
            )
            self.assertTrue(ok_cap_live)
            ssh_calls_after_first = len(ssh_runner.calls)
            self.assertGreaterEqual(ssh_calls_after_first, 2)
            main_env = {n["name"]: n for n in cap_live_res["nodes"]}["node-main"]["envProfile"]
            self.assertEqual(main_env["recommendedPython"], "/root/autodl-tmp/torch-venv/bin/python")
            self.assertIn("/root/autodl-tmp/torch-venv", main_env["venvs"])
            self.assertIn("Qwen3-8B", main_env["models"])
            self.assertEqual(main_env["source"], "mixed")

            # Second ?includeEnv=1 call hits cache -> ZERO new SSH calls!
            hub.router.dispatch(
                "GET",
                "/api/plugins/jobs/capabilities",
                query={"includeEnv": "1"},
                user=VIEWER_USER,
            )
            self.assertEqual(len(ssh_runner.calls), ssh_calls_after_first)

            # 3. Cloud instances route attaches non-empty envProfile for Slurm-attached instance (no LAN zone leak)
            ok_ci, ci_res = hub.router.dispatch("GET", "/api/plugins/cloud/instances", user=VIEWER_USER)
            self.assertTrue(ok_ci)
            autodl_inst = next(i for i in ci_res["instances"] if i["id"] == "autodl-mock-4090d")
            self.assertIn("envProfile", autodl_inst)
            self.assertEqual(autodl_inst["envProfile"]["recommendedPython"], "/root/miniconda3/bin/python")
            self.assertEqual(autodl_inst["envProfile"]["modelDirs"], ["/autodl-fs/data/models"])
            self.assertNotIn("/mnt/zone-shared", autodl_inst["envProfile"]["modelDirs"])

            # Verify direct resolve_node_env_profile for cloud node doesn't pull LAN zone storage
            cloud_env = resolve_node_env_profile(
                hub,
                "cloud-autodl-4090d",
                {"id": "cloud-autodl-4090d", "zone": "zone-cloud", "provider": "autodl"},
                probe_live=False,
            )
            self.assertEqual(cloud_env["source"], "config")
            self.assertEqual(cloud_env["recommendedPython"], "/root/miniconda3/bin/python")
        finally:
            hub.close()


class _FakePwdTable:
    """Minimal POSIX `pwd` table stub for deterministic UID placeholder testing across Windows & Linux."""

    def __init__(self, entries: Mapping[str, int]) -> None:
        self._by_name = dict(entries)
        self._by_uid = {uid: name for name, uid in entries.items()}

    def getpwnam(self, name: str) -> SimpleNamespace:
        if name not in self._by_name:
            raise KeyError(name)
        return SimpleNamespace(pw_name=name, pw_uid=self._by_name[name], pw_dir=f"/home/{name}")

    def getpwuid(self, uid: int) -> SimpleNamespace:
        if uid not in self._by_uid:
            raise KeyError(uid)
        name = self._by_uid[uid]
        return SimpleNamespace(pw_name=name, pw_uid=uid, pw_dir=f"/home/{name}")


class TestM4Round2MechanismFixes(unittest.TestCase):
    """Zero-mock regression tests for Milestone 4 Round-2 Stream A mechanism fixes."""

    def test_p0_1_root_permission_error_check_local_fs_and_uid_placeholder_cloud_nvme(self) -> None:
        # 1. Simulate Linux mode-0700 `/root` raising PermissionError(EACCES) on both Windows & Linux
        fs_stat_calls: list[str] = []
        symlink_paths: set[str] = {"/root/autodl-tmp/rexp-users/alice/local-link"}

        class _RestrictedRootPath:
            def __init__(self, raw: str | Path) -> None:
                self._raw = str(raw)
                self._norm = self._raw.replace("\\", "/")
                self._real = Path(raw)

            def is_symlink(self) -> bool:
                fs_stat_calls.append(f"is_symlink:{self._norm}")
                if self._norm in symlink_paths:
                    return True
                if self._norm == "/tmp/unreadable-dir" or self._norm.startswith("/root/"):
                    raise PermissionError(errno.EACCES, "Permission denied", self._raw)
                return self._real.is_symlink()

            def exists(self) -> bool:
                fs_stat_calls.append(f"exists:{self._norm}")
                if self._norm == "/tmp/unreadable-dir" or self._norm.startswith("/root/"):
                    raise PermissionError(errno.EACCES, "Permission denied", self._raw)
                return self._real.exists()

            def resolve(self) -> Path:
                return self._real.resolve()

            def __str__(self) -> str:
                return self._raw

            def __getattr__(self, name: str) -> Any:
                return getattr(self._real, name)

            @classmethod
            def home(cls) -> Path:
                return Path.home()

        orig_path_cls = slurm_mod.Path
        try:
            slurm_mod.Path = _RestrictedRootPath  # type: ignore[assignment]
            # EACCES on `/root/autodl-tmp/rexp-users/alice` allowed when sudo_user matches alice (even via sequence with rexp_u2001)
            self.assertTrue(
                is_safe_default_workdir_log_root(
                    "/root/autodl-tmp/rexp-users/alice/exp1",
                    sudo_user="alice",
                    check_local_fs=True,
                )
            )
            self.assertTrue(
                is_safe_default_workdir_log_root(
                    "/root/autodl-tmp/rexp-users/alice/exp1",
                    sudo_user=["rexp_u2001", "alice"],
                    check_local_fs=True,
                )
            )
            # Wrong user or sensitive path still rejected under EACCES
            self.assertFalse(
                is_safe_default_workdir_log_root(
                    "/root/autodl-tmp/rexp-users/bob/exp1",
                    sudo_user=["rexp_u2001", "alice"],
                    check_local_fs=True,
                )
            )
            self.assertFalse(
                is_safe_default_workdir_log_root(
                    "/root/.ssh",
                    sudo_user=["rexp_u2001", "alice"],
                    check_local_fs=True,
                )
            )
            # Non-cloud path raising PermissionError still fails closed
            self.assertFalse(
                is_safe_default_workdir_log_root(
                    "/tmp/unreadable-dir",
                    sudo_user="alice",
                    check_local_fs=True,
                )
            )
            # Real accessible local symlink still returns False!
            self.assertFalse(
                is_safe_default_workdir_log_root(
                    "/root/autodl-tmp/rexp-users/alice/local-link",
                    sudo_user="alice",
                    check_local_fs=True,
                )
            )

            # check_local_fs=False skips local FS stat completely while preserving lexical + protected checks
            fs_stat_calls.clear()
            self.assertTrue(
                is_safe_default_workdir_log_root(
                    "/root/autodl-tmp/rexp-users/alice/exp1",
                    sudo_user=["rexp_u2001", "alice"],
                    hub_protected_dirs=["/root/.rexp-hub"],
                    check_local_fs=False,
                )
            )
            self.assertFalse(
                is_safe_default_workdir_log_root(
                    "/root/.rexp-hub/logs",
                    sudo_user=["rexp_u2001", "alice"],
                    hub_protected_dirs=["/root/.rexp-hub"],
                    check_local_fs=False,
                )
            )
            self.assertEqual(
                [c for c in fs_stat_calls if "alice/exp1" in c],
                [],
            )
        finally:
            slurm_mod.Path = orig_path_cls  # type: ignore[assignment]

        # 2. End-to-end UID placeholder `rexp_u2001` mapped to cloud `alice` (submit + remote log read)
        with tempfile.TemporaryDirectory() as tmp:
            hub_store = HubStore(Path(tmp) / "hub.db")
            hub_store.upsert_user_node_binding("alice", "cloud-autodl-4090d", "alice", uid=2001)
            hub_store.upsert_user_node_binding("alice", "node-other", "alice_other", uid=2009)

            recorded_sbatch: list[list[str]] = []

            def _slurm_runner(argv: list[str], extra_env=None):
                del extra_env
                recorded_sbatch.append(list(argv))
                if "sbatch" in argv:
                    return subprocess.CompletedProcess(argv, 0, stdout="777\n", stderr="")
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"jobs": []}), stderr="")

            def _ssh_exec(target: Mapping[str, Any], cmd: str, timeout_s: float) -> dict[str, Any]:
                del target, timeout_s
                if "/root/autodl-tmp/rexp-users/alice/exp1/rexp-slurm-777.out" in cmd:
                    return {"ok": True, "returncode": 0, "stdout": "epoch=1 loss=0.42\n", "stderr": ""}
                return {"ok": False, "returncode": 1, "stdout": "", "stderr": "not found"}

            fake_pwd = _FakePwdTable({"hubowner": 1000, "rexp_u2001": 2001, "rexp_u2009": 2009})
            ssh_runner = _RecordingSshRunner(handler=_ssh_exec)
            sched = SlurmSchedulerPlugin(runner=_slurm_runner, log_dir=tmp, submit_as_user=True, sudo_bin="/usr/bin/sudo")
            hub = _LocalTestHub(scheduler=sched, ssh_runner=ssh_runner, hub_store=hub_store)

            orig_own_pwd = ownership_mod.pwd
            orig_jobs_pwd = jobs_mod.pwd
            orig_slurm_pwd = slurm_mod.pwd
            orig_jobs_os = jobs_mod.resolve_local_os_user
            orig_slurm_os = slurm_mod.resolve_local_os_user
            orig_slurm_path = slurm_mod.Path
            try:
                ownership_mod.pwd = fake_pwd  # type: ignore[assignment]
                jobs_mod.pwd = fake_pwd  # type: ignore[assignment]
                slurm_mod.pwd = fake_pwd  # type: ignore[assignment]
                jobs_mod.resolve_local_os_user = lambda: "hubowner"
                slurm_mod.resolve_local_os_user = lambda: "hubowner"
                slurm_mod.Path = _RestrictedRootPath  # type: ignore[assignment]

                hub.store.upsert_node(
                    {
                        "id": "cloud-autodl-4090d",
                        "provider": "autodl",
                        "slurmNode": "cloud-autodl-4090d",
                        "zone": "zone-cloud",
                        "ssh": {"alias": "cloud-autodl-4090d"},
                    }
                )

                # resolve_caller_identities scopes strictly to node_name and resolves pwd.getpwuid
                scoped_id = resolve_caller_identities(hub, "alice", node_name="cloud-autodl-4090d")
                self.assertEqual(scoped_id["caller_id"], "alice")
                self.assertEqual(scoped_id["server_usernames"], {"alice"})
                self.assertEqual(scoped_id["hub_placeholders"], {"rexp_u2001"})
                self.assertEqual(scoped_id["uids"], {2001})

                # Submit as alice -> Hub submits via sudo -u rexp_u2001 and allows cloud NVMe workdir log!
                ok_sub, sub_res = hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={
                        "name": "cloud-nvme-uid",
                        "command": "python train.py",
                        "nodelist": ["cloud-autodl-4090d"],
                        "workdir": "/root/autodl-tmp/rexp-users/alice/exp1",
                    },
                    user=ALICE_WRITER,
                )
                self.assertTrue(ok_sub)
                self.assertEqual(sub_res["jobId"], "777")
                self.assertIn("rexp_u2001", recorded_sbatch[0])
                self.assertIn(
                    "--output=/root/autodl-tmp/rexp-users/alice/exp1/rexp-slurm-%j.out",
                    recorded_sbatch[0],
                )

                # Read logs as alice (and admin) via remote SSH even though job_meta.user == rexp_u2001
                hub.store.save_job_meta("777", node="cloud-autodl-4090d")
                ok_log_a, log_a = hub.router.dispatch("GET", "/api/plugins/jobs/777/logs", user=ALICE_WRITER)
                self.assertTrue(ok_log_a)
                self.assertEqual(log_a["content"], "epoch=1 loss=0.42")

                ok_log_adm, log_adm = hub.router.dispatch("GET", "/api/plugins/jobs/777/logs", user=ADMIN_USER)
                self.assertTrue(ok_log_adm)
                self.assertEqual(log_adm["content"], "epoch=1 loss=0.42")
            finally:
                ownership_mod.pwd = orig_own_pwd
                jobs_mod.pwd = orig_jobs_pwd
                slurm_mod.pwd = orig_slurm_pwd
                jobs_mod.resolve_local_os_user = orig_jobs_os
                slurm_mod.resolve_local_os_user = orig_slurm_os
                slurm_mod.Path = orig_slurm_path  # type: ignore[assignment]
                hub.close()
                hub_store.close()

    def test_p0_2_strict_pending_helper_and_atomic_only_if_own_pending_cancel(self) -> None:
        # 1. Unit assertions for is_strictly_pending_slurm_job
        # P1 backfill fix: Slurm's default sched/backfill writes a future estimated start timestamp
        # into startTime on PENDING jobs, so strictly-pending MUST depend on canonical job_state only.
        for st in sorted(STRICT_PENDING_SLURM_STATES):
            self.assertTrue(is_strictly_pending_slurm_job({"slurmStates": [st], "state": "queued", "startTime": None}))
            self.assertTrue(is_strictly_pending_slurm_job({"slurmStates": [st], "state": "queued", "startTime": 0}))
            self.assertTrue(is_strictly_pending_slurm_job({"slurmStates": [st], "state": "queued", "startTime": int(time.time()) + 3600}))

        for bad_st in (
            "SUSPENDED",
            "CONFIGURING",
            "RUNNING",
            "STAGE_OUT",
            "SIGNALING",
            "RESIZING",
            "COMPLETING",
            "FAILED",
            "COMPLETED",
            "CANCELLED",
        ):
            self.assertFalse(
                is_strictly_pending_slurm_job({"slurmStates": [bad_st], "state": "queued"}),
                msg=f"Expected {bad_st} to NOT be strictly pending",
            )
        self.assertFalse(is_strictly_pending_slurm_job({"slurmStates": ["PENDING", "COMPLETING"], "state": "queued"}))
        self.assertTrue(is_strictly_pending_slurm_job({"slurmStates": [], "state": "queued"}))
        self.assertFalse(is_strictly_pending_slurm_job({"slurmStates": [], "state": "running"}))

        # Verify MockSlurm pending job 103 has a realistic backfill future startTime and still passes
        # both PATCH /api/plugins/jobs/:id and own-PENDING cancel without confirm=True!
        with tempfile.TemporaryDirectory() as tmp_bf:
            bf_store = HubStore(Path(tmp_bf) / "hub.db")
            bf_hub = _LocalTestHub(hub_store=bf_store)
            try:
                j103 = bf_hub.scheduler.get_job_detail("103")
                self.assertIsNotNone(j103)
                assert j103 is not None
                self.assertIsInstance(j103.get("startTime"), int)
                self.assertGreater(j103["startTime"], 0)
                self.assertTrue(is_strictly_pending_slurm_job(j103))
                ok_upd, upd_bf = bf_hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/103",
                    body={"timeLimit": "02:00:00"},
                    user=ADMIN_USER,
                )
                self.assertTrue(ok_upd, upd_bf)
                self.assertTrue(upd_bf.get("ok"), upd_bf)
                # Switch 103 owner to admin and verify onlyIfOwnPending succeeds despite backfill startTime > 0
                bf_hub.scheduler._jobs["103"]["user"] = "admin"
                bf_hub.store.save_job_meta("103", user="admin", node="node-mixed-a")
                ok_can, can_bf = bf_hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/103/cancel",
                    body={"onlyIfOwnPending": True},
                    user=ADMIN_USER,
                )
                self.assertTrue(ok_can, can_bf)
                self.assertTrue(can_bf.get("ok"), can_bf)
            finally:
                bf_hub.close()
                bf_store.close()

        # 2. MockSlurmSchedulerPlugin + JobsModulePlugin onlyIfOwnPending enforcement
        with tempfile.TemporaryDirectory() as tmp:
            hub_store = HubStore(Path(tmp) / "hub.db")
            # Bind alice -> carol ONLY on an unrelated node (`node-other`) to verify strict node scoping,
            # and bind alice -> alice on zone-a nodes so her own zone-a submission uses `alice`.
            hub_store.upsert_user_node_binding("alice", "node-other", "carol", uid=2099)
            hub_store.upsert_user_node_binding("alice", "node-flagship", "alice")
            hub_store.upsert_user_node_binding("alice", "node-main", "alice")
            hub_store.upsert_user_node_binding("alice", "node-mixed-a", "alice")
            hub = _LocalTestHub(hub_store=hub_store)
            try:
                for zn_node in ("node-flagship", "node-main", "node-mixed-a"):
                    hub.store.upsert_node({"id": zn_node, "slurmNode": zn_node, "provider": "static-ssh", "zone": "zone-a", "partitions": ["zone-a"]})
                hub.store.upsert_node({"id": "node-other", "slurmNode": "node-other", "provider": "static-ssh", "zone": "zone-other", "partitions": ["zone-other"]})
                # 2a. Admin calling onlyIfOwnPending=True on carol's pending job 103 -> 409 CONFIRMATION_REQUIRED
                with self.assertRaises(RouteError) as adm_err:
                    hub.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/103/cancel",
                        body={"onlyIfOwnPending": True},
                        user=ADMIN_USER,
                    )
                self.assertEqual(adm_err.exception.status, 409)
                self.assertEqual(adm_err.exception.code, "CONFIRMATION_REQUIRED")

                # 2b. Even if stale job_meta claims user="admin", live Slurm says user="carol" -> 409!
                hub.store.save_job_meta("103", user="admin", node="node-mixed-a")
                with self.assertRaises(RouteError) as stale_err:
                    hub.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/103/cancel",
                        body={"onlyIfOwnPending": True},
                        user=ADMIN_USER,
                    )
                self.assertEqual(stale_err.exception.status, 409)
                self.assertEqual(stale_err.exception.code, "CONFIRMATION_REQUIRED")

                # 2c. Alice calling onlyIfOwnPending=True on her RUNNING job 101 -> 409 CONFIRMATION_REQUIRED
                hub.store.save_job_meta("101", user="alice", node="node-main")
                with self.assertRaises(RouteError) as run_err:
                    hub.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/101/cancel",
                        body={"onlyIfOwnPending": True},
                        user=ALICE_WRITER,
                    )
                self.assertEqual(run_err.exception.status, 409)
                self.assertEqual(run_err.exception.code, "CONFIRMATION_REQUIRED")

                # 2d. Unrelated node binding (`node-other -> carol`) does NOT let alice own carol's job on `node-mixed-a`
                hub.store.save_job_meta("103", user="carol", node="node-mixed-a")
                with self.assertRaises(RouteError) as scope_err:
                    hub.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/103/cancel",
                        body={"onlyIfOwnPending": True},
                        user=ALICE_WRITER,
                    )
                self.assertEqual(scope_err.exception.status, 409)
                self.assertEqual(scope_err.exception.code, "CONFIRMATION_REQUIRED")

                # 2e. Create Alice's own strictly PENDING job in zone-a (requesting 8x rtx5090 so MockSlurm queues it)
                _, sub_a = hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={"name": "alice-q", "command": "python q.py", "partition": "zone-a", "gpu_type": "rtx5090", "gpu_count": 8},
                    user=ALICE_WRITER,
                )
                alice_qid = sub_a["jobId"]

                # Mutate state to SUSPENDED -> must reject with 409 CONFIRMATION_REQUIRED!
                hub.scheduler._jobs[alice_qid]["slurmStates"] = ["SUSPENDED"]
                with self.assertRaises(RouteError) as susp_err:
                    hub.router.dispatch(
                        "POST",
                        f"/api/plugins/jobs/{alice_qid}/cancel",
                        body={"onlyIfOwnPending": True},
                        user=ALICE_WRITER,
                    )
                self.assertEqual(susp_err.exception.status, 409)
                self.assertEqual(susp_err.exception.code, "CONFIRMATION_REQUIRED")

                # Restore to strictly PENDING -> succeeds!
                hub.scheduler._jobs[alice_qid]["slurmStates"] = ["PENDING"]
                ok_c, res_c = hub.router.dispatch(
                    "POST",
                    f"/api/plugins/jobs/{alice_qid}/cancel",
                    body={"onlyIfOwnPending": True},
                    user=ALICE_WRITER,
                )
                self.assertTrue(ok_c)
                self.assertEqual(res_c["state"], "cancelled")

                # 2f. submitAsUser=False + auth enforced requires job_meta.user to exist!
                _, sub_nometa = hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={"name": "alice-q2", "command": "python q2.py", "partition": "zone-a", "gpu_type": "rtx5090", "gpu_count": 8},
                    user=ALICE_WRITER,
                )
                qid2 = sub_nometa["jobId"]
                hub.store._conn.execute("DELETE FROM job_meta WHERE job_id = ?", (qid2,))
                hub.store._conn.commit()
                with self.assertRaises(RouteError) as nometa_err:
                    hub.router.dispatch(
                        "POST",
                        f"/api/plugins/jobs/{qid2}/cancel",
                        body={"onlyIfOwnPending": True},
                        user=ALICE_WRITER,
                    )
                self.assertEqual(nometa_err.exception.status, 409)
                self.assertEqual(nometa_err.exception.code, "CONFIRMATION_REQUIRED")

                # 2g. strategy=="none" (local-admin): NEVER cancels carol's job 103, DOES cancel local OS user's pending job
                no_auth_caller = AuthContext(user_id="local-admin", name="Local", role="admin", strategy="none")
                with self.assertRaises(RouteError) as none_bob_err:
                    hub.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/103/cancel",
                        body={"onlyIfOwnPending": True},
                        user=no_auth_caller,
                    )
                self.assertEqual(none_bob_err.exception.status, 409)
                self.assertEqual(none_bob_err.exception.code, "CONFIRMATION_REQUIRED")

                # Stale meta="local-admin" with live="bob" -> still 409!
                hub.store.save_job_meta("103", user="local-admin")
                hub.scheduler._jobs["103"]["user"] = "bob"
                with self.assertRaises(RouteError) as none_stale_err:
                    hub.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/103/cancel",
                        body={"onlyIfOwnPending": True},
                        user=no_auth_caller,
                    )
                self.assertEqual(none_stale_err.exception.status, 409)
                self.assertEqual(none_stale_err.exception.code, "CONFIRMATION_REQUIRED")

                # Local OS user's own pending job (no meta_user) -> succeeds!
                _, sub_loc = hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/submit",
                    body={"name": "local-q", "command": "python l.py", "gpu_type": "rtx5090", "gpu_count": 8},
                    user=no_auth_caller,
                )
                loc_qid = sub_loc["jobId"]
                self.assertEqual(hub.scheduler._jobs[loc_qid]["user"], resolve_local_os_user() or "researcher")
                ok_loc, res_loc = hub.router.dispatch(
                    "POST",
                    f"/api/plugins/jobs/{loc_qid}/cancel",
                    body={"onlyIfOwnPending": True},
                    user=no_auth_caller,
                )
                self.assertTrue(ok_loc)
                self.assertEqual(res_loc["state"], "cancelled")
            finally:
                hub.close()
                hub_store.close()

        # 3. Real SlurmSchedulerPlugin.cancel_job(..., only_if_pending=True) runs `scancel --state=PENDING`
        #    and detects mid-flight flip to RUNNING -> JobNotPendingError -> 409 CONFIRMATION_REQUIRED
        scancel_calls: list[list[str]] = []
        state_holder = {"after_state": "RUNNING", "rc": 0}

        def _race_runner(argv: list[str], extra_env=None):
            del extra_env
            scancel_calls.append(list(argv))
            if "scancel" in argv:
                return subprocess.CompletedProcess(argv, state_holder["rc"], stdout="", stderr="not pending" if state_holder["rc"] else "")
            if "squeue" in argv:
                # First squeue call (pre-check) reports PENDING; post-scancel check reports RUNNING!
                scancel_seen = any("scancel" in c for c in scancel_calls)
                st = state_holder["after_state"] if scancel_seen else "PENDING"
                payload = {
                    "jobs": [
                        {
                            "job_id": 888,
                            "name": "racy",
                            "user_name": "alice",
                            "job_state": [st],
                            "start_time": {"set": True, "infinite": False, "number": 1700000050 if st == "RUNNING" else 0},
                        }
                    ]
                }
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(runner=_race_runner, log_dir=tmp, submit_as_user=False)
            hub = _LocalTestHub(scheduler=sched)
            try:
                hub.store.save_job_meta("888", user="alice")
                with self.assertRaises(RouteError) as race_err:
                    hub.router.dispatch(
                        "POST",
                        "/api/plugins/jobs/888/cancel",
                        body={"onlyIfOwnPending": True},
                        user=ALICE_WRITER,
                    )
                self.assertEqual(race_err.exception.status, 409)
                self.assertEqual(race_err.exception.code, "CONFIRMATION_REQUIRED")
                sc_cmds = [c for c in scancel_calls if "scancel" in c]
                self.assertEqual(sc_cmds[-1], ["scancel", "--state=PENDING", "888"])

                # Non-zero exit from scancel --state=PENDING also raises JobNotPendingError
                state_holder["rc"] = 1
                with self.assertRaises(JobNotPendingError):
                    sched.cancel_job("888", only_if_pending=True)
            finally:
                hub.close()

    def test_p0_3_wait_broker_single_flight_budget_stop_event_and_batch_sacct(self) -> None:
        # 1. Batch get_sacct_jobs on real SlurmSchedulerPlugin sends ONE `sacct -a -X -j 10,20 --json`
        sacct_calls: list[list[str]] = []

        def _sacct_runner(argv: list[str], extra_env=None):
            del extra_env
            sacct_calls.append(list(argv))
            if "sacct" in argv:
                payload = {
                    "jobs": [
                        {"job_id": 10, "name": "j10", "user": "alice", "state": {"current": ["COMPLETED"]}, "exit_code": {"return_code": {"set": True, "number": 0}}},
                        {"job_id": 20, "name": "j20", "user": "bob", "state": {"current": ["FAILED"]}, "exit_code": {"return_code": {"set": True, "number": 1}}},
                    ]
                }
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"jobs": []}), stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            real_sched = SlurmSchedulerPlugin(runner=_sacct_runner, log_dir=tmp)
            batch = real_sched.get_sacct_jobs(["10", "20", "10"])
            self.assertEqual(sorted(batch.keys()), ["10", "20"])
            self.assertEqual(batch["10"]["state"], "completed")
            self.assertEqual(batch["20"]["state"], "failed")
            self.assertEqual(len(sacct_calls), 1)
            self.assertEqual(sacct_calls[0], ["sacct", "-a", "-X", "-j", "10,20", "--json"])

        # 2. Single-flight shared list_jobs() + batch sacct ownership (no 403 on completed sacct job, 0 get_job_detail!)
        class _CountingMockScheduler(MockSlurmSchedulerPlugin):
            def __init__(self) -> None:
                super().__init__()
                self.list_jobs_calls = 0
                self.get_job_detail_calls = 0
                self.get_sacct_jobs_calls = 0
                self.job_history_calls = 0

            def list_jobs(self) -> list[dict[str, Any]]:
                self.list_jobs_calls += 1
                time.sleep(0.05)
                return super().list_jobs()

            def get_job_detail(self, job_id: str) -> dict[str, Any] | None:
                self.get_job_detail_calls += 1
                return super().get_job_detail(job_id)

            def get_sacct_jobs(self, job_ids) -> dict[str, dict[str, Any]]:
                self.get_sacct_jobs_calls += 1
                return super().get_sacct_jobs(job_ids)

            def job_history(self, limit: int = 50) -> list[dict[str, Any]]:
                self.job_history_calls += 1
                return super().job_history(limit=limit)

        sched = _CountingMockScheduler()
        hub = _LocalTestHub(scheduler=sched)
        try:
            # 16 concurrent threads hit poll_jobs_wait_once simultaneously -> only 1 sched.list_jobs()!
            barrier = threading.Barrier(16)
            results: list[tuple[bool, int]] = []
            res_lock = threading.Lock()

            def _worker() -> None:
                barrier.wait(timeout=3.0)
                sat, amap = poll_jobs_wait_once(hub, sched, job_ids=["101"], mode="any", completed_map={})
                with res_lock:
                    results.append((sat, len(amap)))

            threads = [threading.Thread(target=_worker) for _ in range(16)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

            self.assertEqual(len(results), 16)
            self.assertEqual(sched.list_jobs_calls, 1)

            # Concurrency budget: per-user max=8 (9th -> 429), global max=32 (33rd -> 429)
            for _ in range(8):
                acquire_waiter_slot(hub, "alice")
            with self.assertRaises(RouteError) as user_lim:
                acquire_waiter_slot(hub, "alice")
            self.assertEqual(user_lim.exception.status, 429)
            self.assertEqual(user_lim.exception.code, "TOO_MANY_REQUESTS")

            # Fill up to global max=32 across 4 users (8 each)
            for uname in ("bob", "carol", "dave"):
                for _ in range(8):
                    acquire_waiter_slot(hub, uname)
            with self.assertRaises(RouteError) as glob_lim:
                acquire_waiter_slot(hub, "erin")
            self.assertEqual(glob_lim.exception.status, 429)
            self.assertEqual(glob_lim.exception.code, "TOO_MANY_REQUESTS")

            for uname in ("alice", "bob", "carol", "dave"):
                for _ in range(8):
                    release_waiter_slot(hub, uname)

            # Non-admin alice waits on ALREADY-COMPLETED sacct-only job 100 (no job_meta row!) -> 200 OK!
            # AND zero get_job_detail (scontrol) calls, zero job_history(limit=200) calls!
            sched.get_job_detail_calls = 0
            sched.get_sacct_jobs_calls = 0
            sched.job_history_calls = 0
            ok_done, res_done = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/wait",
                body={"jobIds": ["100"], "mode": "all", "timeoutSeconds": 5, "pollIntervalSeconds": 0.5},
                user=ALICE_WRITER,
            )
            self.assertTrue(ok_done)
            self.assertFalse(res_done["timedOut"])
            self.assertEqual(res_done["completed"][0]["jobId"], "100")
            self.assertEqual(res_done["completed"][0]["state"], "completed")
            self.assertEqual(sched.get_job_detail_calls, 0)
            self.assertEqual(sched.job_history_calls, 0)
            self.assertGreaterEqual(sched.get_sacct_jobs_calls, 1)

            # Bob cannot wait on alice's completed sacct job 100 -> 403!
            with self.assertRaises(RouteError) as bob_sacct_err:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/wait",
                    body={"jobIds": ["100"], "mode": "all", "timeoutSeconds": 5},
                    user=BOB_WRITER,
                )
            self.assertEqual(bob_sacct_err.exception.status, 403)

            # Shutdown stop_event unblocks an in-flight 60s wait promptly (< 0.5s)!
            out_box: list[dict[str, Any]] = []

            def _wait_thread() -> None:
                _, resp = hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/wait",
                    body={"jobIds": ["101"], "mode": "all", "timeoutSeconds": 60, "pollIntervalSeconds": 5.0},
                    user=ADMIN_USER,
                )
                out_box.append(resp)

            t0 = time.monotonic()
            wt = threading.Thread(target=_wait_thread, daemon=True)
            wt.start()
            time.sleep(0.15)
            hub.jobs_plugin.stop()
            wt.join(timeout=2.0)
            elapsed = time.monotonic() - t0
            self.assertFalse(wt.is_alive())
            self.assertLess(elapsed, 1.5)
            self.assertTrue(out_box[0]["timedOut"])
        finally:
            hub.close()

    def test_p1_2_patch_baseline_exclusions_collision_reserved_cur_nl_and_admin_exec(self) -> None:
        hub = _LocalTestHub()
        try:
            # 1. Preserve existing excludedNodes when excludeNodes is NOT provided on PATCH
            hub.scheduler._jobs["103"]["requiredNodes"] = ""
            hub.scheduler._jobs["103"]["excludedNodes"] = "node-mixed-a"
            hub.router.dispatch(
                "PUT",
                "/api/plugins/jobs/reservations/node-flagship",
                body={"project": "proj-alpha"},
                user=ADMIN_USER,
            )
            ok_p, res_p = hub.router.dispatch(
                "PATCH",
                "/api/plugins/jobs/103",
                body={"partition": "zone-a"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_p)
            # Both existing exclusion `node-mixed-a` AND reserved `node-flagship` must be kept!
            self.assertEqual(sorted(res_p["updated"]["excludeNodes"]), ["node-flagship", "node-mixed-a"])
            self.assertEqual(
                sorted(hub.scheduler.get_job_detail("103")["excludedNodes"].split(",")),
                ["node-flagship", "node-mixed-a"],
            )

            # 2. Switching explicitly to nodelist=["node-mixed-a"] without explicit excludeNodes strips
            #    node-mixed-a out of cur_ex so ReqNodeList & ExcNodeList NEVER collide!
            ok_sw, res_sw = hub.router.dispatch(
                "PATCH",
                "/api/plugins/jobs/103",
                body={"nodelist": ["node-mixed-a"]},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_sw)
            self.assertEqual(res_sw["updated"]["nodelist"], ["node-mixed-a"])
            self.assertEqual(res_sw["updated"]["excludeNodes"], ["node-flagship"])
            self.assertEqual(hub.scheduler.get_job_detail("103")["requiredNodes"], "node-mixed-a")
            self.assertEqual(hub.scheduler.get_job_detail("103")["excludedNodes"], "node-flagship")

            # 3. When nodelist is NOT cleared and cur_nl (`node-mixed-a`) becomes reserved, PATCH returns
            #    409 NODE_RESERVED_FOR_PROJECT instead of silently inserting cur_nl into ExcNodeList!
            hub.router.dispatch(
                "PUT",
                "/api/plugins/jobs/reservations/node-mixed-a",
                body={"project": "proj-other"},
                user=ADMIN_USER,
            )
            with self.assertRaises(RouteError) as cur_res_err:
                hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/103",
                    body={"partition": "zone-a"},
                    user=ADMIN_USER,
                )
            self.assertEqual(cur_res_err.exception.status, 409)
            self.assertEqual(cur_res_err.exception.code, "NODE_RESERVED_FOR_PROJECT")

            # 4. SUSPENDED job is NOT strictly pending -> 409 JOB_NOT_PENDING on placement PATCH
            hub.scheduler._jobs["103"]["slurmStates"] = ["SUSPENDED"]
            with self.assertRaises(RouteError) as susp_patch_err:
                hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/103",
                    body={"nodelist": ["node-main"]},
                    user=ADMIN_USER,
                )
            self.assertEqual(susp_patch_err.exception.status, 409)
            self.assertEqual(susp_patch_err.exception.code, "JOB_NOT_PENDING")
        finally:
            hub.close()

        # 5. Admin PATCH on real SlurmSchedulerPlugin(submit_as_user=True) runs scontrol WITHOUT sudo -u alice!
        scontrol_calls: list[list[str]] = []

        def _admin_update_runner(argv: list[str], extra_env=None):
            del extra_env
            scontrol_calls.append(list(argv))
            if "squeue" in argv:
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=json.dumps(
                        {
                            "jobs": [
                                {
                                    "job_id": 501,
                                    "name": "run-alice",
                                    "user_name": "alice",
                                    "user_id": 2101,
                                    "job_state": ["RUNNING"],
                                    "partition": "zone-a",
                                }
                            ]
                        }
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            sched = SlurmSchedulerPlugin(
                runner=_admin_update_runner,
                log_dir=tmp,
                submit_as_user=True,
                sudo_bin="/usr/bin/sudo",
            )
            hub = _LocalTestHub(scheduler=sched)
            try:
                ok_tl, tl_res = hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/501",
                    body={"timeLimit": "08:00:00"},
                    user=ADMIN_USER,
                )
                self.assertTrue(ok_tl)
                self.assertEqual(tl_res["updated"]["timeLimit"], "08:00:00")
                upd_cmds = [c for c in scontrol_calls if "update" in c]
                self.assertEqual(upd_cmds[-1], ["scontrol", "update", "JobId=501", "TimeLimit=08:00:00"])
            finally:
                hub.close()

    def test_p1_4_gpu_metrics_freshness_unmanaged_card_pmon_authority_and_multinode(self) -> None:
        hub = _LocalTestHub()
        try:
            now_ms = int(time.time() * 1000)
            now_sec = now_ms // 1000
            hub.store.upsert_node(
                {
                    "id": "node-map",
                    "provider": "static-ssh",
                    "slurmNode": "node-map",
                    "zone": "zone-a",
                    "physicalToSlurmIndex": {1: 0, 2: 1},
                    "excludedGpus": [3],
                }
            )
            hub.store.upsert_node(
                {
                    "id": "node-b",
                    "provider": "static-ssh",
                    "slurmNode": "node-b",
                    "zone": "zone-a",
                }
            )
            # Push telemetry on node-map:
            # - phys 0 is UNMANAGED (`slurmIndex: None`) with high util
            # - phys 1 is Slurm GPU 0 with pmonAvailable=True, pmonSmPct=None (idle), device util=99
            # - phys 2 is Slurm GPU 1 with pmonAvailable=True, pmonSmPct=75.0
            # - phys 3 is excluded
            hub.store.update_processes(
                "node-map",
                [{"gpuUuid": "GPU-P2", "pid": 4002, "name": "train", "user": "alice", "usedMiB": 15000, "smPct": 75.0, "memPct": 40.0}],
                now_ms=now_ms,
                pmon_available=True,
            )
            hub.store.update_gpus(
                "node-map",
                [
                    {"index": 0, "uuid": "GPU-P0", "name": "RTX 4090", "util": 95, "memUsedMiB": 22000, "memTotalMiB": 24576, "powerW": 400.0, "pmonAvailable": True},
                    {"index": 1, "uuid": "GPU-P1", "name": "RTX 4090", "util": 99, "memUsedMiB": 10000, "memTotalMiB": 24576, "powerW": 210.0, "pmonAvailable": True},
                    {"index": 2, "uuid": "GPU-P2", "name": "RTX 4090", "util": 77, "memUsedMiB": 15000, "memTotalMiB": 24576, "powerW": 310.0, "pmonAvailable": True},
                    {"index": 3, "uuid": "GPU-P3", "name": "RTX 4090", "util": 50, "memUsedMiB": 5000, "memTotalMiB": 24576, "powerW": 100.0, "pmonAvailable": True},
                ],
                now_ms=now_ms,
            )
            hub.store.update_slurm_node_state("node-map", gpus_total=2)

            hub.store.update_gpus(
                "node-b",
                [{"index": 0, "uuid": "GPU-B0", "name": "RTX 4090", "util": 60, "memUsedMiB": 12000, "memTotalMiB": 24576, "powerW": 250.0, "pmonAvailable": False}],
                now_ms=now_ms,
            )

            # Verify get_node_runtime_map exposes new metadata fields
            rt_map = hub.store.get_node_runtime_map(now_ms=now_ms)
            nm_rt = rt_map["node-map"]
            self.assertEqual(nm_rt["gpuUpdatedAt"], now_ms)
            self.assertEqual(nm_rt["excludedGpus"], [3])
            self.assertTrue(nm_rt["hasExplicitMapping"])
            self.assertEqual(nm_rt["slurmGpusTotal"], 2)

            # Force pmonSmPct=None explicitly on phys 1 to test pmon authority (must -> 0.0, NOT utilPct=99!)
            for g in nm_rt["gpus"]:
                if g["index"] == 1:
                    g["pmonSmPct"] = None
                    g["pmonAvailable"] = True

            # Multi-node running job allocated Slurm GPU 0 on node-map (phys 1, NOT unmanaged phys 0!) and GPU 0 on node-b
            multi_job = {
                "jobId": "901",
                "state": "running",
                "startTime": now_sec - 60,
                "nodeList": ["node-map", "node-b"],
                "batchHost": "node-map",
                "allocatedGpuIndicesByNode": {"node-map": [0], "node-b": [0]},
            }
            metrics, avg_sm, sum_pw, sum_mem = _extract_job_gpu_metrics(multi_job, rt_map, now_ms=now_ms)
            self.assertEqual(len(metrics), 2)
            by_node = {m["node"]: m for m in metrics}
            self.assertEqual(set(by_node.keys()), {"node-map", "node-b"})
            # node-map matched phys 1 (slurmIndex=0), NEVER unmanaged phys 0!
            self.assertEqual(by_node["node-map"]["physicalIndex"], 1)
            self.assertEqual(by_node["node-map"]["index"], 0)
            # pmonAvailable=True with pmonSmPct=None -> 0.0 (never device util 99.0!)
            self.assertEqual(by_node["node-map"]["smPct"], 0.0)
            # node-b has pmonAvailable=False -> falls back to utilPct=60.0
            self.assertEqual(by_node["node-b"]["utilPct"], 60.0)
            self.assertEqual(avg_sm, 30.0)
            self.assertEqual(sum_pw, 460.0)
            self.assertEqual(sum_mem, 22000.0)

            # Freshness: stale (>120s old), gpuUpdatedAt==0, and pre-job (gpuUpdatedAt < startTime) are skipped!
            stale_metrics, stale_sm, _, _ = _extract_job_gpu_metrics(multi_job, rt_map, now_ms=now_ms + 125_000)
            self.assertEqual(stale_metrics, [])
            self.assertIsNone(stale_sm)

            future_job = {**multi_job, "startTime": now_sec + 30}
            prejob_metrics, prejob_sm, _, _ = _extract_job_gpu_metrics(future_job, rt_map, now_ms=now_ms)
            self.assertEqual(prejob_metrics, [])
            self.assertIsNone(prejob_sm)

            zero_ts_map = {"node-b": {**rt_map["node-b"], "gpuUpdatedAt": 0}}
            zero_metrics, _, _, _ = _extract_job_gpu_metrics(multi_job, zero_ts_map, now_ms=now_ms)
            self.assertEqual(zero_metrics, [])
        finally:
            hub.close()

    def test_p1_5_env_probe_cache_weakref_neg_ttl_skips_parallel_and_p2_1_reservations_and_stage_urls(self) -> None:
        # 1. Negative TTL caching, skip unavailable & windows nodes, parallel probing, WeakKeyDictionary GC
        probe_attempts: list[str] = []
        probe_lock = threading.Lock()
        parallel_barrier = threading.Barrier(2)
        parallel_overlapped = {"ok": False}

        def _probe_handler(target: Mapping[str, Any], cmd: str, timeout_s: float) -> dict[str, Any]:
            del cmd, timeout_s
            alias = str(target.get("alias") or "")
            with probe_lock:
                probe_attempts.append(alias)
            if alias in ("node-flagship", "node-main"):
                try:
                    parallel_barrier.wait(timeout=2.0)
                    parallel_overlapped["ok"] = True
                except threading.BrokenBarrierError:
                    pass
                if alias == "node-main":
                    return {"ok": False, "returncode": 255, "stdout": "", "stderr": "ssh timeout"}
                return {"ok": True, "returncode": 0, "stdout": "PY:/opt/venv/bin/python\n", "stderr": ""}
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}

        ssh_runner = _RecordingSshRunner(handler=_probe_handler)
        hub = _LocalTestHub(
            inline_overrides={
                "plugins": {
                    "modules": {
                        "jobs": {
                            "stageBaseUrl": "https://hub.lan.example:8765",
                        },
                        "cloud": {
                            "slurmCloud": {
                                "enabled": True,
                                "hubStageForwardPort": 19765,
                            }
                        },
                    }
                }
            },
            ssh_runner=ssh_runner,
        )
        try:
            # Mark node-mixed-a as DOWN (unavailable) and add a Windows node
            hub.scheduler._nodes["node-mixed-a"]["state"] = ["DOWN"]
            hub.scheduler._nodes["node-win"] = {
                **hub.scheduler._nodes["node-main"],
                "name": "node-win",
                "hostname": "win-host",
                "state": ["IDLE"],
            }
            # Put cloud-autodl-4090d in a non-cloud partition `zone-mixed` so ONLY `candidate_nodes`
            # triggers cloud stage URL detection in `_resolve_stage_candidate_urls`!
            hub.scheduler._nodes["cloud-autodl-4090d"] = {
                **hub.scheduler._nodes["node-main"],
                "name": "cloud-autodl-4090d",
                "hostname": "cloud-autodl-4090d",
                "partitions": ["zone-mixed"],
                "state": ["IDLE"],
            }
            for nid, extra in (
                ("node-flagship", {"ssh": {"alias": "node-flagship"}}),
                ("node-main", {"ssh": {"alias": "node-main"}}),
                ("node-mixed-a", {"ssh": {"alias": "node-mixed-a"}}),
                ("node-win", {"ssh": {"alias": "node-win"}, "os": "windows"}),
                ("cloud-autodl-4090d", {"provider": "autodl", "zone": "zone-mixed"}),
            ):
                hub.store.upsert_node({"id": nid, "provider": extra.get("provider", "static-ssh"), "slurmNode": nid, "zone": extra.get("zone", "zone-a"), **extra})

            ok_c, cap_res = hub.router.dispatch(
                "GET",
                "/api/plugins/jobs/capabilities",
                query={"includeEnv": "1"},
                user=VIEWER_USER,
            )
            self.assertTrue(ok_c)
            # Both node-flagship and node-main ran concurrently via ThreadPoolExecutor!
            self.assertTrue(parallel_overlapped["ok"])
            # DOWN node-mixed-a and Windows node-win were NEVER probed!
            self.assertNotIn("node-mixed-a", probe_attempts)
            self.assertNotIn("node-win", probe_attempts)
            self.assertEqual(sorted(probe_attempts), ["node-flagship", "node-main"])

            # Second ?includeEnv=1 call hits BOTH positive cache (node-flagship) AND negative cache (node-main)!
            prev_count = len(probe_attempts)
            hub.router.dispatch(
                "GET",
                "/api/plugins/jobs/capabilities",
                query={"includeEnv": "1"},
                user=VIEWER_USER,
            )
            self.assertEqual(len(probe_attempts), prev_count)

            # 2. P2-1: PUT reservation on unknown node -> 404 NODE_NOT_FOUND; DELETE stays idempotent
            with self.assertRaises(RouteError) as unknown_res_err:
                hub.router.dispatch(
                    "PUT",
                    "/api/plugins/jobs/reservations/no-such-slurm-node",
                    body={"project": "proj-alpha"},
                    user=ALICE_WRITER,
                )
            self.assertEqual(unknown_res_err.exception.status, 404)
            self.assertEqual(unknown_res_err.exception.code, "NODE_NOT_FOUND")

            ok_del, del_res = hub.router.dispatch(
                "DELETE",
                "/api/plugins/jobs/reservations/no-such-slurm-node",
                user=ALICE_WRITER,
            )
            self.assertTrue(ok_del)
            self.assertFalse(del_res["released"])

            # 3. P2-1: submit_job passes candidate_nodes into _resolve_stage_candidate_urls
            #    so cloud candidate node without explicit nodelist/partition still selects cloudStageBaseUrl!
            captured_spec: list[SubmitJobSpec] = []
            orig_submit = hub.scheduler.submit_job

            def _capture_submit(spec: SubmitJobSpec, **kwargs):
                captured_spec.append(spec)
                return orig_submit(spec)

            hub.scheduler.submit_job = _capture_submit  # type: ignore[assignment]
            ok_st, _ = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/submit",
                body={
                    "name": "cloud-cand-stage",
                    "command": "python run.py",
                    "candidateNodes": ["cloud-autodl-4090d"],
                    "inlineFiles": [{"path": "run.py", "content": "print(1)\n"}],
                },
                user=ALICE_WRITER,
            )
            self.assertTrue(ok_st)
            self.assertEqual(len(captured_spec), 1)
            urls = captured_spec[0].effective_env().get("REXP_STAGE_URLS", "")
            self.assertTrue(urls.startswith("http://127.0.0.1:19765"), msg=f"Unexpected stage URLs: {urls!r}")
        finally:
            store_ref = hub.store
            self.assertIn(store_ref, _ENV_PROBE_CACHE)
            hub.close()
            del store_ref
            del hub
            gc.collect()

    def test_p2_2_async_single_flight_and_p2_4_patch_preserves_current_partition(self) -> None:
        import asyncio
        from rexp.hub.plugins.modules.jobs import JobWaitBroker

        # 1. P2-2: 32 concurrent async waiters trigger exactly ONE slow sched.list_jobs() call
        calls = 0

        class _SlowSched:
            def list_jobs(self):
                nonlocal calls
                calls += 1
                time.sleep(0.15)
                return [{"jobId": "701", "state": "running", "slurmStates": ["RUNNING"]}]

        broker = JobWaitBroker(cache_ttl_s=0.5)
        sched = _SlowSched()

        async def _run_burst():
            return await asyncio.gather(*(broker.list_active_jobs_async(sched) for _ in range(32)))

        results = asyncio.run(_run_burst())
        self.assertEqual(calls, 1, f"Expected single-flight 1 call for 32 async waiters, got {calls}")
        self.assertEqual(len(results), 32)
        self.assertTrue(all("701" in r for r in results))

        # 2. P2-4: PATCH candidateNodes without partition preserves job's current non-default partition
        with tempfile.TemporaryDirectory() as tmp:
            store = HubStore(Path(tmp) / "hub.db")
            hub = _LocalTestHub(hub_store=store)
            try:
                # Add dual-partition nodes belonging to both default zone-a* and non-default zone-gpu
                for n_name in ("node-flagship", "node-main"):
                    if n_name in hub.scheduler._nodes:
                        hub.scheduler._nodes[n_name]["partitions"] = ["zone-a*", "zone-gpu"]
                hub.scheduler._jobs["103"]["partition"] = "zone-gpu"
                hub.scheduler._jobs["103"]["requiredNodes"] = "node-flagship"
                ok_p, res_p = hub.router.dispatch(
                    "PATCH",
                    "/api/plugins/jobs/103",
                    body={"candidateNodes": ["node-flagship", "node-main"]},
                    user=ADMIN_USER,
                )
                self.assertTrue(ok_p, res_p)
                self.assertEqual(hub.scheduler._jobs["103"]["partition"], "zone-gpu")
            finally:
                hub.close()
                store.close()

    def test_r4_p1_log_owner_isolation_no_remote_fallback_pending_no_local_and_leader_cancel(self) -> None:
        import asyncio
        import os
        from rexp.hub.kernel.contracts import read_local_log_tail
        from rexp.hub.plugins.modules.jobs import JobWaitBroker

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            log_dir = root / "shared_logs"
            log_dir.mkdir(parents=True)
            secret_file = log_dir / "rexp-slurm-9901.out"
            secret_file.write_text("HUB_SERVICE_ACCOUNT_SECRET\n", encoding="utf-8")

            store = HubStore(root / "hub.db")
            store.upsert_user_node_binding("alice", "remote-r4", "alice_exec", uid=2199)
            store.upsert_user_node_binding("alice", "localhost", "alice_exec", uid=2199)

            class _RealLogPathSlurm:
                def __init__(self, inner: MockSlurmSchedulerPlugin) -> None:
                    self._inner = inner
                    self.extra_log_roots: list[str] = []
                    self.submit_as_user: bool = True

                def __getattr__(self, name: str) -> Any:
                    if name == "read_job_logs":
                        raise AttributeError(name)
                    return getattr(self._inner, name)

            real_sched = _RealLogPathSlurm(MockSlurmSchedulerPlugin())
            real_sched.extra_log_roots = [log_dir.as_posix()]
            hub = _LocalTestHub(scheduler=real_sched, hub_store=store)
            try:
                # 1. Remote SSH returning rc=43 MUST raise 403 FORBIDDEN_LOG_PATH and NEVER fall back to Hub local file!
                hub.store.upsert_node({
                    "id": "remote-r4",
                    "slurmNode": "remote-r4",
                    "provider": "static-ssh",
                    "zone": "zone-a",
                    "ssh": {"host": "198.51.100.77", "user": "hubsvc", "port": 22},
                })
                remote_path = secret_file.as_posix() if os.name != "nt" else "/scratch/rexp-slurm-9901.out"
                hub.store.save_job_meta("9901", user="alice_exec", node="remote-r4", stdout=remote_path)
                hub.ssh_runner = type("_DenySsh", (), {
                    "exec": lambda self, ssh, cmd, timeout_s=10.0: {
                        "ok": False,
                        "returncode": 43,
                        "stdout": "",
                        "stderr": "REXP_LOG_UNREADABLE\n",
                    }
                })()
                with self.assertRaises(RouteError) as err_rem:
                    hub.router.dispatch("GET", "/api/plugins/jobs/9901/logs", user=ALICE_WRITER)
                self.assertEqual(err_rem.exception.status, 403)
                self.assertEqual(err_rem.exception.code, "FORBIDDEN_LOG_PATH")

                # 2. Unplaced PENDING job with node=None MUST NOT read Hub local disk!
                hub.scheduler._jobs["9902"] = {
                    **dict(hub.scheduler._jobs["103"]),
                    "jobId": "9902",
                    "user": "alice_exec",
                    "userId": 2199,
                    "state": "queued",
                    "slurmStates": ["PENDING"],
                    "batchHost": None,
                    "nodeList": [],
                    "nodes": "",
                    "stdout": secret_file.as_posix(),
                }
                hub.store.save_job_meta("9902", user="alice_exec", node=None, stdout=secret_file.as_posix())
                ok_pend, body_pend = hub.router.dispatch("GET", "/api/plugins/jobs/9902/logs", user=ALICE_WRITER)
                self.assertTrue(ok_pend)
                self.assertEqual(body_pend["content"], "")
                self.assertIn("not been assigned", body_pend.get("warning") or "")

                # 3. Local Hub node fd-level st_uid enforcement on POSIX: file owned by Hub UID != job UID -> 403!
                if hasattr(os, "geteuid"):
                    wrong_uid = max(1000, os.geteuid() + 9999)
                    with self.assertRaises(PermissionError):
                        read_local_log_tail(secret_file.as_posix(), 10, expected_uids={wrong_uid})
                    hub.scheduler._jobs["9903"] = {
                        **dict(hub.scheduler._jobs["101"]),
                        "jobId": "9903",
                        "user": "alice_exec",
                        "userId": wrong_uid,
                        "batchHost": "localhost",
                        "nodeList": ["localhost"],
                        "nodes": "localhost",
                        "stdout": secret_file.as_posix(),
                    }
                    store.upsert_user_node_binding("alice", "localhost", "alice_exec", uid=wrong_uid)
                    hub.store.save_job_meta("9903", user="alice_exec", node="localhost", stdout=secret_file.as_posix())
                    with self.assertRaises(RouteError) as err_loc:
                        hub.router.dispatch("GET", "/api/plugins/jobs/9903/logs", user=ALICE_WRITER)
                    self.assertEqual(err_loc.exception.status, 403)
                    self.assertEqual(err_loc.exception.code, "FORBIDDEN_LOG_PATH")
            finally:
                hub.close()
                store.close()

        # 4. P2-3: Cancelling the async single-flight leader hands off cleanly to followers (0 errors!)
        call_num = 0

        class _CancellableSched:
            def list_jobs(self):
                nonlocal call_num
                call_num += 1
                time.sleep(0.18 if call_num == 1 else 0.02)
                return [{"jobId": "801", "state": "running", "slurmStates": ["RUNNING"]}]

        broker = JobWaitBroker(cache_ttl_s=0.5)
        sched = _CancellableSched()

        async def _run_cancel_handoff():
            leader = asyncio.create_task(broker.list_active_jobs_async(sched))
            await asyncio.sleep(0.03)
            followers = [asyncio.create_task(broker.list_active_jobs_async(sched)) for _ in range(3)]
            await asyncio.sleep(0.02)
            leader.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await leader
            return await asyncio.gather(*followers)

        f_results = asyncio.run(_run_cancel_handoff())
        self.assertEqual(len(f_results), 3)
        self.assertTrue(all("801" in r for r in f_results))

    def test_sync_wait_broker_follower_recovers_on_async_leader_cancel_and_base_exception(self) -> None:
        import asyncio
        import os
        from rexp.hub.plugins.modules.jobs import JobWaitBroker

        # 1. Sync follower must NOT receive _SingleFlightRetry / 503 when an async leader is cancelled
        call_num = 0
        leader_entered = threading.Event()
        release_first_call = threading.Event()

        class _HandoverSched:
            def list_jobs(self):
                nonlocal call_num
                call_num += 1
                my_call = call_num
                if my_call == 1:
                    leader_entered.set()
                    release_first_call.wait(timeout=2.0)
                return [{"jobId": "802", "state": "running", "slurmStates": ["RUNNING"]}]

        broker = JobWaitBroker(cache_ttl_s=0.5)
        sched = _HandoverSched()
        sync_out: dict[str, Any] = {}
        sync_started = threading.Event()

        def _sync_follower() -> None:
            sync_started.set()
            try:
                sync_out["result"] = broker.list_active_jobs(sched)
            except BaseException as exc:
                sync_out["error"] = exc

        async def _run_mixed_cancel() -> None:
            leader = asyncio.create_task(broker.list_active_jobs_async(sched))
            # Wait for async leader to register self._inflight and enter sched.list_jobs()
            deadline = time.monotonic() + 2.0
            while not leader_entered.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            self.assertTrue(leader_entered.is_set())

            t = threading.Thread(target=_sync_follower, daemon=True)
            t.start()
            sync_started.wait(timeout=1.0)
            # Let sync follower enter flight_to_wait.event.wait()
            await asyncio.sleep(0.05)

            leader.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await leader
            release_first_call.set()
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive(), "Sync follower must not hang after async leader cancel")

        asyncio.run(_run_mixed_cancel())
        self.assertNotIn("error", sync_out, f"Sync follower raised unexpected error: {sync_out.get('error')!r}")
        self.assertIn("802", sync_out.get("result") or {})

        # 2. Non-Exception BaseException in leader clears _inflight and wakes followers (never hangs)
        class _SyntheticAbort(BaseException):
            pass

        abort_entered = threading.Event()
        abort_release = threading.Event()

        class _AbortingSched:
            def list_jobs(self):
                abort_entered.set()
                abort_release.wait(timeout=2.0)
                raise _SyntheticAbort("simulated abort")

        abort_broker = JobWaitBroker(cache_ttl_s=0.5)
        abort_sched = _AbortingSched()
        leader_err: list[BaseException] = []
        follower_err: list[BaseException] = []

        def _abort_leader() -> None:
            try:
                abort_broker.list_active_jobs(abort_sched)
            except BaseException as exc:
                leader_err.append(exc)

        def _abort_follower() -> None:
            try:
                abort_broker.list_active_jobs(abort_sched)
            except BaseException as exc:
                follower_err.append(exc)

        t_lead = threading.Thread(target=_abort_leader, daemon=True)
        t_lead.start()
        self.assertTrue(abort_entered.wait(timeout=2.0))
        t_fol = threading.Thread(target=_abort_follower, daemon=True)
        t_fol.start()
        time.sleep(0.05)
        abort_release.set()
        t_lead.join(timeout=2.0)
        t_fol.join(timeout=2.0)
        self.assertFalse(t_lead.is_alive())
        self.assertFalse(t_fol.is_alive())
        self.assertEqual(len(leader_err), 1)
        self.assertIsInstance(leader_err[0], _SyntheticAbort)
        self.assertEqual(len(follower_err), 1)
        self.assertIsInstance(follower_err[0], RuntimeError)
        self.assertIn("Wait poll aborted", str(follower_err[0]))
        self.assertIsNone(abort_broker._inflight)

        # 3. Local UID check fails closed for real Slurm jobs when no non-Hub/non-root UID resolves
        if hasattr(os, "geteuid"):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                root = Path(tmp)
                log_dir = root / "shared_logs"
                log_dir.mkdir(parents=True)
                secret_file = log_dir / "rexp-slurm-9910.out"
                secret_file.write_text("SHOULD_FAIL_CLOSED\n", encoding="utf-8")

                store = HubStore(root / "hub.db")
                # Bind alice -> alice_exec WITHOUT a numeric uid so ownership passes, while
                # job_uid == hub_euid is stripped and alice_exec is absent from /etc/passwd ->
                # resolved_local_uids is empty and local read MUST fail closed (403 FORBIDDEN_LOG_PATH)!
                store.upsert_user_node_binding("alice", "localhost", "alice_exec")

                class _SubmitAsUserNoUidSlurm:
                    def __init__(self, inner: MockSlurmSchedulerPlugin) -> None:
                        self._inner = inner
                        self.extra_log_roots: list[str] = [log_dir.as_posix()]
                        self.submit_as_user: bool = True

                    def __getattr__(self, name: str) -> Any:
                        if name == "read_job_logs":
                            raise AttributeError(name)
                        return getattr(self._inner, name)

                hub = _LocalTestHub(hub_store=store)
                try:
                    hub.scheduler = _SubmitAsUserNoUidSlurm(hub.scheduler)
                    hub.scheduler._inner._jobs["9910"] = {
                        "jobId": "9910",
                        "name": "no-uid-job",
                        "user": "alice_exec",
                        "userId": None,
                        "state": "running",
                        "slurmStates": ["RUNNING"],
                        "partition": "zone-a",
                        "nodes": "localhost",
                        "nodeList": ["localhost"],
                        "batchHost": "localhost",
                        "stdout": secret_file.as_posix(),
                        "stderr": "",
                    }
                    hub.store.save_job_meta(
                        "9910", user="alice_exec", node="localhost", stdout=secret_file.as_posix()
                    )
                    with self.assertRaises(RouteError) as cm_fc:
                        hub.router.dispatch("GET", "/api/plugins/jobs/9910/logs", user=ALICE_WRITER)
                    self.assertEqual(cm_fc.exception.status, 403)
                    self.assertEqual(cm_fc.exception.code, "FORBIDDEN_LOG_PATH")
                finally:
                    hub.close()
                    store.close()


class TestRealHardwareBugFixes(unittest.TestCase):
    """Regression suite for real-hardware P1/P2 fixes:
    - Interactive workdir & vscodeUri (no hardcoded /scratch)
    - hardware_fault drain protection against manual_exclude overwrite
    - min_free_vram_gb on-demand standby cache handling (monitor/snapshot + jobs/capabilities)
    - PATCH /api/plugins/jobs/:jobId optional comment with REXP tag preservation
    """

    def test_p1_interactive_session_workdir_and_vscode_uri_no_hardcoded_scratch(self) -> None:
        from rexp.hub.plugins.schedulers.slurm import build_interactive_session_info

        # 1. Default fallback is /tmp (never /scratch)
        info_default = build_interactive_session_info("201", node="edge-88", user="alice")
        self.assertEqual(info_default["workdir"], "/tmp")
        self.assertEqual(info_default["vscodeUri"], "vscode://vscode-remote/ssh-remote+alice@edge-88/tmp")

        info_pending = build_interactive_session_info("202", node=None, workdir="", user="alice")
        self.assertEqual(info_pending["workdir"], "/tmp")
        self.assertIsNone(info_pending["vscodeUri"])

        # 2. SlurmSchedulerPlugin.submit_job resolves spec.workdir -> polled["workdir"] -> self.log_dir
        polled_workdirs: list[str | None] = ["/home/alice/project", None]

        def _fake_slurm_runner(argv: list[str], extra_env=None):
            if argv[0] == "sbatch":
                return subprocess.CompletedProcess(argv, 0, stdout="701\n", stderr="")
            if argv[0] == "squeue":
                wd = polled_workdirs.pop(0) if polled_workdirs else None
                payload = {
                    "jobs": [
                        {
                            "job_id": 701,
                            "name": "dev-shell",
                            "user_name": "alice",
                            "job_state": ["RUNNING"],
                            "batch_host": "edge-88",
                            "nodes": "edge-88",
                            "current_working_directory": wd or "",
                        }
                    ]
                }
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")

        sched = SlurmSchedulerPlugin(runner=_fake_slurm_runner, log_dir="/var/log/rexp-slurm")
        # 2a. Explicit spec.workdir wins
        res_explicit = sched.create_interactive(
            SubmitJobSpec(name="dev-explicit", command="", cpus=2, workdir="/data/work", user="alice")
        )
        self.assertEqual(res_explicit["workdir"], "/data/work")
        self.assertEqual(res_explicit["vscodeUri"], "vscode://vscode-remote/ssh-remote+alice@edge-88/data/work")
        # 2b. Omitted spec.workdir uses polled workdir
        polled_workdirs = ["/home/alice/project"]
        res_polled = sched.create_interactive(SubmitJobSpec(name="dev-polled", command="", cpus=2, user="alice"))
        self.assertEqual(res_polled["workdir"], "/home/alice/project")
        self.assertEqual(res_polled["vscodeUri"], "vscode://vscode-remote/ssh-remote+alice@edge-88/home/alice/project")
        # 2c. Omitted spec.workdir + empty polled workdir falls back to self.log_dir (not /scratch)
        polled_workdirs = [None]
        res_logdir = sched.create_interactive(SubmitJobSpec(name="dev-logdir", command="", cpus=2, user="alice"))
        self.assertEqual(res_logdir["workdir"], "/var/log/rexp-slurm")
        self.assertEqual(
            res_logdir["vscodeUri"], "vscode://vscode-remote/ssh-remote+alice@edge-88/var/log/rexp-slurm"
        )

        # 3. End-to-end HTTP router POST /api/plugins/jobs/interactive (mock backend)
        hub = _LocalTestHub()
        try:
            ok1, doc1 = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/interactive",
                body={"name": "inter-default", "cpus": 2},
                user=ADMIN_USER,
            )
            self.assertTrue(ok1)
            self.assertEqual(doc1["workdir"], "/tmp")
            self.assertTrue(str(doc1["vscodeUri"]).endswith("/tmp"), doc1["vscodeUri"])
            self.assertNotIn("/scratch", str(doc1["vscodeUri"]))

            ok2, doc2 = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/interactive",
                body={"name": "inter-custom", "cpus": 2, "workdir": "/srv/exp/run42"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok2)
            self.assertEqual(doc2["workdir"], "/srv/exp/run42")
            self.assertTrue(str(doc2["vscodeUri"]).endswith("/srv/exp/run42"), doc2["vscodeUri"])
        finally:
            hub.close()

    def test_p1_drain_gpu_protects_hardware_fault_from_manual_overwrite(self) -> None:
        hub = _LocalTestHub()
        try:
            # First mark GPU 0 on node-flagship as hardware_fault
            ok_hw, _ = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/nodes/node-flagship/gpus/0/drain",
                body={"kind": "hardware_fault", "reason": "xid_79_fallen_off_bus", "indexSpace": "slurm"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_hw)

            # 1. Default manual drain MUST fail with 409 HARDWARE_FAULT_PROTECTED
            with self.assertRaises(RouteError) as cm_manual:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/nodes/node-flagship/gpus/0/drain",
                    body={"reason": "maintenance_window", "indexSpace": "slurm"},
                    user=ADMIN_USER,
                )
            self.assertEqual(cm_manual.exception.status, 409)
            self.assertEqual(cm_manual.exception.code, "HARDWARE_FAULT_PROTECTED")

            # 2. Spoofing kind="hardware_fault" with explicit manual_exclude: prefix MUST ALSO fail with 409
            with self.assertRaises(RouteError) as cm_spoof:
                hub.router.dispatch(
                    "POST",
                    "/api/plugins/jobs/nodes/node-flagship/gpus/0/drain",
                    body={"kind": "hardware_fault", "reason": "manual_exclude:sneaky", "indexSpace": "slurm"},
                    user=ADMIN_USER,
                )
            self.assertEqual(cm_spoof.exception.status, 409)
            self.assertEqual(cm_spoof.exception.code, "HARDWARE_FAULT_PROTECTED")

            # Verify original hardware_fault reason is still intact
            node_doc = next(n for n in hub.scheduler.list_nodes() if n["name"] == "node-flagship")
            d0 = next(d for d in node_doc["drainedGpus"] if int(d["index"]) == 0)
            self.assertEqual(d0["reason"], "hardware_fault:xid_79_fallen_off_bus")

            # 3. Updating with another hardware_fault reason succeeds without force
            ok_upd, _ = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/nodes/node-flagship/gpus/0/drain",
                body={"kind": "hardware_fault", "reason": "ecc_uncorrectable", "indexSpace": "slurm"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_upd)
            node_doc2 = next(n for n in hub.scheduler.list_nodes() if n["name"] == "node-flagship")
            d0_2 = next(d for d in node_doc2["drainedGpus"] if int(d["index"]) == 0)
            self.assertEqual(d0_2["reason"], "hardware_fault:ecc_uncorrectable")

            # 4. Explicit force=True allows overwriting with manual_exclude:
            ok_force, _ = hub.router.dispatch(
                "POST",
                "/api/plugins/jobs/nodes/node-flagship/gpus/0/drain",
                body={"reason": "replaced_card_testing", "force": True, "indexSpace": "slurm"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_force)
            node_doc3 = next(n for n in hub.scheduler.list_nodes() if n["name"] == "node-flagship")
            d0_3 = next(d for d in node_doc3["drainedGpus"] if int(d["index"]) == 0)
            self.assertEqual(d0_3["reason"], "manual_exclude:replaced_card_testing")
        finally:
            hub.close()

    def test_p1_min_free_vram_gb_works_in_on_demand_standby_and_excludes_broken_nodes(self) -> None:
        from rexp.hub.kernel.app import create_hub_kernel
        from rexp.hub.kernel.contracts import evaluate_node_free_vram

        now_ms = 1_750_000_000_000

        # 1. Direct evaluate_node_free_vram unit tests
        idle_fresh = {
            "status": "running",
            "noGpu": False,
            "channels": {"gpu": {"state": "idle", "error": ""}},
            "gpuUpdatedAt": now_ms - 60_000,
            "gpus": [{"index": 0, "memTotalMiB": 24576, "memUsedMiB": 1024, "memFreeMiB": 23552}],
        }
        # Default allow_standby_cache=False still rejects idle
        ev_strict = evaluate_node_free_vram(idle_fresh, min_free_mib=16384.0, now_ms=now_ms)
        self.assertFalse(ev_strict["telemetryAvailable"])

        # allow_standby_cache=True accepts fresh idle cache
        ev_standby = evaluate_node_free_vram(
            idle_fresh, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertTrue(ev_standby["telemetryAvailable"])
        self.assertEqual(ev_standby["matchingGpus"], 1)
        self.assertEqual(ev_standby["maxFreeVramMiB"], 23552)

        # Stale idle cache (> 1800s) -> telemetryAvailable=False, reason="monitoring_standby"
        idle_stale = {**idle_fresh, "gpuUpdatedAt": now_ms - 2_000_000}
        ev_stale = evaluate_node_free_vram(
            idle_stale, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertFalse(ev_stale["telemetryAvailable"])
        self.assertEqual(ev_stale["reason"], "monitoring_standby")

        # Idle channel with truthy error -> rejected (no_live_telemetry)
        idle_with_err = {**idle_fresh, "channels": {"gpu": {"state": "idle", "error": "ssh timeout"}}}
        ev_err = evaluate_node_free_vram(
            idle_with_err, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertFalse(ev_err["telemetryAvailable"])
        self.assertEqual(ev_err["reason"], "no_live_telemetry")

        # gpuUpdatedAt == 0 MUST NOT fall back to updatedAt (fail closed -> monitoring_standby)
        idle_zero_gpu_ts = {**idle_fresh, "gpuUpdatedAt": 0, "updatedAt": now_ms}
        ev_zero = evaluate_node_free_vram(
            idle_zero_gpu_ts, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertFalse(ev_zero["telemetryAvailable"])
        self.assertEqual(ev_zero["reason"], "monitoring_standby")

        # Missing all timestamps -> fail closed -> monitoring_standby
        idle_no_ts = {k: v for k, v in idle_fresh.items() if k not in ("gpuUpdatedAt", "updatedAt", "ts")}
        ev_no_ts = evaluate_node_free_vram(
            idle_no_ts, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertFalse(ev_no_ts["telemetryAvailable"])
        self.assertEqual(ev_no_ts["reason"], "monitoring_standby")

        # Omitted gpuUpdatedAt with valid fresh updatedAt -> allowed
        idle_fallback_updated = {**idle_no_ts, "updatedAt": now_ms - 5_000}
        ev_fallback = evaluate_node_free_vram(
            idle_fallback_updated, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertTrue(ev_fallback["telemetryAvailable"])
        self.assertEqual(ev_fallback["matchingGpus"], 1)

        # Empty idle GPUs -> telemetryAvailable=False, reason="monitoring_standby"
        idle_empty = {**idle_fresh, "gpus": []}
        ev_empty = evaluate_node_free_vram(
            idle_empty, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertFalse(ev_empty["telemetryAvailable"])
        self.assertEqual(ev_empty["reason"], "monitoring_standby")

        # Broken/disconnected/error/offline channels MUST ALWAYS remain excluded even with allow_standby_cache=True
        for bad_state in ("disconnected", "error", "disabled", "connecting"):
            bad_node = {**idle_fresh, "channels": {"gpu": {"state": bad_state, "error": "boom"}}}
            ev_bad = evaluate_node_free_vram(
                bad_node, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
            )
            self.assertFalse(ev_bad["telemetryAvailable"], f"state={bad_state} must stay excluded")
            self.assertEqual(ev_bad["reason"], "no_live_telemetry")

        stopped_node = {**idle_fresh, "status": "stopped"}
        ev_stopped = evaluate_node_free_vram(
            stopped_node, min_free_mib=16384.0, allow_standby_cache=True, now_ms=now_ms
        )
        self.assertFalse(ev_stopped["telemetryAvailable"])

        # 2. End-to-end Hub kernel in default on-demand standby (active=False, channels.gpu.state="idle")
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="on-demand", sqlite_path=":memory:")
        try:
            # Verify kernel is indeed in standby (active=False)
            mon = kernel.plugin_host.get_monitoring_state()
            self.assertEqual(mon["mode"], "on-demand")
            self.assertFalse(mon["active"])

            # Simulate real standby state: nodes have cached GPUs from earlier poll / drain_guard standby probe,
            # while channels.gpu.state == "idle" because zero SSE viewers are open.
            # (node-flagship has Slurm allocatedGpuIndices=[0, 2]; index=3 / GPU-FL-3 is unallocated and idle.)
            kernel.store.set_channel_status("node-flagship", "gpu", {"state": "idle", "error": ""})
            kernel.store.update_gpus(
                "node-flagship",
                [
                    {
                        "index": 3,
                        "uuid": "GPU-FL-3",
                        "name": "RTX 5090",
                        "util": 0,
                        "memUsedMiB": 256,
                        "memTotalMiB": 32768,
                    }
                ],
            )
            # Add a disconnected node WITH cached GPUs -> must STILL be excluded!
            kernel.store.upsert_node(
                {"id": "node-disc", "provider": "static-ssh", "slurmNode": "node-disc", "status": "running"}
            )
            kernel.store.set_channel_status("node-disc", "gpu", {"state": "disconnected", "error": "ssh lost"})
            kernel.store.update_gpus(
                "node-disc",
                [{"index": 0, "uuid": "GPU-DISC-0", "name": "RTX 4090", "util": 0, "memUsedMiB": 100, "memTotalMiB": 24576}],
            )
            # Add a standby idle node with NO cached GPUs -> excluded with reason="monitoring_standby"
            kernel.store.upsert_node(
                {"id": "node-empty-stby", "provider": "static-ssh", "slurmNode": "node-empty-stby", "status": "running"}
            )
            kernel.store.set_channel_status("node-empty-stby", "gpu", {"state": "idle", "error": ""})
            sched = kernel.plugin_host.get_active_scheduler()
            sched._nodes["node-empty-stby"] = {  # type: ignore[attr-defined]
                "name": "node-empty-stby",
                "hostname": "empty-stby",
                "state": ["IDLE"],
                "partitions": ["zone-a"],
                "features": ["rtx3090"],
                "activeFeatures": ["rtx3090"],
                "cpus": 16,
                "allocCpus": 0,
                "idleCpus": 16,
                "realMemoryMb": 65536,
                "allocMemoryMb": 0,
                "freeMemoryMb": 60000,
                "cpuLoad": 0,
                "gres": "gpu:rtx3090:1",
                "gresUsed": "gpu:rtx3090:0",
                "gpusTotal": 1,
                "gpusAllocated": 0,
                "gpuTypes": {"rtx3090": 1},
                "availableGpuTypes": {"rtx3090": 1},
                "allocatedGpuIndices": [],
                "drainedGpus": [],
                "availableGpus": 1,
                "reason": "",
                "version": "26.11.1",
            }

            # Monitor snapshot with min_free_vram_gb=24 returns node-flagship (NOT 0 nodes!) and excludes node-disc
            ok_snap, snap = kernel.router.dispatch(
                "GET", "/api/plugins/monitor/snapshot", query={"min_free_vram_gb": "24"}, user=ADMIN_USER
            )
            self.assertTrue(ok_snap)
            snap_ids = {n["id"] for n in snap["nodes"]}
            self.assertIn("node-flagship", snap_ids)
            self.assertNotIn("node-disc", snap_ids)
            self.assertNotIn("node-empty-stby", snap_ids)

            # Jobs capabilities with min_free_vram_gb=24 returns node-flagship and marks node-empty-stby as monitoring_standby
            ok_cap, caps = kernel.router.dispatch(
                "GET", "/api/plugins/jobs/capabilities", query={"min_free_vram_gb": "24"}, user=ADMIN_USER
            )
            self.assertTrue(ok_cap)
            cap_names = {n["name"] for n in caps["nodes"]}
            self.assertIn("node-flagship", cap_names)
            excl_map = {e["name"]: e for e in caps["excludedByFreeVram"]}
            self.assertEqual(excl_map["node-empty-stby"]["reason"], "monitoring_standby")

            # 3. _detach_all_collectors preserves error/disconnected while transitioning connected/connecting -> idle
            kernel.store.upsert_node(
                {
                    "id": "node-ssh-err",
                    "provider": "static-ssh",
                    "slurmNode": "node-ssh-err",
                    "status": "running",
                    "ssh": {"host": "127.0.0.1", "user": "tester"},
                }
            )
            kernel.store.upsert_node(
                {
                    "id": "node-ssh-conn",
                    "provider": "static-ssh",
                    "slurmNode": "node-ssh-conn",
                    "status": "running",
                    "ssh": {"host": "127.0.0.1", "user": "tester"},
                }
            )
            kernel.store.set_channel_status("node-ssh-err", "gpu", {"state": "error", "error": "nvml failed"})
            kernel.store.set_channel_status("node-ssh-err", "cpu", {"state": "disconnected", "error": "eof"})
            kernel.store.set_channel_status("node-ssh-conn", "gpu", {"state": "connected", "error": ""})
            kernel.store.set_channel_status("node-ssh-conn", "cpu", {"state": "connecting", "error": ""})
            kernel.plugin_host._detach_all_collectors()
            snap_after_detach = {n["id"]: n for n in kernel.store.build_snapshot()["nodes"]}
            self.assertEqual(snap_after_detach["node-ssh-err"]["channels"]["gpu"]["state"], "error")
            self.assertEqual(snap_after_detach["node-ssh-err"]["channels"]["gpu"]["error"], "nvml failed")
            self.assertEqual(snap_after_detach["node-ssh-err"]["channels"]["cpu"]["state"], "disconnected")
            self.assertEqual(snap_after_detach["node-ssh-conn"]["channels"]["gpu"]["state"], "idle")
            self.assertEqual(snap_after_detach["node-ssh-conn"]["channels"]["cpu"]["state"], "idle")

            # 4. Partial-cache standby refresh: even when node-flagship ALREADY has fresh cached telemetry,
            #    a running node lacking fresh standby telemetry triggers refresh_standby_telemetry()!
            probed_ids: list[str] = []

            class _OneShotGpuCollector:
                id = "test-oneshot-gpu"
                name = "Test One-Shot GPU"
                version = "0.1.0"
                channel = "gpu"
                description = "Test standby refresh collector"

                def supports(self, node: dict) -> bool:
                    return node.get("id") == "node-cold-standby"

                def poll_once(self, node: dict, ctx: object, *, timeout_s: float = 3.0) -> None:
                    _ = timeout_s
                    nid = str(node["id"])
                    probed_ids.append(nid)
                    ctx.store.set_channel_status(nid, "gpu", {"state": "connected", "error": ""})  # type: ignore[attr-defined]
                    ctx.store.update_gpus(  # type: ignore[attr-defined]
                        nid,
                        [
                            {
                                "index": 0,
                                "uuid": "GPU-COLD-0",
                                "name": "RTX 5090",
                                "util": 0,
                                "memUsedMiB": 512,
                                "memTotalMiB": 32768,
                            }
                        ],
                    )

            kernel.plugin_host.register_collector(_OneShotGpuCollector(), enabled=True)
            kernel.store.upsert_node(
                {
                    "id": "node-cold-standby",
                    "provider": "static-ssh",
                    "slurmNode": "node-cold-standby",
                    "status": "running",
                    "accelerator": "custom-test-gpu",
                    "ssh": {"host": "127.0.0.1", "user": "tester"},
                }
            )
            kernel.store.set_channel_status("node-cold-standby", "gpu", {"state": "idle", "error": ""})
            # Reset standby refresh cooldown from any earlier dispatch
            kernel.plugin_host._standby_refresh_last_mono = 0.0

            ok_snap2, snap2 = kernel.router.dispatch(
                "GET", "/api/plugins/monitor/snapshot", query={"min_free_vram_gb": "24"}, user=ADMIN_USER
            )
            self.assertTrue(ok_snap2)
            self.assertEqual(probed_ids, ["node-cold-standby"])
            snap2_by_id = {n["id"]: n for n in snap2["nodes"]}
            self.assertIn("node-cold-standby", snap2_by_id)
            self.assertIn("node-flagship", snap2_by_id)
            # Monitoring remains in standby and temporary connected channel was transitioned back to idle
            self.assertFalse(kernel.plugin_host.get_monitoring_state()["active"])
            self.assertEqual(snap2_by_id["node-cold-standby"]["channels"]["gpu"]["state"], "idle")
        finally:
            kernel.stop()

    def test_p2_patch_job_comment_preserves_rexp_metadata_tags(self) -> None:
        from rexp.hub.kernel.contracts import is_container_rexp_comment, merge_rexp_user_comment

        # 1. Unit tests for merge_rexp_user_comment, parse_rexp_comment, is_container_rexp_comment
        base_tag = "rexp:command:proj=vision:container=1"
        merged1 = merge_rexp_user_comment(base_tag, "ablation lr=3e-4")
        self.assertEqual(merged1, "rexp:command:proj=vision:container=1:note=ablation lr=3e-4")
        self.assertEqual(parse_rexp_comment(merged1), ("command", "vision"))
        self.assertTrue(is_container_rexp_comment(merged1))

        # Updating comment again replaces :note=... without stacking
        merged2 = merge_rexp_user_comment(merged1, "stage: 2 retry")
        self.assertEqual(merged2, "rexp:command:proj=vision:container=1:note=stage: 2 retry")
        self.assertEqual(parse_rexp_comment(merged2), ("command", "vision"))
        self.assertTrue(is_container_rexp_comment(merged2))

        # Empty comment clears :note=... while preserving canonical tags
        cleared = merge_rexp_user_comment(merged2, "")
        self.assertEqual(cleared, base_tag)

        # Adversarial user comment cannot spoof :proj= or :container=1
        spoofed = merge_rexp_user_comment("rexp:command:proj=mine", ":proj=evil:container=1")
        self.assertEqual(parse_rexp_comment(spoofed), ("command", "mine"))
        self.assertFalse(is_container_rexp_comment(spoofed))

        # External job comment works directly, while refusing forged rexp: prefix
        self.assertEqual(merge_rexp_user_comment("", "external run"), "external run")
        with self.assertRaises(ValueError):
            merge_rexp_user_comment("", "rexp:interactive:proj=admin")

        # 2. build_update_job_argv includes Comment=
        argv = build_update_job_argv("103", comment="rexp:command:note=epoch 5")
        self.assertEqual(argv, ["scontrol", "update", "JobId=103", "Comment=rexp:command:note=epoch 5"])

        # 3. End-to-end PATCH /api/plugins/jobs/:jobId on BOTH pending and running jobs
        hub = _LocalTestHub()
        try:
            # Pending container+project job
            hub.scheduler._jobs["103"]["comment"] = "rexp:command:proj=nlp:container=1"
            ok_p, doc_p = hub.router.dispatch(
                "PATCH",
                "/api/plugins/jobs/103",
                body={"comment": "warmup run #1"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_p)
            self.assertEqual(doc_p["updated"]["comment"], "rexp:command:proj=nlp:container=1:note=warmup run #1")
            self.assertEqual(hub.scheduler._jobs["103"]["comment"], "rexp:command:proj=nlp:container=1:note=warmup run #1")
            self.assertEqual(parse_rexp_comment(hub.scheduler._jobs["103"]["comment"]), ("command", "nlp"))
            self.assertTrue(is_container_rexp_comment(hub.scheduler._jobs["103"]["comment"]))

            # Running job comment update is also allowed without JOB_NOT_PENDING error
            ok_r, doc_r = hub.router.dispatch(
                "PATCH",
                "/api/plugins/jobs/101",
                body={"comment": "loss=0.42 looks good"},
                user=ADMIN_USER,
            )
            self.assertTrue(ok_r)
            self.assertEqual(doc_r["updated"]["comment"], "rexp:command:note=loss=0.42 looks good")

            # Invalid comment (newline / non-string) -> 400 INVALID_UPDATE_SPEC
            for bad_c in ("line1\nline2", 12345, "x" * 600):
                with self.subTest(bad_c=bad_c):
                    with self.assertRaises(RouteError) as cm_bad:
                        hub.router.dispatch(
                            "PATCH",
                            "/api/plugins/jobs/103",
                            body={"comment": bad_c},
                            user=ADMIN_USER,
                        )
                    self.assertEqual(cm_bad.exception.status, 400)
                    self.assertEqual(cm_bad.exception.code, "INVALID_UPDATE_SPEC")
        finally:
            hub.close()


if __name__ == "__main__":
    unittest.main()
