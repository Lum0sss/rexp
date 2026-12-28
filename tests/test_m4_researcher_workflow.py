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
from typing import Any, Mapping
import unittest

from rexp.hub.job_staging import (
    build_deterministic_tar_gz,
    pack_local_path_to_tar_gz,
    validate_and_inspect_tar_gz,
)
from rexp.hub.kernel.contracts import (
    AuthContext,
    SubmitJobSpec,
    format_rexp_comment,
    parse_rexp_comment,
)
from rexp.hub.kernel.host import RouteError, Router
from rexp.hub.kernel.registry import DEFAULT_PLUGIN_MANIFEST, PluginRegistry
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.modules.cloud import CloudModulePlugin
from rexp.hub.plugins.modules.jobs import (
    JobsModulePlugin,
    _expand_candidate_nodes,
    _find_store_node_for_slurm,
    resolve_node_env_profile,
)
from rexp.hub.plugins.modules.zones import ZonesModulePlugin
from rexp.hub.plugins.providers.mock import MockProvider
from rexp.hub.plugins.schedulers.slurm import (
    MockSlurmSchedulerPlugin,
    SlurmSchedulerPlugin,
    build_sbatch_argv,
    build_update_job_argv,
    is_safe_default_workdir_log_root,
    parse_sacct_json,
    parse_squeue_json,
)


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
    ) -> None:
        self.store = TelemetryStore(sqlite_path=str(sqlite_path))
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


if __name__ == "__main__":
    unittest.main()
