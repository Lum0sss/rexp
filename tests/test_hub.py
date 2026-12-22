"""End-to-end multi-node Central Hub tests (2 real Node Agents + Central Hub)."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import pwd
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rexp.core.config import init_platform
from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.hub.http_api import make_hub_server
from rexp.hub.service import HubError, HubService
from rexp.hub.store import HubStore
from rexp.server import http_api, lab

CONFIG = (
    "experiment:\n"
    "  name: hub_demo\n"
    "  description: 中心控制面联调测试\n"
    "  total_samples: 4\n"
    "  resources:\n"
    "    gpu_count: 0\n"
    "    cpu_cores: 1\n"
    "    ram_gb: 1\n"
)


class CentralHubTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.uid = os.getuid()
        self.username = pwd.getpwuid(self.uid).pw_name

        # Spin up two real Node Agents on ephemeral ports.
        self.node_a = self._start_node("gpu-node-a")
        self.node_b = self._start_node("gpu-node-b")

        self.hub_dir = Path(self.temp.name) / "hub"
        self.hub_server = make_hub_server(str(self.hub_dir), "127.0.0.1", 0, admin_ttl_seconds=60.0)
        self.hub_thread = threading.Thread(target=self.hub_server.serve_forever, daemon=True)
        self.hub_thread.start()
        self.addCleanup(self._stop_hub)
        self.hub_url = f"http://127.0.0.1:{self.hub_server.server_port}"

        # Seed an admin and a member (whose username matches our local POSIX user for /accounts/resolve).
        store = self.hub_server._hub_store
        store.upsert_user("labadmin", "admin-secret", role="admin")
        store.upsert_user(self.username, "member-secret", role="member")

    def _stop_hub(self):
        self.hub_server.shutdown()
        self.hub_server.server_close()
        self.hub_server._hub_store.close()

    def _start_node(self, node_id: str) -> dict:
        root = Path(self.temp.name) / node_id
        init_platform(root, node_id=node_id)
        paths = Paths(root)
        control = lab.initialize(paths, str(root / "control.sock"), multi_user=False)
        server = http_api.make_server(paths, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return {
            "node_id": node_id,
            "paths": paths,
            "control": control,
            "url": f"http://127.0.0.1:{server.server_port}",
            "token": control["token"],
        }

    def _http(self, method: str, path: str, *, token: str | None = None, body: dict | None = None):
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = Request(self.hub_url + path, data=data, headers=headers, method=method)
        with urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _submit_run(self, node: dict, uid: int, owner_name: str, run_id: str | None = None) -> dict:
        rec = lab.local_call(node["paths"], self.uid, {
            "operation": "submit",
            "project": "demo",
            "config": CONFIG,
            "files": {"experiment/experiment.py": base64.b64encode(b"pass").decode()},
        })
        if uid != self.uid or owner_name != self.username:
            store = StateStore(node["paths"])
            try:
                store.update_run(rec["run_id"], owner_uid=uid, owner_name=owner_name)
            finally:
                store.close()
        return rec

    def test_multi_node_onboarding_overview_rbac_and_identity_verification(self):
        # 1. Health endpoint and embedded lightweight Web UI require no auth.
        health = self._http("GET", "/api/v1/hub/health")
        self.assertEqual(health["status"], "ok")
        with urlopen(self.hub_url + "/", timeout=5) as resp:
            self.assertIn("text/html", resp.headers.get("Content-Type", ""))
            html = resp.read().decode("utf-8")
            self.assertIn("REXP Lab Hub", html)

        # 2. Admin and member login.
        admin_tok = self._http("POST", "/api/v1/hub/auth/login", body={"username": "labadmin", "password": "admin-secret"})["token"]
        member_tok = self._http("POST", "/api/v1/hub/auth/login", body={"username": self.username, "password": "member-secret"})["token"]

        # Member cannot register a node.
        with self.assertRaises(HTTPError) as err:
            self._http("POST", "/api/v1/hub/nodes", token=member_tok, body={"api_url": self.node_a["url"], "token": self.node_a["token"]})
        self.assertEqual(err.exception.code, 403)

        # Admin registers both nodes; tokens are never leaked back.
        reg_a = self._http("POST", "/api/v1/hub/nodes", token=admin_tok, body={
            "api_url": self.node_a["url"], "token": self.node_a["token"], "description": "4090 server",
        })
        reg_b = self._http("POST", "/api/v1/hub/nodes", token=admin_tok, body={
            "api_url": self.node_b["url"], "token": self.node_b["token"], "description": "A100 server",
        })
        self.assertNotIn("token", reg_a)
        self.assertEqual(reg_a["node_id"], "gpu-node-a")
        self.assertEqual(reg_b["node_id"], "gpu-node-b")

        # 3. Cluster overview aggregates GPU models & occupancy across both nodes.
        fake_snaps = [
            {
                "acceleratorBackend": "cuda",
                "gpus": [
                    {"index": 0, "name": "RTX 4090", "usedMemory": 18.0, "totalMemory": 24.0},
                    {"index": 1, "name": "RTX 4090", "usedMemory": 0.1, "totalMemory": 24.0},
                ],
                "processes": [{"gpuIndex": 0, "pid": 111, "username": "bob", "usedMemory": 18.0}],
            },
            {
                "acceleratorBackend": "cuda",
                "gpus": [{"index": 0, "name": "A100 80GB", "usedMemory": 0.0, "totalMemory": 80.0}],
                "processes": [],
            },
        ]
        with mock.patch("rexp.server.http_api.resource_snapshot", side_effect=fake_snaps):
            overview = self._http("GET", "/api/v1/hub/overview", token=admin_tok)
        self.assertEqual(overview["totals"]["nodes"], 2)
        self.assertEqual(overview["totals"]["online_nodes"], 2)
        self.assertEqual(overview["totals"]["gpus"], 3)
        self.assertEqual(overview["totals"]["busy_gpus"], 1)
        self.assertEqual(overview["totals"]["free_gpus"], 2)
        self.assertEqual(overview["totals"]["by_gpu_model"]["RTX 4090"], {"total": 2, "busy": 1, "free": 1})
        self.assertEqual(overview["totals"]["by_gpu_model"]["A100 80GB"], {"total": 1, "busy": 0, "free": 1})

        # 4. Lab dashboard transparency: members see all runs/queue with is_owner/can_manage flags,
        # can filter with mine=1, and can ONLY mutate their own runs.
        own_run = self._submit_run(self.node_a, self.uid, self.username)
        other_run = self._submit_run(self.node_a, self.uid + 100, "otheruser")

        # Full view shows both runs so members know queue position and others' progress.
        all_member_runs = self._http("GET", "/api/v1/hub/nodes/gpu-node-a/runs", token=member_tok)
        self.assertEqual(all_member_runs["total"], 2)
        by_id = {r["run_id"]: r for r in all_member_runs["runs"]}
        self.assertTrue(by_id[own_run["run_id"]]["is_owner"])
        self.assertTrue(by_id[own_run["run_id"]]["can_manage"])
        self.assertFalse(by_id[other_run["run_id"]]["is_owner"])
        self.assertFalse(by_id[other_run["run_id"]]["can_manage"])

        # mine=1 filters strictly to own runs (even if client tries to spoof owner_uid).
        mine_runs = self._http(
            "GET",
            f"/api/v1/hub/nodes/gpu-node-a/runs?mine=1&owner_uid={self.uid + 100}&owner_name=otheruser",
            token=member_tok,
        )
        self.assertEqual(mine_runs["total"], 1)
        self.assertEqual(mine_runs["runs"][0]["run_id"], own_run["run_id"])

        # Member cannot cancel another user's run or change priority.
        with self.assertRaises(HTTPError) as err:
            self._http(
                "POST",
                f"/api/v1/hub/nodes/gpu-node-a/runs/{other_run['run_id']}/actions/cancel",
                token=member_tok,
                body={"confirmRunId": other_run["run_id"]},
            )
        self.assertEqual(err.exception.code, 403)
        with self.assertRaises(HTTPError) as err:
            self._http(
                "POST",
                f"/api/v1/hub/nodes/gpu-node-a/runs/{own_run['run_id']}/actions/priority",
                token=member_tok,
                body={"priority": -10},
            )
        self.assertEqual(err.exception.code, 403)

        # Member CAN cancel own run.
        cancelled = self._http(
            "POST",
            f"/api/v1/hub/nodes/gpu-node-a/runs/{own_run['run_id']}/actions/cancel",
            token=member_tok,
            body={"confirmRunId": own_run["run_id"]},
        )
        self.assertEqual(cancelled["status"], "CANCELLED")

        # Admin sees all runs, sets priority on other_run, and sees audit entries.
        admin_runs = self._http("GET", "/api/v1/hub/nodes/gpu-node-a/runs", token=admin_tok)
        self.assertEqual(admin_runs["total"], 2)
        prio = self._http(
            "POST",
            f"/api/v1/hub/nodes/gpu-node-a/runs/{other_run['run_id']}/actions/priority",
            token=admin_tok,
            body={"priority": -15},
        )
        self.assertEqual(prio["priority"], -15)
        audit = self._http("GET", "/api/v1/hub/audit", token=admin_tok)
        actions = [entry["action"] for entry in audit["entries"]]
        self.assertIn("node.register", actions)
        self.assertTrue(any("priority" in a for a in actions))

        # 5. Node re-initialization (X-REXP-Node UUID mismatch) is rejected with 409!
        control_file = self.node_a["paths"].internal_dir() / "lab-control.json"
        data = json.loads(control_file.read_text())
        data["node_instance_id"] = "00000000-0000-0000-0000-000000000000"
        control_file.write_text(json.dumps(data))
        with self.assertRaises(HTTPError) as err:
            self._http("GET", "/api/v1/hub/nodes/gpu-node-a/runs", token=admin_tok)
        self.assertEqual(err.exception.code, 409)

    def test_admin_session_expires_without_auto_extension(self):
        store = HubStore(Path(self.temp.name) / "hub-ttl")
        self.addCleanup(store.close)
        store.upsert_user("labadmin", "secret123", role="admin")
        service = HubService(store, admin_ttl_seconds=0.15)
        session = service.login("labadmin", "secret123")
        # Polling authenticate does not extend the short TTL.
        self.assertEqual(service.authenticate(session["token"])["role"], "admin")
        time.sleep(0.2)
        with self.assertRaises(HubError) as err:
            service.authenticate(session["token"])
        self.assertEqual(err.exception.status, 401)

    def test_hub_remote_client_workflow(self):
        from rexp.hub.client import HubClient, HubClientError, load_hub_client_config, save_hub_client_config

        cfg_file = Path(self.temp.name) / "hub-client.json"
        with mock.patch.dict(os.environ, {"REXP_HUB_CLIENT_CONFIG": str(cfg_file)}):
            client = HubClient(base_url=self.hub_url, token="")
            self.assertEqual(client.health()["status"], "ok")
            sess = client.login("labadmin", "admin-secret")
            save_hub_client_config({"url": self.hub_url, "token": sess["token"], "username": "labadmin", "role": "admin"})
            self.assertEqual(load_hub_client_config()["role"], "admin")

            # Re-instantiate from saved config without passing url/token.
            saved = HubClient()
            self.assertEqual(saved.me()["username"], "labadmin")
            reg = saved.register_node(self.node_a["url"], self.node_a["token"], description="test-node")
            self.assertEqual(reg["node_id"], "gpu-node-a")
            run = self._submit_run(self.node_a, self.uid, self.username)
            self.assertEqual(saved.node_runs("gpu-node-a")["total"], 1)
            self.assertEqual(saved.node_queue("gpu-node-a")["total"], 1)
            prio = saved.set_priority("gpu-node-a", run["run_id"], -5)
            self.assertEqual(prio["priority"], -5)
            self.assertIn("alive", saved.scheduler("gpu-node-a"))
            saved.logout()
            with self.assertRaises(HubClientError) as err:
                saved.me()
            self.assertEqual(err.exception.status, 401)

    def test_one_time_join_token_onboarding_and_replay_rejection(self):
        admin_tok = self._http("POST", "/api/v1/hub/auth/login", body={"username": "labadmin", "password": "admin-secret"})["token"]
        member_tok = self._http("POST", "/api/v1/hub/auth/login", body={"username": self.username, "password": "member-secret"})["token"]

        # Member cannot mint a join token.
        with self.assertRaises(HTTPError) as err:
            self._http("POST", "/api/v1/hub/join-tokens", token=member_tok, body={"hub_url": self.hub_url})
        self.assertEqual(err.exception.code, 403)

        # Admin mints a join token and receives a ready-to-copy command + UI steps.
        issued = self._http("POST", "/api/v1/hub/join-tokens", token=admin_tok, body={
            "hub_url": self.hub_url,
            "node_id": "gpu-node-b",
            "node_host": "10.0.0.12",
            "auto_start": True,
            "description": "auto-joined server",
            "ttl_seconds": 600,
        })
        self.assertIn("--join-token", issued["command"])
        self.assertIn(issued["join_token"], issued["command"])
        self.assertIn("--host 10.0.0.12", issued["command"])
        self.assertIn("--start-scheduler --enable-boot", issued["command"])
        self.assertGreaterEqual(len(issued["steps"]), 3)

        # New node calls back without an admin session using only the one-time join token.
        joined = self._http("POST", "/api/v1/hub/nodes/join", body={
            "join_token": issued["join_token"],
            "api_url": self.node_b["url"],
            "token": self.node_b["token"],
        })
        self.assertEqual(joined["node_id"], "gpu-node-b")
        self.assertEqual(joined["description"], "auto-joined server")
        self.assertNotIn("token", joined)

        # Replaying the consumed join token must fail with 401.
        with self.assertRaises(HTTPError) as err:
            self._http("POST", "/api/v1/hub/nodes/join", body={
                "join_token": issued["join_token"],
                "api_url": self.node_a["url"],
                "token": self.node_a["token"],
            })
        self.assertEqual(err.exception.code, 401)

        # One-way connection code onboarding (node never contacts Hub; Hub connects one-way).
        from rexp.hub.service import HubService
        code = HubService.encode_node_connection_code(
            api_url="http://172.17.0.2:8787",
            token=self.node_a["token"],
            node_id="oneway-node-a",
            description="container behind port map",
        )
        oneway = self._http("POST", "/api/v1/hub/nodes", token=admin_tok, body={
            "connection_code": code,
            "api_url": self.node_a["url"],  # override internal container URL with external mapped URL
        })
        self.assertEqual(oneway["node_id"], "oneway-node-a")
        self.assertEqual(oneway["api_url"], self.node_a["url"])
        self.assertEqual(oneway["description"], "container behind port map")

    def test_remote_submit_run_logs_assets_and_maintenance_gate(self):
        from rexp.hub.client import HubClient, HubClientError

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")
        admin.register_node(self.node_a["url"], self.node_a["token"], description="submit-target")

        member = HubClient(base_url=self.hub_url, token="")
        member.login(self.username, "member-secret")

        proj = Path(self.temp.name) / "remote_proj"
        (proj / "experiment").mkdir(parents=True)
        (proj / "configs").mkdir(parents=True)
        (proj / "experiment" / "experiment.py").write_text("class Experiment:\n    pass\n", encoding="utf-8")
        cfg_file = proj / "configs" / "smoke.yaml"
        cfg_file.write_text(CONFIG, encoding="utf-8")

        # Submit directly via Hub without SSH!
        rec = member.submit("gpu-node-a", str(proj), str(cfg_file), version="v2")
        self.assertEqual(rec["project"], "remote_proj")
        self.assertEqual(rec["version"], "v2")
        self.assertEqual(rec["owner_uid"], self.uid)
        self.assertEqual(rec["owner_name"], self.username)

        # Inspect run, logs, assets, and cancel via HubClient.
        detail = member.node_run("gpu-node-a", rec["run_id"])
        self.assertEqual(detail["run_id"], rec["run_id"])
        logs = member.node_logs("gpu-node-a", rec["run_id"], lines=20)
        self.assertEqual(logs["run_id"], rec["run_id"])
        assets = member.node_assets("gpu-node-a")
        self.assertIn("storage", assets)
        cancelled = member.node_run_action("gpu-node-a", rec["run_id"], "cancel", confirm=True)
        self.assertEqual(cancelled["status"], "CANCELLED")

        # Maintenance mode blocks new remote submissions with 503.
        admin.request("POST", "/api/v1/hub/nodes/gpu-node-a/status", body={"status": "maintenance"})
        with self.assertRaises(HubClientError) as err:
            member.submit("gpu-node-a", str(proj), str(cfg_file))
        self.assertEqual(err.exception.status, 503)

    def test_cluster_runs_aggregation_and_hub_mcp_tools(self):
        import asyncio
        from rexp.hub.client import HubClient, save_hub_client_config
        from rexp.hub.mcp import build_hub_mcp

        admin = HubClient(base_url=self.hub_url, token="")
        admin_sess = admin.login("labadmin", "admin-secret")
        admin.register_node(self.node_a["url"], self.node_a["token"])
        admin.register_node(self.node_b["url"], self.node_b["token"])

        self._submit_run(self.node_a, self.uid, self.username)
        self._submit_run(self.node_a, self.uid + 100, "otheruser")
        self._submit_run(self.node_b, self.uid, self.username)

        # Member sees all 3 runs across nodes by default (with is_owner), and 2 with mine=True.
        member = HubClient(base_url=self.hub_url, token="")
        member.login(self.username, "member-secret")
        m_all = member.cluster_runs(mine=False)
        self.assertEqual(m_all["total"], 3)
        self.assertEqual(sum(1 for r in m_all["runs"] if r["is_owner"]), 2)
        m_mine = member.cluster_runs(mine=True)
        self.assertEqual(m_mine["total"], 2)
        self.assertEqual({r["node_id"] for r in m_mine["runs"]}, {"gpu-node-a", "gpu-node-b"})

        # Admin creates a member with distinct Hub login name mapped to server_username.
        created = admin.create_user("lab_student_01", "student-pass", role="member", server_username=self.username)
        self.assertEqual(created["server_username"], self.username)
        student = HubClient(base_url=self.hub_url, token="")
        student.login("lab_student_01", "student-pass")
        self.assertEqual(student.me()["server_username"], self.username)
        self.assertEqual(student.cluster_runs(mine=True)["total"], 2)

        # Admin sees all 3 runs and all 3 queued entries aggregated across both nodes.
        a_runs = admin.cluster_runs()
        self.assertEqual(a_runs["total"], 3)
        a_queue = admin.request("GET", "/api/v1/hub/queue")
        self.assertEqual(a_queue["total"], 3)
        self.assertEqual({r["node_id"] for r in a_queue["runs"]}, {"gpu-node-a", "gpu-node-b"})

        # Verify Hub MCP server registers expected tools and executes against live Hub.
        cfg_file = Path(self.temp.name) / "hub-mcp-client.json"
        with mock.patch.dict(os.environ, {"REXP_HUB_CLIENT_CONFIG": str(cfg_file)}):
            save_hub_client_config({"url": self.hub_url, "token": admin_sess["token"], "username": "labadmin", "role": "admin"})
            mcp = build_hub_mcp()
            tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
            for required in ("cluster_overview", "cluster_runs", "node_resources", "node_queue",
                             "submit_experiment", "manage_run", "admin_expedite", "admin_join_token"):
                self.assertIn(required, tools)
            def call_json(name, args):
                result = asyncio.run(mcp.call_tool(name, args))
                if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                    return result[1]
                blocks = result[0] if isinstance(result, tuple) else result
                return json.loads(blocks[0].text)

            payload = call_json("cluster_runs", {})
            self.assertEqual(payload["total"], 3)
            joined_cmd = call_json("admin_join_token", {"node_id": "gpu-node-c"})
            self.assertIn("--join-token", joined_cmd["command"])

    def test_admin_edit_user_uid_binding_owner_filter_and_self_password_change(self):
        from rexp.hub.client import HubClient, HubClientError

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")
        admin.register_node(self.node_a["url"], self.node_a["token"])
        self._submit_run(self.node_a, self.uid, self.username)
        self._submit_run(self.node_a, self.uid + 100, "otheruser")

        # Create user bound by explicit server_uid.
        u = admin.request("POST", "/api/v1/hub/users", body={
            "username": "alice_old",
            "password": "old-password",
            "role": "member",
            "server_username": self.username,
            "server_uid": self.uid,
        })
        self.assertEqual(u["server_uid"], self.uid)

        # Admin renames user and resets password.
        updated = admin.request("POST", "/api/v1/hub/users/alice_old", body={
            "new_username": "alice_new",
            "password": "reset-password",
            "server_uid": self.uid,
            "server_username": self.username,
            "role": "member",
        })
        self.assertEqual(updated["username"], "alice_new")
        self.assertEqual(updated["server_uid"], self.uid)

        # Member logs in with new username & password, then changes own password.
        alice = HubClient(base_url=self.hub_url, token="")
        alice.login("alice_new", "reset-password")
        self.assertEqual(alice.me()["server_uid"], self.uid)
        with self.assertRaises(HubClientError) as err:
            alice.request("POST", "/api/v1/hub/auth/password", body={"old_password": "wrong", "new_password": "new-password"})
        self.assertEqual(err.exception.status, 403)
        alice.request("POST", "/api/v1/hub/auth/password", body={"old_password": "reset-password", "new_password": "new-password"})

        # Owner filter narrows runs to the matching submitter.
        filtered = alice.request("GET", "/api/v1/hub/runs", query={"owner": "otheruser"})
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["runs"][0]["owner_name"], "otheruser")

        # Re-login succeeds with the self-updated password.
        alice2 = HubClient(base_url=self.hub_url, token="")
        alice2.login("alice_new", "new-password")
        self.assertEqual(alice2.me()["username"], "alice_new")

    def test_smart_cross_node_placement_preview_and_auto_submit(self):
        from rexp.hub.client import HubClient, HubClientError

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")
        admin.register_node(self.node_a["url"], self.node_a["token"])
        admin.register_node(self.node_b["url"], self.node_b["token"])

        member = HubClient(base_url=self.hub_url, token="")
        member.login(self.username, "member-secret")

        proj = Path(self.temp.name) / "auto_proj"
        (proj / "experiment").mkdir(parents=True)
        (proj / "configs").mkdir(parents=True)
        (proj / "experiment" / "experiment.py").write_text("class Experiment:\n    pass\n", encoding="utf-8")
        a100_cfg = proj / "configs" / "a100.yaml"
        a100_cfg.write_text(
            "experiment:\n"
            "  name: a100_job\n"
            "  description: 自动选机 A100 测试\n"
            "  total_samples: 2\n"
            "  resources:\n"
            "    accelerator_backend: cuda\n"
            "    gpu_count: 1\n"
            "    gpu_model: \"A100\"\n"
            "    min_vram_gb: 40\n",
            encoding="utf-8",
        )
        h100_cfg = proj / "configs" / "h100.yaml"
        h100_cfg.write_text(a100_cfg.read_text().replace("A100", "H100"), encoding="utf-8")

        orig_dispatch = http_api.NodeApi.dispatch

        def fake_dispatch(node_api_self, method, pathname, query, body):
            if pathname == "/api/v1/resources" and method == "GET":
                if node_api_self.paths.root.name == "gpu-node-a":
                    return {
                        "acceleratorBackend": "cuda",
                        "gpus": [
                            {"index": 0, "name": "NVIDIA GeForce RTX 4090", "usedMemory": 0.1, "totalMemory": 24.0},
                            {"index": 1, "name": "NVIDIA GeForce RTX 4090", "usedMemory": 0.1, "totalMemory": 24.0},
                        ],
                        "processes": [],
                    }
                return {
                    "acceleratorBackend": "cuda",
                    "gpus": [
                        {"index": 0, "name": "NVIDIA A100-SXM4-80GB", "usedMemory": 0.1, "totalMemory": 80.0},
                    ],
                    "processes": [],
                }
            return orig_dispatch(node_api_self, method, pathname, query, body)

        with mock.patch.object(http_api.NodeApi, "dispatch", fake_dispatch):
            preview = member.preview_placement(config_file=str(a100_cfg))
            self.assertEqual(preview["selected_node"], "gpu-node-b")
            self.assertEqual(preview["rejected"][0]["node_id"], "gpu-node-a")

            submitted = member.submit("auto", str(proj), str(a100_cfg))
            self.assertEqual(submitted["selected_node"], "gpu-node-b")
            self.assertEqual(submitted["owner_name"], self.username)

            with self.assertRaises(HubClientError) as err:
                member.submit("auto", str(proj), str(h100_cfg))
            self.assertEqual(err.exception.status, 422)

    def test_hub_results_read_file_and_remote_evaluate_analyze(self):
        from rexp.hub.client import HubClient, HubClientError

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")
        admin.register_node(self.node_a["url"], self.node_a["token"])

        member = HubClient(base_url=self.hub_url, token="")
        member.login(self.username, "member-secret")

        proj = Path(self.temp.name) / "eval_proj"
        (proj / "experiment").mkdir(parents=True)
        (proj / "evaluation").mkdir(parents=True)
        (proj / "analysis").mkdir(parents=True)
        (proj / "configs").mkdir(parents=True)
        (proj / "experiment" / "experiment.py").write_text("class Experiment:\n    pass\n", encoding="utf-8")
        (proj / "evaluation" / "acc.py").write_text(
            "def evaluate(run_dir):\n    return {'acc': 0.9}\n",
            encoding="utf-8",
        )
        (proj / "analysis" / "report.py").write_text(
            "import json\nfrom pathlib import Path\n"
            "def analyze(run_dir):\n"
            "    out = {'ok': True}\n"
            "    (Path(run_dir) / 'analysis' / 'summary.json').write_text(json.dumps(out))\n"
            "    return out\n",
            encoding="utf-8",
        )
        cfg_file = proj / "configs" / "smoke.yaml"
        cfg_file.write_text(
            CONFIG + "  evaluation:\n    - acc\n  analysis:\n    - report\n",
            encoding="utf-8",
        )

        rec = member.submit("gpu-node-a", str(proj), str(cfg_file))
        run_id = rec["run_id"]
        # Calling evaluate before the run has executed returns a clear 400 error (not 500).
        with self.assertRaises(HubClientError) as pre_err:
            member.node_evaluate("gpu-node-a", run_id)
        self.assertEqual(pre_err.exception.status, 400)

        store = StateStore(self.node_a["paths"])
        try:
            store.update_run(run_id, status="COMPLETED", python_executable=sys.executable)
        finally:
            store.close()

        eval_res = member.node_evaluate("gpu-node-a", run_id)
        self.assertEqual(eval_res["acc"]["acc"], 0.9)
        ana_res = member.node_analyze("gpu-node-a", run_id)
        self.assertTrue(ana_res["report"]["ok"])

        results = member.node_run_results("gpu-node-a", run_id)
        self.assertEqual(results["evaluation_results"]["acc"]["acc"], 0.9)
        self.assertTrue(results["analysis_summaries"]["analysis/summary.json"]["ok"])

        metrics_file = member.node_read_file("gpu-node-a", run_id, "evaluation/metrics.json")
        self.assertIn("0.9", metrics_file["text"])

        # Foreign user cannot trigger evaluate/analyze on someone else's run.
        other_run = self._submit_run(self.node_a, self.uid + 100, "otheruser")
        with self.assertRaises(HubClientError) as err:
            member.node_evaluate("gpu-node-a", other_run["run_id"])
        self.assertEqual(err.exception.status, 403)

    def test_hub_tune_cluster_aggregation_charts_trials_and_owner_policy_toggle(self):
        from rexp.core.storage import write_json
        from rexp.hub.client import HubClient, HubClientError

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")
        admin.register_node(self.node_a["url"], self.node_a["token"])
        admin.register_node(self.node_b["url"], self.node_b["token"])

        member = HubClient(base_url=self.hub_url, token="")
        member.login(self.username, "member-secret")

        tune_yaml = (
            "experiment:\n"
            "  name: tune_demo\n"
            "  description: 多目标搜索工作台测试\n"
            "  total_samples: 10\n"
            "  resources:\n"
            "    gpu_count: 0\n"
            "    cpu_cores: 2\n"
            "    ram_gb: 2\n"
            "  tune:\n"
            "    num_samples: 4\n"
            "    max_concurrent_trials: 2\n"
            "    cpus_per_trial: 1\n"
            "    gpus_per_trial: 0\n"
            "    metrics:\n"
            "      acc: max\n"
            "      latency: min\n"
            "    metric_labels:\n"
            "      acc: 准确率\n"
            "      latency: 延迟\n"
            "    space:\n"
            "      lr:\n"
            "        type: choice\n"
            "        values: [0.001, 0.01]\n"
        )
        proj = Path(self.temp.name) / "tune_proj"
        (proj / "experiment").mkdir(parents=True)
        (proj / "configs").mkdir(parents=True)
        (proj / "experiment" / "trainable.py").write_text("def trainable(cfg):\n    return {'acc': 0.8, 'latency': 1.2}\n", encoding="utf-8")
        cfg_file = proj / "configs" / "tune.yaml"
        cfg_file.write_text(tune_yaml, encoding="utf-8")

        own_tune = member.submit("gpu-node-a", str(proj), str(cfg_file))
        run_id = own_tune["run_id"]

        # Seed two synthetic completed trials into metadata/tune.json to verify charts, trials, Pareto, and detail endpoints.
        meta_dir = self.node_a["paths"].run_dir_for(own_tune) / "metadata"
        snap = json.loads((meta_dir / "tune.json").read_text(encoding="utf-8"))
        snap["trials"] = [
            {
                "trial_id": "t_01",
                "status": "TERMINATED",
                "parameters": {"lr": 0.001},
                "metrics": {"acc": 0.85, "latency": 1.1, "samples_completed": 10},
                "history": [{"training_iteration": 1, "acc": 0.7, "latency": 1.3}, {"training_iteration": 2, "acc": 0.85, "latency": 1.1}],
                "submitted_at": "2026-12-10T01:00:00+00:00",
                "execution_started_at": "2026-12-10T01:00:02+00:00",
                "finished_at": "2026-12-10T01:00:10+00:00",
            },
            {
                "trial_id": "t_02",
                "status": "TERMINATED",
                "parameters": {"lr": 0.01},
                "metrics": {"acc": 0.91, "latency": 1.5, "samples_completed": 10},
                "history": [{"training_iteration": 1, "acc": 0.91, "latency": 1.5}],
                "submitted_at": "2026-12-10T01:00:05+00:00",
                "execution_started_at": "2026-12-10T01:00:06+00:00",
                "finished_at": "2026-12-10T01:00:12+00:00",
            },
        ]
        snap["pareto_trial_ids"] = ["t_01", "t_02"]
        snap["counts"] = {"TERMINATED": 2}
        write_json(meta_dir / "tune.json", snap)
        write_json(meta_dir / "tune-summary.json", {k: v for k, v in snap.items() if k != "trials"})

        # Seed a foreign user's Tune run on node B to test cluster aggregation & RBAC on policy toggle.
        other_tune = member.submit("gpu-node-b", str(proj), str(cfg_file))
        store_b = StateStore(self.node_b["paths"])
        try:
            store_b.update_run(other_tune["run_id"], owner_uid=self.uid + 200, owner_name="otherresearcher")
        finally:
            store_b.close()

        cluster = member.cluster_tune()
        self.assertEqual(cluster["total"], 2)
        mine_only = member.cluster_tune(mine=True)
        self.assertEqual(mine_only["total"], 1)
        self.assertEqual(mine_only["searches"][0]["run_id"], run_id)

        summary = member.node_tune_summary("gpu-node-a", run_id)
        self.assertTrue(summary["can_manage"])
        self.assertEqual(summary["counts"]["TERMINATED"], 2)

        trials = member.node_tune_trials("gpu-node-a", run_id, status="pareto")
        self.assertEqual(trials["total"], 2)

        charts = member.node_tune_charts("gpu-node-a", run_id, "acc")
        self.assertEqual(charts["analytics"]["successful"], 2)
        self.assertEqual(charts["analytics"]["best"]["metrics"]["acc"], 0.91)

        detail = member.node_tune_trial("gpu-node-a", run_id, "t_01")
        self.assertEqual(detail["trial"]["parameters"]["lr"], 0.001)

        # Owner CAN toggle yield_to_normal on their own search; CANNOT toggle on someone else's search.
        pol = member.node_tune_policy("gpu-node-a", run_id, True)
        self.assertTrue(pol["yield_to_normal"])
        self.assertEqual(pol["trial_priority"], 1)

        with self.assertRaises(HubClientError) as denied:
            member.node_tune_policy("gpu-node-b", other_tune["run_id"], True)
        self.assertEqual(denied.exception.status, 403)

        # Admin CAN toggle yield_to_normal on any user's search.
        admin_pol = admin.node_tune_policy("gpu-node-b", other_tune["run_id"], True)
        self.assertTrue(admin_pol["yield_to_normal"])

    def test_gpu_zero_utilization_stall_detector_flags_after_threshold_and_clears(self):
        store = HubStore(Path(self.temp.name) / "hub-stall")
        self.addCleanup(store.close)
        svc = HubService(store, stall_threshold_seconds=0.05)
        svc.register_node(None, api_url=self.node_a["url"], token=self.node_a["token"])

        stalled_snap = {
            "acceleratorBackend": "cuda",
            "gpus": [{"index": 0, "name": "RTX 4090", "utilization": 0.0, "usedMemory": 12.0, "totalMemory": 24.0}],
            "processes": [{"gpuIndex": 0, "pid": 4444, "username": "bob", "usedMemory": 12.0}],
        }
        active_snap = {
            "acceleratorBackend": "cuda",
            "gpus": [{"index": 0, "name": "RTX 4090", "utilization": 85.0, "usedMemory": 12.0, "totalMemory": 24.0}],
            "processes": [{"gpuIndex": 0, "pid": 4444, "username": "bob", "usedMemory": 12.0}],
        }

        with mock.patch("rexp.server.http_api.resource_snapshot", return_value=stalled_snap):
            first = svc.cluster_overview(force_refresh=True)
            self.assertFalse(first["nodes"][0]["resources"]["gpus"][0]["stalled"])
            time.sleep(0.08)
            # Clear NodeApi's 2s resource cache so fresh poll runs cleanly.
            second = svc.cluster_overview(force_refresh=True)
            gpu0 = second["nodes"][0]["resources"]["gpus"][0]
            self.assertTrue(gpu0["stalled"])
            self.assertGreaterEqual(gpu0["zeroUtilSeconds"], 0.05)

        # Once utilization rises > 0%, stall flag immediately clears.
        orig_dispatch = http_api.NodeApi.dispatch

        def active_dispatch(node_self, method, pathname, query, body):
            if pathname == "/api/v1/resources":
                return active_snap
            return orig_dispatch(node_self, method, pathname, query, body)

        with mock.patch.object(http_api.NodeApi, "dispatch", active_dispatch):
            third = svc.cluster_overview(force_refresh=True)
            gpu0_after = third["nodes"][0]["resources"]["gpus"][0]
            self.assertFalse(gpu0_after["stalled"])
            self.assertEqual(gpu0_after["zeroUtilSeconds"], 0)

    def test_per_user_notifications_test_button_and_owner_only_dispatch(self):
        from rexp.hub.client import HubClient, HubClientError

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")
        admin.register_node(self.node_a["url"], self.node_a["token"])

        # Create a second unrelated member to prove notifications are strictly owner-scoped.
        admin.create_user("bob_other", "bob-secret", role="member", server_username="bob_other")
        member = HubClient(base_url=self.hub_url, token="")
        member.login(self.username, "member-secret")
        bob = HubClient(base_url=self.hub_url, token="")
        bob.login("bob_other", "bob-secret")

        # Member cannot touch shared SMTP settings (403); admin can.
        with self.assertRaises(HubClientError) as err:
            member.request("POST", "/api/v1/hub/settings/smtp", body={"host": "smtp.example.com"})
        self.assertEqual(err.exception.status, 403)
        smtp = admin.request("POST", "/api/v1/hub/settings/smtp", body={
            "host": "smtp.example.com", "port": 465, "username": "bot@example.com", "password": "secret", "use_ssl": True,
        })
        self.assertTrue(smtp["has_password"])
        self.assertNotIn("password", smtp)

        # Save personal channels for member and bob.
        saved = member.request("POST", "/api/v1/hub/notifications/me", body={
            "channels": {
                "webhook": {"enabled": True, "webhook_url": "http://127.0.0.1:3000/member"},
                "bark": {"enabled": True, "server_url": "https://api.day.app", "device_key": "BARK_TEST_KEY"},
            }
        })
        self.assertTrue(saved["smtp_configured"])
        self.assertTrue(saved["channels"]["webhook"]["enabled"])
        bob.request("POST", "/api/v1/hub/notifications/me", body={
            "channels": {"webhook": {"enabled": True, "webhook_url": "http://127.0.0.1:9999/bob"}}
        })

        # Test button sends immediately to the requested channel.
        calls = []
        with mock.patch("rexp.hub.notifications._post_json", side_effect=lambda url, payload, **kw: calls.append((url, payload)) or {"code": 200}):
            res = member.request("POST", "/api/v1/hub/notifications/test", body={"channel": "webhook"})
            self.assertTrue(res["ok"])
            self.assertEqual(calls[-1][0], "http://127.0.0.1:3000/member")
            self.assertEqual(calls[-1][1]["source"], "rexp-hub")

        # Automatic transition RUNNING -> COMPLETED notifies ONLY the owner, never bob_other.
        run = self._submit_run(self.node_a, self.uid, self.username)
        store_a = StateStore(self.node_a["paths"])
        try:
            store_a.update_run(run["run_id"], status="RUNNING")
        finally:
            store_a.close()

        svc = self.hub_server._hub_service
        sent_to = []
        with mock.patch("rexp.hub.notifications.dispatch_user_notification", side_effect=lambda s, u, t, b: sent_to.append((u, t))):
            # First poll warms up state (no notification).
            svc.cluster_overview(force_refresh=True)
            self.assertEqual(sent_to, [])
            # Transition run to COMPLETED -> next poll notifies only self.username.
            store_a = StateStore(self.node_a["paths"])
            try:
                store_a.update_run(run["run_id"], status="COMPLETED")
            finally:
                store_a.close()
            svc.cluster_overview(force_refresh=True)
            deadline = time.time() + 2.0
            while not sent_to and time.time() < deadline:
                time.sleep(0.05)
        self.assertEqual([u for u, _ in sent_to], [self.username])
        self.assertIn(run["run_id"], sent_to[0][1])

    def test_personal_mcp_token_rotation_member_scope_and_revocation(self):
        from rexp.hub.client import HubClient, HubClientError

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")

        meta0 = admin.request("GET", "/api/v1/hub/auth/mcp-token")
        self.assertFalse(meta0["has_token"])

        # Minting an MCP token (even by admin) yields a member-scoped token and keeps Web session alive.
        tok1 = admin.request("POST", "/api/v1/hub/auth/mcp-token", body={"ttl_days": 90})
        self.assertEqual(tok1["role"], "member")
        self.assertTrue(admin.request("GET", "/api/v1/hub/auth/mcp-token")["has_token"])

        mcp_client1 = HubClient(base_url=self.hub_url, token=tok1["token"])
        self.assertEqual(mcp_client1.me()["role"], "member")
        # Member-scoped MCP token cannot access admin-only endpoints.
        with self.assertRaises(HubClientError) as err:
            mcp_client1.request("GET", "/api/v1/hub/users")
        self.assertEqual(err.exception.status, 403)

        # Rotating mints a new token, revokes the previous MCP token, and still keeps the admin Web session active.
        tok2 = admin.request("POST", "/api/v1/hub/auth/mcp-token", body={"ttl_days": 365})
        with self.assertRaises(HubClientError) as err1:
            mcp_client1.me()
        self.assertEqual(err1.exception.status, 401)
        self.assertEqual(admin.me()["role"], "admin")
        mcp_client2 = HubClient(base_url=self.hub_url, token=tok2["token"])
        self.assertEqual(mcp_client2.me()["username"], "labadmin")

        # Explicit revocation disables the MCP token immediately.
        admin.request("POST", "/api/v1/hub/auth/mcp-token", body={"action": "revoke"})
        self.assertFalse(admin.request("GET", "/api/v1/hub/auth/mcp-token")["has_token"])
        with self.assertRaises(HubClientError) as err2:
            mcp_client2.me()
        self.assertEqual(err2.exception.status, 401)

        # Admin can toggle persistent scheduler auto_start on a registered node.
        admin.register_node(self.node_a["url"], self.node_a["token"])
        s0 = admin.request("GET", "/api/v1/hub/nodes/gpu-node-a/scheduler")
        self.assertFalse(s0["auto_start"])
        s1 = admin.request("POST", "/api/v1/hub/nodes/gpu-node-a/scheduler", body={"action": "autostart", "enabled": True})
        self.assertTrue(s1["auto_start"])
        self.assertTrue(admin.request("GET", "/api/v1/hub/nodes/gpu-node-a/scheduler")["auto_start"])
        s2 = admin.request("POST", "/api/v1/hub/nodes/gpu-node-a/scheduler", body={"action": "autostart", "enabled": False})
        self.assertFalse(s2["auto_start"])

    def test_cloud_container_logical_isolation_and_managed_ssh_tunnel(self):
        from rexp.hub.client import HubClient, HubClientError
        from rexp.hub.service import HubService
        from rexp.hub.ssh_tunnel import parse_ssh_command
        from rexp.server.http_api import make_server

        # 1. Validate safe SSH command parser (AutoDL / jump host formats) & reject unsafe options.
        parsed = parse_ssh_command("ssh -p 27395 -l root 198.51.100.42")
        self.assertEqual(parsed["target"], "198.51.100.42")
        self.assertEqual(parsed["login_user"], "root")
        self.assertEqual(parsed["port"], 27395)
        parsed_j = parse_ssh_command("ssh -J 198.51.100.10:2234 10.0.0.8")
        self.assertEqual(parsed_j["jump"], "198.51.100.10:2234")
        with self.assertRaises(ValueError):
            parse_ssh_command("ssh -o ProxyCommand=evil 198.51.100.42")

        # 2. Spin up a cloud_container node (single container OS user, no Linux accounts for alice/bob).
        cloud_root = Path(self.temp.name) / "cloud-autodl-node"
        cloud_paths = init_platform(cloud_root, node_id="autodl-4090")
        c_store = StateStore(cloud_paths)
        try:
            c_store.upsert_node(
                node_id="autodl-4090",
                cpu_cores=8,
                ram_gb=32,
                gpu_count=1,
                gpu_name="NVIDIA GeForce RTX 4090",
                gpu_vram_mb=24576,
                gpu_devices=json.dumps([{"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_mb": 24576, "uuid": "GPU-cloud-0"}]),
                accelerator_backend="cuda",
            )
            c_store.set_env_cache("default", python=sys.executable, cuda_available=1)
        finally:
            c_store.close()
        cloud_reg = lab.initialize(cloud_paths, str(cloud_root / "control.sock"), cloud_container=True)
        cloud_srv = make_server(cloud_paths, "127.0.0.1", 0, scheduler_controller=lab.EmbeddedSchedulerController(cloud_paths))
        self.addCleanup(cloud_srv.server_close)
        self.addCleanup(cloud_srv.shutdown)
        threading.Thread(target=cloud_srv.serve_forever, daemon=True).start()
        cloud_port = cloud_srv.server_port

        # 3. Mock SSH tunnel worker to forward a local tunnel port -> cloud_port, then onboard via ssh_command + connection_code.
        import socket as _sock

        def _fake_tcp_proxy(listen_port: int, dest_port: int, stop_ev: threading.Event):
            srv = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
            srv.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", listen_port))
            srv.listen(16)
            srv.settimeout(0.2)

            def _pipe(src, dst):
                try:
                    while True:
                        chunk = src.recv(16384)
                        if not chunk:
                            break
                        dst.sendall(chunk)
                except OSError:
                    pass
                finally:
                    try:
                        dst.shutdown(_sock.SHUT_WR)
                    except OSError:
                        pass
                    try:
                        src.close()
                    except OSError:
                        pass

            try:
                while not stop_ev.is_set():
                    try:
                        cli, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    up = _sock.create_connection(("127.0.0.1", dest_port), timeout=3.0)
                    t1 = threading.Thread(target=_pipe, args=(cli, up), daemon=True)
                    t2 = threading.Thread(target=_pipe, args=(up, cli), daemon=True)
                    t1.start(); t2.start()
            finally:
                srv.close()

        class _FakeProc:
            def __init__(self, local_port: int, dest_port: int):
                self._stop = threading.Event()
                self.returncode = None
                self.stderr = None
                self._t = threading.Thread(target=_fake_tcp_proxy, args=(local_port, dest_port, self._stop), daemon=True)
                self._t.start()

            def poll(self):
                return self.returncode

            def terminate(self):
                self._stop.set()
                self.returncode = 0

            def wait(self, timeout=None):
                self._t.join(timeout=timeout)
                return 0

            def kill(self):
                self.terminate()

        admin = HubClient(base_url=self.hub_url, token="")
        admin.login("labadmin", "admin-secret")
        # Create two Hub members whose names do NOT exist as Linux OS users on this machine!
        admin.request("POST", "/api/v1/hub/users", body={"username": "alice_cloud", "password": "alice-password", "role": "member"})
        admin.request("POST", "/api/v1/hub/users", body={"username": "bob_cloud", "password": "bob-password", "role": "member"})

        conn_code = HubService.encode_node_connection_code(
            api_url=f"http://127.0.0.1:{cloud_port}",
            token=cloud_reg["token"],
            node_id="autodl-4090",
            description="AutoDL rented 4090",
        )

        with mock.patch("rexp.hub.ssh_tunnel.SshTunnelManager._find_ssh_bin", return_value="/usr/bin/ssh"), \
                mock.patch("rexp.hub.ssh_tunnel._TunnelWorker._spawn", autospec=True, side_effect=lambda worker: _FakeProc(worker.local_port, worker.remote_port)):
            added = admin.request("POST", "/api/v1/hub/nodes", body={
                "connection_code": conn_code,
                "ssh_command": "ssh -p 27395 -l root 198.51.100.42",
                "ssh_password": "autodl-secret-pass",
            })
            self.assertEqual(added["node_id"], "autodl-4090")
            self.assertTrue(added["ssh_tunnel"]["connected"])
            self.assertNotEqual(added["ssh_tunnel"]["local_port"], cloud_port)

            ov = admin.request("GET", "/api/v1/hub/overview", query={"fresh": "1"})
            c_node = next(n for n in ov["nodes"] if n["node_id"] == "autodl-4090")
            self.assertTrue(c_node["online"])
            self.assertTrue(c_node["info"]["cloud_container"])
            self.assertTrue(c_node["ssh_tunnel"]["connected"])

            # Alice and Bob submit experiments to the shared cloud container without needing Linux accounts!
            proj = Path(self.temp.name) / "cloud_proj"
            (proj / "experiment").mkdir(parents=True)
            (proj / "configs").mkdir(parents=True)
            (proj / "experiment" / "experiment.py").write_text("class Experiment:\n    pass\n", encoding="utf-8")
            cfg_file = proj / "configs" / "smoke.yaml"
            cfg_file.write_text(CONFIG, encoding="utf-8")

            alice = HubClient(base_url=self.hub_url, token="")
            alice.login("alice_cloud", "alice-password")
            bob = HubClient(base_url=self.hub_url, token="")
            bob.login("bob_cloud", "bob-password")

            r_alice = alice.submit("autodl-4090", str(proj), str(cfg_file))
            r_bob = bob.submit("autodl-4090", str(proj), str(cfg_file))
            self.assertEqual(r_alice["owner_name"], "alice_cloud")
            self.assertEqual(r_bob["owner_name"], "bob_cloud")
            self.assertIn("/users/alice_cloud/rexp/runs/", r_alice["run_dir"])
            self.assertIn("/users/bob_cloud/rexp/runs/", r_bob["run_dir"])

            # Alice sees only her own run with mine=True and CANNOT cancel Bob's run (403)!
            alice_mine = alice.cluster_runs(mine=True)
            self.assertEqual([r["run_id"] for r in alice_mine["runs"]], [r_alice["run_id"]])
            with self.assertRaises(HubClientError) as err:
                alice.node_run_action("autodl-4090", r_bob["run_id"], "cancel", confirm=True)
            self.assertEqual(err.exception.status, 403)

            # Admin can query saved node deployment commands, override root_dir, and run remote SSH upgrade.
            dep0 = admin.request("GET", "/api/v1/hub/nodes/autodl-4090/deploy")
            self.assertEqual(dep0["upgrade_command"], "/opt/rexp-lab/runtime/bin/rexp api upgrade")
            self.assertEqual(dep0["restart_command"], "/opt/rexp-lab/runtime/bin/rexp api restart")
            self.assertTrue(dep0["ssh_tunnel"]["enabled"])
            self.assertTrue(dep0["ssh_tunnel"]["has_password"])
            # Updating SSH command (e.g. refreshed jump token or new port) reconnects tunnel in place without re-onboarding.
            reconn = admin.request("POST", "/api/v1/hub/nodes/autodl-4090/deploy", body={
                "remote_action": "reconnect_ssh",
                "ssh_command": "ssh -p 29999 -l root 198.51.100.42",
            })
            self.assertTrue(reconn["spec"]["ssh_tunnel"]["connected"])
            self.assertIn("29999", reconn["spec"]["ssh_tunnel"]["ssh_command"])
            dep = admin.request("GET", "/api/v1/hub/nodes/autodl-4090/deploy", query={"root_dir": "/workspace/rexp-lab"})
            self.assertTrue(dep["has_ssh_tunnel"])
            self.assertTrue(dep["cloud_container"])
            self.assertEqual(dep["upgrade_command"], "/opt/rexp-lab/runtime/bin/rexp api upgrade --root /workspace/rexp-lab")
            with mock.patch("rexp.hub.ssh_tunnel.SshTunnelManager.run_remote_script", return_value={"ok": True, "returncode": 0, "stdout": "Upgraded ok", "stderr": ""}):
                up_res = admin.request("POST", "/api/v1/hub/nodes/autodl-4090/deploy", body={
                    "remote_action": "upgrade",
                    "root_dir": "/workspace/rexp-lab",
                    "description": "Updated AutoDL 4090",
                })
                self.assertTrue(up_res["ok"])
                self.assertEqual(up_res["spec"]["description"], "Updated AutoDL 4090")

            # Removing the rented cloud node automatically tears down the managed SSH tunnel.
            admin.request("DELETE", "/api/v1/hub/nodes/autodl-4090")
            self.assertIsNone(self.hub_server._hub_service.tunnels.tunnel_status("autodl-4090"))
