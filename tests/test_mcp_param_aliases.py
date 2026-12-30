"""Tests for systematic MCP camelCase <-> snake_case parameter normalization & 32-tool parity."""
from __future__ import annotations

import asyncio
import base64
import json
from typing import Any
import unittest
from unittest import mock

from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import AuthContext
from rexp.hub.mcp import build_hub_mcp
from rexp.hub.plugins.modules.ai_mcp import (
    JSONRPC_INVALID_PARAMS,
    MCP_TOOL_SPECS,
    _TOOLS_BY_NAME,
    normalize_mcp_tool_arguments,
    normalize_tool_arguments,
    validate_mcp_tool_arguments,
)


class TestMcpParameterNormalization(unittest.TestCase):
    def test_schema_driven_bidirectional_aliases(self) -> None:
        sid = "a" * 64
        norm, err = normalize_mcp_tool_arguments(
            "slurm_submit_job",
            {
                "name": "camel-job",
                "command": "python run.py",
                "stageId": sid,
                "stageTargetDir": "/tmp/dlm_stage",
                "gpuCount": 2,
                "gpuType": "rtx4090",
                "memMb": 16384,
                "timeLimit": "02:00:00",
                "candidateNodes": ["node-flagship"],
                "containerImage": "nvcr.io/nvidia/pytorch:25.01-py3",
                "containerMounts": ["/mnt/zone-shared:/data:ro"],
                "containerWorkdir": "/workspace",
                "containerWritable": True,
                "containerRemapRoot": True,
                "containerName": "dev-ct",
                "containerSave": "/mnt/zone-shared/images/out.sqsh",
                "containerMountHome": False,
            },
        )
        self.assertIsNone(err)
        self.assertEqual(norm["stage_id"], sid)
        self.assertEqual(norm["stage_target_dir"], "/tmp/dlm_stage")
        self.assertEqual(norm["gpu_count"], 2)
        self.assertEqual(norm["gpu_type"], "rtx4090")
        self.assertEqual(norm["mem_mb"], 16384)
        self.assertEqual(norm["time_limit"], "02:00:00")
        self.assertEqual(norm["candidate_nodes"], ["node-flagship"])
        self.assertEqual(norm["container_image"], "nvcr.io/nvidia/pytorch:25.01-py3")
        self.assertEqual(norm["container_mounts"], ["/mnt/zone-shared:/data:ro"])
        self.assertEqual(norm["container_workdir"], "/workspace")
        self.assertTrue(norm["container_writable"])
        self.assertTrue(norm["container_remap_root"])
        self.assertEqual(norm["container_name"], "dev-ct")
        self.assertEqual(norm["container_save"], "/mnt/zone-shared/images/out.sqsh")
        self.assertIs(norm["container_mount_home"], False)
        norm_checked, val_ok_err = validate_mcp_tool_arguments("slurm_submit_job", norm)
        self.assertIsNone(val_ok_err)
        self.assertEqual(norm_checked, norm)

        # snake_case -> camelCase for tools with camelCase canonical keys
        b64 = base64.b64encode(b"print('ok')\n").decode("ascii")
        norm_st, err_st = normalize_mcp_tool_arguments(
            "slurm_stage_files",
            {
                "files": [{"path": "train.py", "content_base64": b64}],
                "ttl_seconds": 3600,
            },
        )
        self.assertIsNone(err_st)
        self.assertEqual(norm_st["ttlSeconds"], 3600)
        self.assertEqual(norm_st["files"][0]["contentBase64"], b64)
        self.assertNotIn("content_base64", norm_st["files"][0])

        norm_wait, err_wait = normalize_mcp_tool_arguments(
            "slurm_wait_jobs",
            {"jobIds": ["101"], "timeoutSeconds": 30, "pollIntervalSeconds": 2},
        )
        self.assertIsNone(err_wait)
        self.assertEqual(norm_wait["job_ids"], ["101"])
        self.assertEqual(norm_wait["timeout_seconds"], 30)
        self.assertEqual(norm_wait["poll_interval_seconds"], 2)

        norm_imp, err_imp = normalize_mcp_tool_arguments(
            "slurm_import_container_image",
            {"image": "ubuntu:22.04", "targetDir": "/mnt/zone-shared/images"},
        )
        self.assertIsNone(err_imp)
        self.assertEqual(norm_imp["target_dir"], "/mnt/zone-shared/images")

        norm_sc, err_sc = normalize_mcp_tool_arguments(
            "scnet_hpc_submit",
            {
                "cluster_id": "mock-bw1000",
                "queue": "kshdnormal",
                "cmd": "echo hi",
                "work_dir": "/public/home/u",
                "job_name": "test",
                "wall_time": "01:00:00",
                "allow_low_ppn": True,
            },
        )
        self.assertIsNone(err_sc)
        self.assertEqual(norm_sc["clusterId"], "mock-bw1000")
        self.assertEqual(norm_sc["workDir"], "/public/home/u")
        self.assertEqual(norm_sc["jobName"], "test")
        self.assertEqual(norm_sc["wallTime"], "01:00:00")
        self.assertTrue(norm_sc["allowLowPpn"])

    def test_conflicting_duplicates_and_unknown_params_fail(self) -> None:
        spec = _TOOLS_BY_NAME["slurm_submit_job"]
        # Conflicting duplicate -> clear error
        _, err = normalize_tool_arguments(
            spec,
            {"name": "dup", "stage_id": "a" * 64, "stageId": "b" * 64},
        )
        self.assertIsNotNone(err)
        self.assertIn("Conflicting duplicate parameters", err or "")

        # Bool vs int conflict (True == 1 in Python!)
        _, err_bi = normalize_tool_arguments(
            spec,
            {"name": "dup-bi", "container_writable": True, "containerWritable": 1},
        )
        self.assertIsNotNone(err_bi)
        self.assertIn("Conflicting duplicate parameters", err_bi or "")

        # Identical duplicate -> cleanly deduplicated
        norm_ok, err_ok = normalize_tool_arguments(
            spec,
            {"name": "same", "stage_id": "a" * 64, "stageId": "a" * 64},
        )
        self.assertIsNone(err_ok)
        self.assertEqual(norm_ok["stage_id"], "a" * 64)

        # P2-1: Identical inline_files + inlineFiles with content_base64 must NOT false-conflict
        b64 = base64.b64encode(b"print('same')\n").decode("ascii")
        norm_files_same, err_files_same = normalize_tool_arguments(
            spec,
            {
                "name": "same-files",
                "inline_files": [{"path": "a.py", "content_base64": b64}],
                "inlineFiles": [{"path": "a.py", "content_base64": b64}],
            },
        )
        self.assertIsNone(err_files_same)
        self.assertEqual(norm_files_same["inline_files"], [{"path": "a.py", "contentBase64": b64}])

        norm_files_mixed, err_files_mixed = normalize_tool_arguments(
            spec,
            {
                "name": "same-files-mixed",
                "inline_files": [{"path": "a.py", "content_base64": b64}],
                "inlineFiles": [{"path": "a.py", "contentBase64": b64}],
            },
        )
        self.assertIsNone(err_files_mixed)
        self.assertEqual(norm_files_mixed["inline_files"], [{"path": "a.py", "contentBase64": b64}])

        _, err_files_diff = normalize_tool_arguments(
            spec,
            {
                "name": "diff-files",
                "inline_files": [{"path": "a.py", "content_base64": b64}],
                "inlineFiles": [{"path": "a.py", "contentBase64": base64.b64encode(b"diff").decode("ascii")}],
            },
        )
        self.assertIsNotNone(err_files_diff)
        self.assertIn("Conflicting duplicate parameters", err_files_diff or "")

        # Genuinely unknown parameter still fails validation
        norm_bad, val_err = validate_mcp_tool_arguments(
            "slurm_submit_job",
            {"name": "bad", "command": "echo hi", "totallyUnknownField": 123},
        )
        self.assertIsNone(norm_bad)
        self.assertIsNotNone(val_err)
        self.assertIn("Unknown parameter(s)", val_err or "")
        self.assertIn("totallyUnknownField", val_err or "")

    def test_stdlib_mcp_roundtrip_stage_camel_submit_and_errors(self) -> None:
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        writer = AuthContext(user_id="u1", name="alice", role="writer")
        try:
            router = kernel.router
            self.assertEqual(len(MCP_TOOL_SPECS), 32)
            self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "read"), 15)
            self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "write"), 11)
            self.assertEqual(sum(1 for s in MCP_TOOL_SPECS if s["access"] == "admin"), 6)

            def _rpc(payload: dict) -> dict:
                _, resp = router.dispatch("POST", "/mcp", body=payload, user=writer)
                return resp.body if hasattr(resp, "body") else resp

            # 1. Stage files using snake_case ttl_seconds & content_base64
            b64 = base64.b64encode(b"print('from-camel-roundtrip')\n").decode("ascii")
            stage_rpc = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_stage_files",
                        "arguments": {
                            "files": [{"path": "run.py", "content_base64": b64}],
                            "ttl_seconds": 600,
                        },
                    },
                }
            )
            self.assertNotIn("error", stage_rpc)
            stage_data = json.loads(stage_rpc["result"]["content"][0]["text"])
            self.assertTrue(stage_data["ok"])
            stage_id = stage_data["stageId"]

            # 2. Submit job passing camelCase stageId + stageTargetDir + containerImage (real production bug!)
            sub_rpc = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "prod-camel-repro",
                            "command": "python run.py",
                            "nodelist": ["node-flagship"],
                            "workdir": "/tmp/dlm_stage",
                            "stageId": stage_id,
                            "stageTargetDir": "/tmp/dlm_stage",
                            "containerImage": "nvcr.io/nvidia/pytorch:25.01-py3",
                            "containerWritable": True,
                        },
                    },
                }
            )
            self.assertNotIn("error", sub_rpc)
            self.assertFalse(sub_rpc["result"]["isError"], sub_rpc)
            sub_data = json.loads(sub_rpc["result"]["content"][0]["text"])
            self.assertTrue(sub_data["ok"])
            self.assertEqual(sub_data["details"]["stageId"], stage_id)
            self.assertEqual(sub_data["details"]["container"]["image"], "nvcr.io/nvidia/pytorch:25.01-py3")

            # 3. Conflicting duplicate parameters -> JSON-RPC -32602
            dup_rpc = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "conflict",
                            "command": "echo hi",
                            "stageId": stage_id,
                            "stage_id": "b" * 64,
                        },
                    },
                }
            )
            self.assertIn("error", dup_rpc)
            self.assertEqual(dup_rpc["error"]["code"], JSONRPC_INVALID_PARAMS)
            self.assertIn("Conflicting duplicate", dup_rpc["error"]["message"])

            # 4. Genuinely unknown parameter -> JSON-RPC -32602
            unk_rpc = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "unknown-arg",
                            "command": "echo hi",
                            "bogusArg": True,
                        },
                    },
                }
            )
            self.assertIn("error", unk_rpc)
            self.assertEqual(unk_rpc["error"]["code"], JSONRPC_INVALID_PARAMS)
            self.assertIn("Unknown parameter(s)", unk_rpc["error"]["message"])

            # 5. New MCP container tools work via stdlib /mcp
            ct_rpc = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "slurm_container_images", "arguments": {}},
                }
            )
            self.assertFalse(ct_rpc["result"]["isError"], ct_rpc)
            ct_data = json.loads(ct_rpc["result"]["content"][0]["text"])
            self.assertTrue(ct_data["available"])
            self.assertIn("node-flagship", ct_data["supportedNodes"])

            imp_rpc = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_import_container_image",
                        "arguments": {
                            "image": "ubuntu:22.04",
                            "targetDir": "/mnt/zone-shared/images",
                            "node": "node-flagship",
                        },
                    },
                }
            )
            self.assertFalse(imp_rpc["result"]["isError"], imp_rpc)
            imp_data = json.loads(imp_rpc["result"]["content"][0]["text"])
            self.assertTrue(imp_data["ok"])
            self.assertEqual(imp_data["outputPath"], "/mnt/zone-shared/images/ubuntu-22.04.sqsh")

            # 6. /api/ai/config & /api/ai/skill report 32 tools
            _, ai_cfg = router.dispatch("GET", "/api/ai/config", user=writer)
            self.assertEqual(ai_cfg["toolsCount"], 32)
            _, skill = router.dispatch("GET", "/api/ai/skill", query={"format": "json"}, user=writer)
            self.assertIn("Available MCP Tools (32)", skill["markdown"])
            self.assertIn("slurm_container_images", skill["markdown"])
            self.assertIn("slurm_import_container_image", skill["markdown"])
        finally:
            kernel.stop()

    def test_asgi_fastmcp_parity_and_camel_normalization(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from rexp.hub.asgi import create_hub_asgi_app
        except ImportError:
            self.skipTest("fastapi/mcp optional dependencies not installed")

        app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        with TestClient(app) as client:
            r_list = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers=headers,
            )
            self.assertEqual(r_list.status_code, 200, r_list.text)
            tools = r_list.json()["result"]["tools"]
            self.assertEqual(len(tools), 32)

            # Stage files with snake_case ttl_seconds
            r_stage = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_stage_files",
                        "arguments": {
                            "files": [{"path": "app.py", "content": "print(42)\n"}],
                            "ttl_seconds": 600,
                        },
                    },
                },
                headers=headers,
            )
            self.assertEqual(r_stage.status_code, 200, r_stage.text)
            stage_payload = json.loads(r_stage.json()["result"]["content"][0]["text"])
            self.assertTrue(stage_payload["ok"])
            stage_id = stage_payload["stageId"]

            # Submit using camelCase stageId + stageTargetDir + containerImage on ASGI FastMCP!
            r_sub = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "asgi-camel-job",
                            "command": "python app.py",
                            "nodelist": ["node-flagship"],
                            "stageId": stage_id,
                            "stageTargetDir": "/tmp/asgi_stage",
                            "containerImage": "ubuntu:22.04",
                        },
                    },
                },
                headers=headers,
            )
            self.assertEqual(r_sub.status_code, 200, r_sub.text)
            sub_doc = r_sub.json()
            self.assertNotIn("error", sub_doc)
            self.assertFalse(sub_doc["result"]["isError"], sub_doc)
            sub_data = json.loads(sub_doc["result"]["content"][0]["text"])
            self.assertTrue(sub_data["ok"])
            self.assertEqual(sub_data["details"]["container"]["image"], "ubuntu:22.04")

            # Conflicting duplicate -> -32602 on ASGI too
            r_dup = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "asgi-dup",
                            "command": "echo hi",
                            "stageId": stage_id,
                            "stage_id": "c" * 64,
                        },
                    },
                },
                headers=headers,
            )
            self.assertEqual(r_dup.status_code, 200)
            self.assertEqual(r_dup.json()["error"]["code"], JSONRPC_INVALID_PARAMS)

            # Genuinely unknown param -> -32602 on ASGI too
            r_unk = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "slurm_submit_job",
                        "arguments": {
                            "name": "asgi-unk",
                            "command": "echo hi",
                            "totallyBogus": 1,
                        },
                    },
                },
                headers=headers,
            )
            self.assertEqual(r_unk.status_code, 200)
            self.assertEqual(r_unk.json()["error"]["code"], JSONRPC_INVALID_PARAMS)

            # P2-4: JSON-RPC batch errors preserve JSON-RPC batch response array semantics
            r_batch = client.post(
                "/mcp",
                json=[
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_submit_job",
                            "arguments": {"name": "b1", "command": "echo 1", "bogusOne": 1},
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_submit_job",
                            "arguments": {"name": "b2", "command": "echo 2", "stageId": stage_id, "stage_id": "d" * 64},
                        },
                    },
                ],
                headers=headers,
            )
            self.assertEqual(r_batch.status_code, 200, r_batch.text)
            batch_resp = r_batch.json()
            self.assertIsInstance(batch_resp, list)
            self.assertEqual(len(batch_resp), 2)
            self.assertEqual([item["id"] for item in batch_resp], [10, 11])
            self.assertTrue(all(item["error"]["code"] == JSONRPC_INVALID_PARAMS for item in batch_resp))

            # P2-4: Content-Length in forwarded scope matches mutated body length when camelCase alias is rewritten
            from mcp.server.fastmcp import FastMCP as _FastMCP

            recorded_fwd: list[tuple[int | None, int]] = []
            orig_streamable_http_app = _FastMCP.streamable_http_app

            def _wrapped_streamable_http_app(self_fmcp: Any) -> Any:
                inner_app = orig_streamable_http_app(self_fmcp)

                async def _spy_app(scope: Any, receive: Any, send: Any) -> None:
                    cl_hdr: int | None = None
                    for hk, hv in scope.get("headers") or []:
                        if hk.lower() == b"content-length":
                            cl_hdr = int(hv.decode("ascii"))
                    chunks: list[bytes] = []

                    async def _spy_receive() -> Any:
                        msg = await receive()
                        if msg.get("type") == "http.request" and msg.get("body"):
                            chunks.append(msg["body"])
                        return msg

                    await inner_app(scope, _spy_receive, send)
                    recorded_fwd.append((cl_hdr, len(b"".join(chunks))))

                return _spy_app

            with mock.patch.object(_FastMCP, "streamable_http_app", _wrapped_streamable_http_app):
                spy_asgi_app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
                with TestClient(spy_asgi_app) as spy_client:
                    # "minFreeVramGb" (13 chars) -> "min_free_vram_gb" (16 chars): body grows by 3 bytes!
                    r_alias_cl = spy_client.post(
                        "/mcp",
                        json={
                            "jsonrpc": "2.0",
                            "id": 12,
                            "method": "tools/call",
                            "params": {
                                "name": "monitor_snapshot",
                                "arguments": {"minFreeVramGb": 0},
                            },
                        },
                        headers=headers,
                    )
                    self.assertEqual(r_alias_cl.status_code, 200, r_alias_cl.text)
                    self.assertFalse(r_alias_cl.json()["result"]["isError"])
            self.assertEqual(len(recorded_fwd), 1)
            fwd_cl, fwd_body_len = recorded_fwd[0]
            self.assertEqual(fwd_cl, fwd_body_len)

    def test_stdio_fastmcp_32_tools_and_unknown_param_guard(self) -> None:
        from mcp.server.fastmcp.exceptions import ToolError

        stdio = build_hub_mcp(base_url="http://127.0.0.1:8800", include_legacy=False)
        tools = asyncio.run(stdio.list_tools())
        self.assertEqual({t.name for t in tools}, {s["name"] for s in MCP_TOOL_SPECS})
        self.assertEqual(len(tools), 32)

        with self.assertRaises(ToolError) as cm_unk:
            asyncio.run(stdio.call_tool("slurm_submit_job", {"name": "x", "command": "echo 1", "bogusParam": 1}))
        self.assertIn("Unknown parameter(s)", str(cm_unk.exception))

        with self.assertRaises(ToolError) as cm_dup:
            asyncio.run(
                stdio.call_tool(
                    "slurm_submit_job",
                    {"name": "x", "command": "echo 1", "stageId": "a" * 64, "stage_id": "b" * 64},
                )
            )
        self.assertIn("Conflicting duplicate", str(cm_dup.exception))


if __name__ == "__main__":
    unittest.main()
