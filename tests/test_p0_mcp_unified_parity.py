"""Regression tests for P0-6 & P1-6: Unified Single-Source-of-Truth 3-Transport MCP Architecture."""
from __future__ import annotations

import asyncio
import json
from typing import Any
import unittest
from unittest import mock

from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import AuthContext
from rexp.hub.mcp import build_hub_mcp
from rexp.hub.plugins.modules.ai_mcp import (
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    MCP_TOOL_SPECS,
    _MAX_BATCH_SIZE,
    _TOOLS_BY_NAME,
    _build_property_alias_map,
    get_mcp_tool_input_schema,
    validate_mcp_tool_arguments,
)


class TestP0McpUnifiedParity(unittest.TestCase):
    def test_single_casing_input_schema_parity_across_all_3_transports(self) -> None:
        """All 32 tools advertise clean single-casing canonical inputSchema with 1:1 parity across stdlib, ASGI, and stdio."""
        from contextvars import ContextVar
        from rexp.hub.asgi import build_kernel_fastmcp

        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        writer = AuthContext(user_id="alice", name="Alice", role="writer")
        try:
            _, resp = kernel.router.dispatch(
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                user=writer,
            )
            http_tools = {t["name"]: t for t in resp.body["result"]["tools"]}

            asgi_fm = build_kernel_fastmcp(
                kernel,
                auth_context_var=ContextVar("p0_parity_auth", default=None),
            )
            asgi_tools = {t.name: t for t in asyncio.run(asgi_fm.list_tools())}

            stdio_fm = build_hub_mcp(base_url="http://127.0.0.1:8800", include_legacy=False)
            stdio_tools = {t.name: t for t in asyncio.run(stdio_fm.list_tools())}

            expected_names = {s["name"] for s in MCP_TOOL_SPECS}
            self.assertEqual(len(expected_names), 32)
            self.assertEqual(set(http_tools.keys()), expected_names)
            self.assertEqual(set(asgi_tools.keys()), expected_names)
            self.assertEqual(set(stdio_tools.keys()), expected_names)

            for spec in MCP_TOOL_SPECS:
                tname = spec["name"]
                canonical_schema = spec["inputSchema"]
                props = canonical_schema.get("properties") or {}
                req = canonical_schema.get("required") or []

                # Every required property exists in canonical properties, and no synthetic aliases exist
                for rkey in req:
                    self.assertIn(rkey, props, f"{tname}: required key '{rkey}' missing from properties")
                alias_map = _build_property_alias_map(props)
                synthetic_aliases = {k for k, v in alias_map.items() if k != v}
                schema_out = get_mcp_tool_input_schema(tname)
                out_props = schema_out.get("properties") or {}
                self.assertEqual(set(out_props.keys()), set(props.keys()), f"{tname}: alias leaked into inputSchema")
                self.assertFalse(synthetic_aliases & set(out_props.keys()), f"{tname}: synthetic alias in properties")
                self.assertIs(schema_out.get("additionalProperties"), False)

                # Exact equality across all 3 transports
                self.assertEqual(http_tools[tname]["inputSchema"], canonical_schema, f"{tname}: HTTP schema drift")
                self.assertEqual(asgi_tools[tname].inputSchema, canonical_schema, f"{tname}: ASGI schema drift")
                self.assertEqual(stdio_tools[tname].inputSchema, canonical_schema, f"{tname}: Stdio schema drift")
                self.assertEqual(http_tools[tname]["description"], spec["description"])
                self.assertEqual(asgi_tools[tname].description, spec["description"])
                self.assertEqual(stdio_tools[tname].description, spec["description"])
        finally:
            kernel.stop()

    def test_strict_validation_rejects_bool_as_int_or_number_and_str_coercion_uniformly(self) -> None:
        """bool is NEVER accepted for int/number and str is NEVER coerced to int/bool across stdlib, ASGI, and stdio."""
        from fastapi.testclient import TestClient
        from mcp.server.fastmcp.exceptions import ToolError
        from rexp.hub.asgi import create_hub_asgi_app

        bad_cases: list[tuple[str, dict[str, Any], str]] = [
            ("slurm_job_logs", {"job_id": "101", "lines": True}, "integer"),
            ("slurm_job_logs", {"job_id": "101", "lines": False}, "integer"),
            ("slurm_job_logs", {"job_id": "101", "lines": "200"}, "integer"),
            ("slurm_job_logs", {"job_id": "101", "lines": 0}, ">= 1"),
            ("slurm_job_logs", {"job_id": "101", "stream": "both"}, "one of"),
            ("slurm_drain_gpu", {"node": "node-flagship", "gpu_index": True}, "integer"),
            ("slurm_drain_gpu", {"node": "node-flagship", "gpu_index": "0"}, "integer"),
            ("monitor_snapshot", {"min_free_vram_gb": True}, "number"),
            ("monitor_snapshot", {"min_free_vram_gb": "16"}, "number"),
            ("monitor_snapshot", {"min_free_vram_gb": -1}, ">= 0"),
            ("slurm_wait_jobs", {"job_ids": ["101"], "timeout_seconds": True}, "number"),
            ("slurm_wait_jobs", {"job_ids": ["101"], "timeout_seconds": 999}, "<= 300"),
            ("slurm_capabilities", {"include_env": "true"}, "boolean"),
            ("slurm_capabilities", {"include_env": 1}, "boolean"),
            ("node_health_check", {}, "Missing required parameter 'node_id'"),
            ("node_health_check", {"node_id": "   "}, "length >= 1"),
            ("slurm_submit_job", {"name": "x", "bogus_field": 1}, "Unknown parameter(s)"),
            ("slurm_submit_job", {"name": "x", "gpu_count": 1, "gpuCount": 2}, "Conflicting duplicate"),
        ]

        # 1. Direct canonical validator
        for tname, args, expected_substr in bad_cases:
            norm, err = validate_mcp_tool_arguments(tname, args)
            self.assertIsNone(norm, f"Expected failure for {tname}({args})")
            self.assertIsNotNone(err, f"Expected error for {tname}({args})")
            self.assertIn(expected_substr, err or "", f"Unexpected message for {tname}({args}): {err}")

        # 2. Stdlib /mcp
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        admin = AuthContext(user_id="admin", name="Admin", role="admin")
        try:
            for idx, (tname, args, expected_substr) in enumerate(bad_cases, start=1):
                _, resp = kernel.router.dispatch(
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": idx,
                        "method": "tools/call",
                        "params": {"name": tname, "arguments": args},
                    },
                    user=admin,
                )
                self.assertEqual(resp.status, 200)
                self.assertIn("error", resp.body, f"Stdlib should reject {tname}({args})")
                self.assertEqual(resp.body["error"]["code"], JSONRPC_INVALID_PARAMS)
                self.assertIn(expected_substr, resp.body["error"]["message"])
        finally:
            kernel.stop()

        # 3. ASGI /mcp (must return -32602 uniformly WITHOUT leaking Pydantic v2 URLs!)
        app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        with TestClient(app) as client:
            for idx, (tname, args, expected_substr) in enumerate(bad_cases, start=100):
                r = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": idx,
                        "method": "tools/call",
                        "params": {"name": tname, "arguments": args},
                    },
                    headers=headers,
                )
                self.assertEqual(r.status_code, 200, f"ASGI status for {tname}({args}): {r.text}")
                doc = r.json()
                self.assertIn("error", doc, f"ASGI should return JSON-RPC error for {tname}({args}): {doc}")
                self.assertEqual(doc["error"]["code"], JSONRPC_INVALID_PARAMS)
                self.assertIn(expected_substr, doc["error"]["message"])
                self.assertNotIn("errors.pydantic.dev", doc["error"]["message"])

        # 4. Stdio mcp.py (must raise ToolError with INVALID_PARAMS BEFORE touching HubClient)
        stdio_fm = build_hub_mcp(base_url="http://127.0.0.1:1", include_legacy=False)
        for tname, args, expected_substr in bad_cases:
            with self.assertRaises(ToolError, msg=f"Stdio should reject {tname}({args})") as cm:
                asyncio.run(stdio_fm.call_tool(tname, args))
            self.assertIn("INVALID_PARAMS", str(cm.exception))
            self.assertIn(expected_substr, str(cm.exception))
            self.assertNotIn("errors.pydantic.dev", str(cm.exception))

    def test_asgi_mixed_jsonrpc_batch_preserves_order_and_never_drops_valid_requests(self) -> None:
        """Mixed JSON-RPC batch on ASGI returns ALL valid results + errors in order and omits notifications."""
        from fastapi.testclient import TestClient
        from rexp.hub.asgi import create_hub_asgi_app

        app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False)
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        with TestClient(app) as client:
            # 1. Mixed batch: valid ping, invalid bool->int, notification (omitted), valid camelCase tool, unknown param, tools/list
            r_mixed = client.post(
                "/mcp",
                json=[
                    {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "slurm_job_logs", "arguments": {"job_id": "101", "lines": True}},
                    },
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "monitor_snapshot", "arguments": {"minFreeVramGb": 0}},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "slurm_jobs", "arguments": {"unexpectedKey": 1}},
                    },
                    {"jsonrpc": "2.0", "id": 5, "method": "tools/list"},
                ],
                headers=headers,
            )
            self.assertEqual(r_mixed.status_code, 200, r_mixed.text)
            items = r_mixed.json()
            self.assertIsInstance(items, list)
            self.assertEqual([it["id"] for it in items], [1, 2, 3, 4, 5])

            # id=1: ping succeeded
            self.assertEqual(items[0]["result"], {})
            # id=2: bool rejected with -32602
            self.assertEqual(items[1]["error"]["code"], JSONRPC_INVALID_PARAMS)
            self.assertIn("integer", items[1]["error"]["message"])
            # id=3: camelCase alias monitor_snapshot succeeded (NOT silently dropped!)
            self.assertIn("result", items[2])
            self.assertFalse(items[2]["result"]["isError"])
            snap = json.loads(items[2]["result"]["content"][0]["text"])
            self.assertIn("nodes", snap)
            # id=4: unknown key rejected with -32602
            self.assertEqual(items[3]["error"]["code"], JSONRPC_INVALID_PARAMS)
            self.assertIn("Unknown parameter(s)", items[3]["error"]["message"])
            # id=5: tools/list succeeded with all 32 tools
            self.assertEqual(len(items[4]["result"]["tools"]), 32)

            # 2. Pure notification batch -> 202 empty body
            r_notif = client.post(
                "/mcp",
                json=[{"jsonrpc": "2.0", "method": "notifications/initialized"}],
                headers=headers,
            )
            self.assertEqual(r_notif.status_code, 202)
            self.assertEqual(r_notif.content, b"")

            # 3. Empty batch -> 400 -32600
            r_empty = client.post("/mcp", json=[], headers=headers)
            self.assertEqual(r_empty.status_code, 400)
            self.assertEqual(r_empty.json()["error"]["code"], JSONRPC_INVALID_REQUEST)

            # 4. Oversized batch -> 400 -32600
            r_big = client.post(
                "/mcp",
                json=[{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in range(_MAX_BATCH_SIZE + 1)],
                headers=headers,
            )
            self.assertEqual(r_big.status_code, 400)
            self.assertEqual(r_big.json()["error"]["code"], JSONRPC_INVALID_REQUEST)

    def test_dynamic_skill_markdown_lists_all_32_tools_by_access_group(self) -> None:
        """_render_dynamic_skill_markdown dynamically lists all 32 tools grouped by read/write/admin."""
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        viewer = AuthContext(user_id="v1", name="Viewer", role="viewer")
        try:
            _, skill = kernel.router.dispatch("GET", "/api/ai/skill", query={"format": "json"}, user=viewer)
            md = skill["markdown"]
            self.assertIn(f"## Available MCP Tools ({len(MCP_TOOL_SPECS)})", md)
            lines = md.splitlines()
            read_line = next(ln for ln in lines if ln.startswith("- **Read-Only"))
            write_line = next(ln for ln in lines if ln.startswith("- **Write"))
            admin_line = next(ln for ln in lines if ln.startswith("- **Admin"))

            for spec in MCP_TOOL_SPECS:
                token = f"`{spec['name']}`"
                if spec["access"] == "read":
                    self.assertIn(token, read_line, f"Missing read tool {spec['name']} in SKILL.md")
                elif spec["access"] == "write":
                    self.assertIn(token, write_line, f"Missing write tool {spec['name']} in SKILL.md")
                elif spec["access"] == "admin":
                    self.assertIn(token, admin_line, f"Missing admin tool {spec['name']} in SKILL.md")
            self.assertIn("`slurm_container_images`", read_line)
            self.assertIn("`slurm_import_container_image`", write_line)
        finally:
            kernel.stop()

    def test_meta_passthrough_and_asgi_native_async_wait_disconnect_wiring(self) -> None:
        """Both stdlib and ASGI MCP paths forward req meta (`scheme`, `port`, `remoteAddr`) into internal dispatch, and ASGI slurm_wait_jobs uses _async_wait_jobs with disconnect checker."""
        from fastapi.testclient import TestClient
        from rexp.hub import asgi as asgi_mod
        from rexp.hub.asgi import create_hub_asgi_app

        # 1. Stdlib /mcp forwards meta into router.dispatch
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always")
        writer = AuthContext(user_id="w1", name="Writer", role="writer")
        captured_stdlib_meta: list[dict[str, Any] | None] = []
        orig_dispatch = kernel.router.dispatch

        def _spy_stdlib_dispatch(method: str, pathname: str, **kwargs: Any) -> Any:
            if pathname != "/mcp":
                captured_stdlib_meta.append(kwargs.get("meta"))
            return orig_dispatch(method, pathname, **kwargs)

        try:
            with mock.patch.object(kernel.router, "dispatch", side_effect=_spy_stdlib_dispatch):
                _, resp = kernel.router.dispatch(
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "slurm_jobs", "arguments": {}},
                    },
                    user=writer,
                    meta={"scheme": "https", "port": 9443, "remoteAddr": "127.0.0.1"},
                )
            self.assertEqual(resp.status, 200)
            self.assertFalse(resp.body["result"]["isError"])
            self.assertTrue(captured_stdlib_meta)
            self.assertEqual(captured_stdlib_meta[-1], {"scheme": "https", "port": 9443, "remoteAddr": "127.0.0.1"})
        finally:
            kernel.stop()

        # 2. ASGI /mcp forwards meta into router.dispatch AND passes is_disconnected to _async_wait_jobs
        app = create_hub_asgi_app(mock_mode=True, monitoring_mode="always", enable_legacy_api=False, port=8899)
        captured_asgi_meta: list[dict[str, Any] | None] = []
        orig_asgi_dispatch = app.state.hub_kernel.router.dispatch

        def _spy_asgi_dispatch(method: str, pathname: str, **kwargs: Any) -> Any:
            captured_asgi_meta.append(kwargs.get("meta"))
            return orig_asgi_dispatch(method, pathname, **kwargs)

        wait_calls: list[dict[str, Any]] = []
        orig_async_wait = asgi_mod._async_wait_jobs

        async def _spy_async_wait(hk: Any, auth_user: Any, body: Any, *, is_disconnected: Any = None) -> dict[str, Any]:
            wait_calls.append({"body": dict(body), "has_is_disconnected": callable(is_disconnected)})
            return {"ok": True, "timedOut": False, "completed": [], "active": []}

        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        with mock.patch.object(app.state.hub_kernel.router, "dispatch", side_effect=_spy_asgi_dispatch), mock.patch.object(
            asgi_mod, "_async_wait_jobs", side_effect=_spy_async_wait
        ):
            with TestClient(app) as client:
                r1 = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {"name": "slurm_jobs", "arguments": {}},
                    },
                    headers=headers,
                )
                self.assertEqual(r1.status_code, 200, r1.text)
                self.assertFalse(r1.json()["result"]["isError"])

                r2 = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_wait_jobs",
                            "arguments": {"jobIds": ["101"], "timeoutSeconds": 5},
                        },
                    },
                    headers=headers,
                )
                self.assertEqual(r2.status_code, 200, r2.text)
                self.assertFalse(r2.json()["result"]["isError"])

        self.assertTrue(captured_asgi_meta)
        self.assertEqual(captured_asgi_meta[-1]["scheme"], "http")
        self.assertIn("port", captured_asgi_meta[-1])
        self.assertIn("remoteAddr", captured_asgi_meta[-1])
        self.assertEqual(len(wait_calls), 1)
        self.assertEqual(wait_calls[0]["body"]["jobIds"], ["101"])
        self.assertTrue(wait_calls[0]["has_is_disconnected"])

    def test_canonical_strict_signature_builder_deduplicated_in_ai_mcp(self) -> None:
        """build_strict_signature_for_mcp_tool lives canonically in ai_mcp and is shared by asgi and mcp without duplication."""
        import inspect
        from rexp.hub import asgi as asgi_mod
        from rexp.hub import mcp as mcp_mod
        from rexp.hub.plugins.modules import ai_mcp as ai_mcp_mod

        self.assertIs(asgi_mod.build_strict_signature_for_mcp_tool, ai_mcp_mod.build_strict_signature_for_mcp_tool)
        self.assertFalse(hasattr(asgi_mod, "_build_strict_signature_for_tool"))
        self.assertFalse(hasattr(asgi_mod, "_schema_prop_to_strict_type"))
        self.assertFalse(hasattr(mcp_mod, "_build_strict_signature_for_tool"))
        self.assertFalse(hasattr(mcp_mod, "_schema_prop_to_strict_type"))

        kw_sig, kw_anns = ai_mcp_mod.build_strict_signature_for_mcp_tool("slurm_job_logs", dict, keyword_only=True)
        pos_sig, pos_anns = ai_mcp_mod.build_strict_signature_for_mcp_tool("slurm_job_logs", dict, keyword_only=False)
        self.assertEqual(list(kw_sig.parameters.keys()), list(pos_sig.parameters.keys()))
        self.assertEqual(kw_anns, pos_anns)
        for p in kw_sig.parameters.values():
            self.assertEqual(p.kind, inspect.Parameter.KEYWORD_ONLY)
        for p in pos_sig.parameters.values():
            self.assertEqual(p.kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)


if __name__ == "__main__":
    unittest.main()
