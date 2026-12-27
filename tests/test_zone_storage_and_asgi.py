"""Real-I/O Tests for Part C1 (Zone Shared Storage) and Part A (FastAPI + Uvicorn + Official FastMCP).

Zero `unittest.mock`: uses real temporary directories, real executable SSH shims,
real SQLite, real FastAPI/Starlette TestClient, and a real live Uvicorn TCP server.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
import yaml

from fastapi.testclient import TestClient
import uvicorn

from rexp.hub.asgi import create_hub_asgi_app
from rexp.hub.client import HubClient
from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.plugins.modules.zones import _build_remote_probe_command, _probe_remote_mount


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _install_fake_ssh_mount_probe(bin_dir: Path, log_file: Path) -> Path:
    """Create a real executable ssh shim responding to remote Zone mount probes."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "_fake_zone_ssh.py"
    script.write_text(
        "import pathlib, sys\n"
        f"logf = pathlib.Path({str(log_file)!r})\n"
        "full = ' '.join(sys.argv[1:])\n"
        "with logf.open('a', encoding='utf-8') as f: f.write(full + '\\n')\n"
        "if '/mnt/zone-c-shared' in full:\n"
        "    sys.stdout.write('REXP_ZM_MOUNTED=1\\n')\n"
        "    sys.stdout.write('REXP_ZM_EXISTS=1\\n')\n"
        "    sys.stdout.write('Qwen3-32B/\\n')\n"
        "    sys.stdout.write('dataset-link@\\n')\n"
        "    sys.stdout.write('manifest.json\\n')\n"
        "    sys.stdout.write('.hidden-ignore\\n')\n"
        "    sys.stdout.write('REXP_ZM_TOTAL=3\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zone-d-shared' in full:\n"
        "    sys.stdout.write('REXP_ZM_MOUNTED=1\\n')\n"
        "    sys.stdout.write('REXP_ZM_EXISTS=1\\n')\n"
        "    sys.stdout.write('checkpoints/\\n')\n"
        "    sys.stdout.write('datasets/\\n')\n"
        "    sys.stdout.write('REXP_ZM_TOTAL=7\\n')\n"
        "    sys.exit(0)\n"
        "sys.stderr.write('ssh probe failed\\n')\n"
        "sys.exit(255)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = bin_dir / "zone_ssh.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = bin_dir / "zone_ssh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
    return wrapper


class _UvicornThread:
    """Run a real Uvicorn ASGI server in a background thread with clean shutdown."""

    def __init__(self, app, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.port = port or _free_tcp_port()
        self.config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="error",
            access_log=False,
            timeout_graceful_shutdown=2,
        )
        self.server = uvicorn.Server(self.config)
        self.server.install_signal_handlers = lambda: None  # type: ignore[assignment]
        self._thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if self.server.started:
                return
            if not self._thread.is_alive():
                raise RuntimeError("Uvicorn server thread exited prematurely")
            time.sleep(0.05)
        raise TimeoutError("Timed out waiting for Uvicorn server startup")

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(timeout=10.0)


class TestZoneSharedStorage(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.zone_a_dir = self.root / "zone_a_shared"
        self.zone_a_dir.mkdir(parents=True)
        (self.zone_a_dir / "Qwen2.5-7B-Instruct").mkdir()
        (self.zone_a_dir / "Qwen2.5-7B-Instruct" / "nested_weights.safetensors").write_text("x", encoding="utf-8")
        (self.zone_a_dir / "Llama-3.1-8B").mkdir()
        (self.zone_a_dir / "README.md").write_text("# shared storage\n", encoding="utf-8")
        (self.zone_a_dir / ".hidden_meta").write_text("hidden", encoding="utf-8")

        self.zone_b_missing = self.root / "zone_b_not_mounted"
        self.ssh_log = self.root / "zone_ssh.log"
        self.ssh_bin = _install_fake_ssh_mount_probe(self.root / "bin", self.ssh_log)

        self.kernel_cfg = {
            "ssh": {"binary": str(self.ssh_bin)},
            "plugins": {
                "providers": {
                    "static-ssh": {
                        "enabled": True,
                        "hosts": [
                            {
                                "id": "node-a-local",
                                "name": "Zone A Local",
                                "local": True,
                                "os": "linux",
                                "accelerator": "none",
                                "noGpu": True,
                                "zone": "zone-a",
                            },
                            {
                                "id": "node-c-remote",
                                "name": "Zone C Remote",
                                "host": "198.51.100.30",
                                "user": "tester",
                                "port": 22,
                                "os": "linux",
                                "accelerator": "none",
                                "noGpu": True,
                                "zone": "zone-c",
                            },
                        ],
                    },
                    "slurm-nodes": {"enabled": False},
                    "mock": {"enabled": False},
                },
                "modules": {
                    "zones": {
                        "enabled": True,
                        "defaultMountPath": "/mnt/zone-shared",
                        "cacheTtlSeconds": 60,
                        "maxEntries": 50,
                        "zones": {
                            "zone-a": {
                                "label": "Zone A Shared Storage",
                                "mountPath": str(self.zone_a_dir),
                                "local": True,
                            },
                            "zone-b": {
                                "label": "Zone B Unmounted",
                                "mountPath": str(self.zone_b_missing),
                                "local": True,
                            },
                            "zone-c": {
                                "label": "Zone C Remote NFS",
                                "mountPath": "/mnt/zone-c-shared",
                                "probeNode": "node-c-remote",
                            },
                        },
                    }
                },
            },
        }
        self.server = make_hub_server(
            str(self.root / "hub"),
            "127.0.0.1",
            0,
            kernel_config=self.kernel_cfg,
            monitoring_mode="on-demand",
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        self.port = self.server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self._td.cleanup()

    def _get(self, path: str) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            raw = r.read()
            return r.status, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def test_zone_storage_local_remote_cache_refresh_validation_and_skill(self) -> None:
        st, body = self._get("/api/plugins/zones/storage")
        self.assertEqual(st, 200, body)
        self.assertTrue(body["hfOfflineRecommended"])
        self.assertEqual(body["defaultMountPath"], "/mnt/zone-shared")
        by_zone = {z["zone"]: z for z in body["zones"]}
        self.assertEqual(set(by_zone.keys()), {"zone-a", "zone-b", "zone-c"})

        # Zone A: real local directory, 1-level listing, hidden files excluded, nested files excluded
        za = by_zone["zone-a"]
        self.assertTrue(za["exists"])
        self.assertIn(za["health"], ("healthy", "directory_only"))
        self.assertEqual(za["probeMode"], "local")
        self.assertEqual(za["envHints"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(za["envHints"]["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(za["envHints"]["REXP_ZONE_SHARED_DIR"], str(self.zone_a_dir))
        self.assertEqual(
            za["entries"],
            [
                {"name": "Llama-3.1-8B", "kind": "dir"},
                {"name": "Qwen2.5-7B-Instruct", "kind": "dir"},
                {"name": "README.md", "kind": "file"},
            ],
        )
        self.assertFalse(za["cached"])

        # Zone B: missing local path -> graceful unmounted state
        zb = by_zone["zone-b"]
        self.assertFalse(zb["exists"])
        self.assertFalse(zb["mounted"])
        self.assertEqual(zb["health"], "unmounted")
        self.assertEqual(zb["entries"], [])

        # Zone C: real remote SSH shim probe -> mounted & healthy with parsed ls -1F entries
        zc = by_zone["zone-c"]
        self.assertTrue(zc["exists"])
        self.assertTrue(zc["mounted"])
        self.assertEqual(zc["health"], "healthy")
        self.assertEqual(zc["probeMode"], "ssh")
        self.assertEqual(zc["mountCheckMethod"], "ssh:mountpoint")
        self.assertEqual(
            zc["entries"],
            [
                {"name": "Qwen3-32B", "kind": "dir"},
                {"name": "dataset-link", "kind": "symlink"},
                {"name": "manifest.json", "kind": "file"},
            ],
        )
        self.assertTrue(self.ssh_log.is_file())
        self.assertIn("mountpoint -q", self.ssh_log.read_text(encoding="utf-8"))

        # TTL Cache hit + ?refresh=1 bypass
        (self.zone_a_dir / "DeepSeek-R1-Distill").mkdir()
        st2, body2 = self._get("/api/plugins/zones/storage?zone=zone-a")
        self.assertEqual(st2, 200)
        self.assertEqual(body2["filter"], {"zone": "zone-a"})
        self.assertTrue(body2["zone"]["cached"])
        self.assertNotIn("DeepSeek-R1-Distill", [e["name"] for e in body2["zone"]["entries"]])

        st3, body3 = self._get("/api/plugins/zones/storage?zone=zone-a&refresh=1")
        self.assertEqual(st3, 200)
        self.assertFalse(body3["zone"]["cached"])
        self.assertIn("DeepSeek-R1-Distill", [e["name"] for e in body3["zone"]["entries"]])

        # Validation errors: unknown zone -> 404, invalid zone -> 400, bad refresh -> 400
        st_nf, err_nf = self._get("/api/plugins/zones/storage?zone=zone-unknown")
        self.assertEqual(st_nf, 404)
        self.assertEqual(err_nf["errorDetail"]["code"], "ZONE_NOT_FOUND")

        st_badz, err_badz = self._get("/api/plugins/zones/storage?zone=../etc")
        self.assertEqual(st_badz, 400)
        self.assertEqual(err_badz["errorDetail"]["code"], "INVALID_ZONE")

        st_badr, err_badr = self._get("/api/plugins/zones/storage?refresh=maybe")
        self.assertEqual(st_badr, 400)
        self.assertEqual(err_badr["errorDetail"]["code"], "INVALID_PARAMETER")

        # /api/ai/skill discloses Zone mount paths, contents, HF_HUB_OFFLINE=1, and zone_storage_info
        st_sk, sk = self._get("/api/ai/skill?format=json")
        self.assertEqual(st_sk, 200)
        md = sk["markdown"]
        self.assertIn("HF_HUB_OFFLINE=1", md)
        self.assertIn("REXP_ZONE_SHARED_DIR", md)
        self.assertIn("zone_storage_info", md)
        self.assertIn("/mnt/zone-c-shared", md)
        self.assertIn("Qwen3-32B/", md)
        self.assertIn("Available MCP Tools (17)", md)
        self.assertNotIn("水位", md)
        self.assertNotIn("watermark", md.lower())
        self.assertEqual(len(sk["capabilitiesSummary"]["zoneStorage"]), 3)

        # HubClient.zone_storage() + stdio build_hub_mcp() real HTTP round-trip
        client = HubClient(base_url=self.base_url, token="")
        cli_res = client.zone_storage(zone="zone-c")
        self.assertEqual(cli_res["zone"]["health"], "healthy")

        from rexp.hub.mcp import build_hub_mcp
        stdio_mcp = build_hub_mcp(base_url=self.base_url, include_legacy=False)
        tool_res = asyncio.run(stdio_mcp.call_tool("zone_storage_info", {"zone": "zone-a"}))
        if isinstance(tool_res, tuple) and len(tool_res) == 2 and isinstance(tool_res[1], dict):
            parsed_mcp = tool_res[1]
        else:
            blocks = tool_res[0] if isinstance(tool_res, tuple) else tool_res
            parsed_mcp = json.loads(blocks[0].text)
        self.assertEqual(parsed_mcp["zone"]["zone"], "zone-a")

    def test_remote_truncation_entry_count_parity_and_missing_probe_node_error(self) -> None:
        """P1-4 regression: remote truncated listing reports total pre-truncation entryCount; missing explicit probeNode fails closed."""
        cfg = {
            "ssh": {"binary": str(self.ssh_bin)},
            "plugins": {
                "providers": {
                    "static-ssh": {
                        "enabled": True,
                        "hosts": [
                            {
                                "id": "node-c-remote",
                                "name": "Zone C Remote",
                                "host": "198.51.100.30",
                                "user": "tester",
                                "port": 22,
                                "os": "linux",
                                "accelerator": "none",
                                "noGpu": True,
                                "zone": "zone-d",
                            },
                        ],
                    },
                    "slurm-nodes": {"enabled": False},
                    "mock": {"enabled": False},
                },
                "modules": {
                    "zones": {
                        "enabled": True,
                        "defaultMountPath": "/mnt/zone-shared",
                        "cacheTtlSeconds": 0,
                        "maxEntries": 2,
                        "zones": {
                            "zone-d": {
                                "label": "Zone D Truncated",
                                "mountPath": "/mnt/zone-d-shared",
                                "probeNode": "node-c-remote",
                            },
                            "zone-missing-probe": {
                                "label": "Zone Missing ProbeNode",
                                "mountPath": str(self.zone_a_dir),
                                "probeNode": "nonexistent-node-99",
                            },
                        },
                    }
                },
            },
        }
        kernel = create_hub_kernel(
            mock_mode=False,
            monitoring_mode="on-demand",
            sqlite_path=":memory:",
            config_dict=cfg,
        )
        try:
            app = create_hub_asgi_app(kernel=kernel, enable_legacy_api=False)
            with TestClient(app) as client:
                r = client.get("/api/plugins/zones/storage")
                self.assertEqual(r.status_code, 200, r.text)
                by_zone = {z["zone"]: z for z in r.json()["zones"]}

                # Remote truncated listing: 2 visible entries returned, total pre-truncation entryCount == 7, truncated == True
                zd = by_zone["zone-d"]
                self.assertEqual(zd["health"], "healthy")
                self.assertTrue(zd["mounted"])
                self.assertEqual(len(zd["entries"]), 2)
                self.assertEqual(zd["entryCount"], 7)
                self.assertTrue(zd["truncated"])

                # Missing explicit probeNode MUST report error and NEVER silently probe Hub host local directory!
                zm = by_zone["zone-missing-probe"]
                self.assertEqual(zm["health"], "error")
                self.assertFalse(zm["exists"])
                self.assertFalse(zm["mounted"])
                self.assertEqual(zm["entries"], [])
                self.assertIn("nonexistent-node-99", zm["error"])
        finally:
            kernel.stop()

        # Verify `_build_remote_probe_command` awk 1-pass counter against real POSIX sh+awk if available
        import shutil
        import subprocess
        sh_bin = shutil.which("sh")
        if sh_bin:
            probe = subprocess.run([sh_bin, "-c", "command -v awk >/dev/null 2>&1"], capture_output=True, timeout=5)
            if probe.returncode == 0:
                d5 = self.root / "five_entries"
                d5.mkdir()
                for idx in range(5):
                    (d5 / f"item_{idx}").mkdir()
                (d5 / ".hidden_item").write_text("h", encoding="utf-8")
                posix_d5 = str(d5)
                if os.name == "nt":
                    rcyg = subprocess.run([sh_bin, "-c", 'cygpath -u "$1"', "--", str(d5)], capture_output=True, text=True, timeout=5)
                    posix_d5 = rcyg.stdout.strip() if rcyg.returncode == 0 and rcyg.stdout.strip().startswith("/") else f"/{d5.as_posix()[0].lower()}{d5.as_posix()[2:]}"
                cmd = _build_remote_probe_command(posix_d5, max_entries=2)
                out = subprocess.run([sh_bin, "-c", cmd], capture_output=True, text=True, timeout=10)
                self.assertEqual(out.returncode, 0, out.stderr)
                lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
                self.assertIn("REXP_ZM_EXISTS=1", lines)
                self.assertIn("REXP_ZM_TOTAL=5", lines)
                item_lines = [ln for ln in lines if not ln.startswith("REXP_ZM_")]
                self.assertEqual(len(item_lines), 2, lines)

    def test_backward_compat_http_server_events_sse(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        resp = None
        try:
            conn.request("GET", "/events")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            events: list[str] = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and "ping" not in events:
                ln = resp.fp.readline().decode("utf-8", errors="replace").strip()
                if ln.startswith("event:"):
                    events.append(ln[6:].strip())
            self.assertEqual(events[:2], ["snapshot", "plugins"])
            self.assertIn("ping", events)
        finally:
            if resp is not None:
                resp.close()
            conn.close()


class TestAsgiFastApiAndOfficialFastMcp(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.zone_dir = self.root / "zone_shared"
        self.zone_dir.mkdir(parents=True)
        (self.zone_dir / "Qwen2.5-14B").mkdir()
        (self.zone_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

        self.web_dist = self.root / "web_dist"
        (self.web_dist / "assets").mkdir(parents=True)
        (self.web_dist / "index.html").write_text("<!doctype html><html><body>REXP SPA OK</body></html>", encoding="utf-8")
        (self.web_dist / "assets" / "main-abc123.js").write_text("console.log('rexp-ok');", encoding="utf-8")

        self.kernel_cfg = {
            "plugins": {
                "modules": {
                    "zones": {
                        "enabled": True,
                        "defaultMountPath": str(self.zone_dir),
                        "cacheTtlSeconds": 10,
                        "zones": {
                            "zone-a": {"mountPath": str(self.zone_dir), "local": True},
                        },
                    }
                }
            }
        }

    def tearDown(self) -> None:
        import gc

        gc.collect()
        for attempt in range(5):
            try:
                self._td.cleanup()
                return
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.08)

    def _mcp_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        base = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if extra:
            base.update(extra)
        return base

    def test_asgi_official_fastmcp_api_legacy_and_spa_via_testclient(self) -> None:
        app = create_hub_asgi_app(
            self.root / "hub-asgi",
            mock_mode=True,
            monitoring_mode="always",
            kernel_config=self.kernel_cfg,
            web_root=self.web_dist,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        with TestClient(app) as client:
            # 1. Healthz & HEAD semantics
            r_hz = client.get("/api/healthz")
            self.assertEqual(r_hz.status_code, 200)
            self.assertTrue(r_hz.json()["ok"])

            r_head = client.head("/api/healthz")
            self.assertEqual(r_head.status_code, 200)
            self.assertEqual(r_head.content, b"")
            self.assertGreater(int(r_head.headers.get("content-length", "0")), 0)

            # 2. Legacy `/api/v1/hub/health` preserved untouched
            r_leg = client.get("/api/v1/hub/health")
            self.assertEqual(r_leg.status_code, 200)
            self.assertEqual(r_leg.json()["status"], "ok")

            # 3. Zone storage REST route over ASGI
            r_zs = client.get("/api/plugins/zones/storage?zone=zone-a")
            self.assertEqual(r_zs.status_code, 200)
            self.assertEqual(r_zs.json()["zone"]["entries"][0]["name"], "Qwen2.5-14B")

            # 4. Official FastMCP Streamable HTTP on `/mcp` AND `/mcp/` (NO 307 redirect!)
            r_opt = client.options("/mcp")
            self.assertEqual(r_opt.status_code, 204)
            self.assertIn("MCP-Protocol-Version", r_opt.headers.get("access-control-allow-headers", ""))

            r_init = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "asgi-test", "version": "1.0"},
                    },
                },
                headers=self._mcp_headers(),
                follow_redirects=False,
            )
            self.assertEqual(r_init.status_code, 200, r_init.text)
            init_data = r_init.json()
            self.assertEqual(init_data["result"]["serverInfo"]["name"], "rexp-lab-hub")

            # Trailing slash `/mcp/` also works without redirect and returns all 17 tools + annotations
            r_list = client.post(
                "/mcp/",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                headers=self._mcp_headers(),
                follow_redirects=False,
            )
            self.assertEqual(r_list.status_code, 200, r_list.text)
            tools = r_list.json()["result"]["tools"]
            names = {t["name"] for t in tools}
            self.assertEqual(len(tools), 17, sorted(names))
            self.assertIn("zone_storage_info", names)
            self.assertIn("slurm_job_logs", names)
            self.assertIn("preemption_status", names)
            by_name = {t["name"]: t for t in tools}
            self.assertTrue(by_name["zone_storage_info"]["annotations"]["readOnlyHint"])
            self.assertTrue(by_name["slurm_cancel_job"]["annotations"]["destructiveHint"])

            # Call `zone_storage_info` via official FastMCP
            r_call = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "zone_storage_info", "arguments": {"zone": "zone-a"}},
                },
                headers=self._mcp_headers(),
                follow_redirects=False,
            )
            self.assertEqual(r_call.status_code, 200, r_call.text)
            res_obj = r_call.json()["result"]
            self.assertFalse(res_obj["isError"])
            payload = json.loads(res_obj["content"][0]["text"])
            self.assertEqual(payload["zone"]["zone"], "zone-a")
            self.assertEqual(payload["zone"]["entries"][0]["name"], "Qwen2.5-14B")

            # Mandatory confirm=true safety guard + StrictBool rejection of truthy non-bools ("true", 1, "yes", "1")
            for bad_confirm in (False, "true", 1, "yes", "1"):
                r_can_bad = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "slurm_cancel_job", "arguments": {"job_id": "1001", "confirm": bad_confirm}},
                    },
                    headers=self._mcp_headers(),
                )
                self.assertEqual(r_can_bad.status_code, 200, r_can_bad.text)
                can_body = r_can_bad.json()
                is_rejected = bool((can_body.get("result") or {}).get("isError")) or ("error" in can_body)
                self.assertTrue(is_rejected, f"slurm_cancel_job MUST reject confirm={bad_confirm!r}, got {can_body}")
                if bad_confirm is False:
                    self.assertIn("CONFIRMATION_REQUIRED", can_body["result"]["content"][0]["text"])

                r_pcan_bad = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "preemption_cancel_borrow", "arguments": {"borrow_id": "b-1", "confirm": bad_confirm}},
                    },
                    headers=self._mcp_headers(),
                )
                self.assertEqual(r_pcan_bad.status_code, 200, r_pcan_bad.text)
                pcan_body = r_pcan_bad.json()
                is_prej = bool((pcan_body.get("result") or {}).get("isError")) or ("error" in pcan_body)
                self.assertTrue(is_prej, f"preemption_cancel_borrow MUST reject confirm={bad_confirm!r}, got {pcan_body}")
                if bad_confirm is False:
                    self.assertIn("CONFIRMATION_REQUIRED", pcan_body["result"]["content"][0]["text"])

            # StrictBool also rejects coerced booleans on zone_storage_info(refresh) and slurm_resume_gpu(force)
            for tool_name, tool_args in (
                ("zone_storage_info", {"refresh": "true"}),
                ("zone_storage_info", {"refresh": 1}),
                ("slurm_resume_gpu", {"node": "node-main", "gpu_index": 0, "force": "yes"}),
            ):
                r_sb = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": tool_name, "arguments": tool_args}},
                    headers=self._mcp_headers(),
                )
                self.assertEqual(r_sb.status_code, 200)
                sb_body = r_sb.json()
                self.assertTrue(
                    bool((sb_body.get("result") or {}).get("isError")) or ("error" in sb_body),
                    f"{tool_name}({tool_args}) must reject non-bool",
                )

            # 5. Static SPA serving + cache headers + missing asset 404 + assets/../index.html non-immutable check
            r_idx = client.get("/")
            self.assertEqual(r_idx.status_code, 200)
            self.assertIn("REXP SPA OK", r_idx.text)
            self.assertEqual(r_idx.headers.get("cache-control"), "no-store")

            r_spa = client.get("/jobs")
            self.assertEqual(r_spa.status_code, 200)
            self.assertIn("REXP SPA OK", r_spa.text)

            r_js = client.get("/assets/main-abc123.js")
            self.assertEqual(r_js.status_code, 200)
            self.assertIn("immutable", r_js.headers.get("cache-control", ""))

            r_trav_idx = client.get("/assets/%2e%2e/index.html")
            self.assertEqual(r_trav_idx.status_code, 200)
            self.assertEqual(r_trav_idx.headers.get("cache-control"), "no-store")

            r_miss = client.get("/nonexistent-chunk.js")
            self.assertEqual(r_miss.status_code, 404)

            # 6. Security hardening: disallowed Host, CSRF Origin/Sec-Fetch-Site, wrong Content-Type, oversized 413 body
            r_bad_host = client.get("/api/me", headers={"Host": "evil.example.com"})
            self.assertEqual(r_bad_host.status_code, 403)

            r_bad_origin = client.post(
                "/api/plugins/jobs/submit",
                content=b"{}",
                headers={"Origin": "http://evil.example.com", "Content-Type": "application/json"},
            )
            self.assertEqual(r_bad_origin.status_code, 403)

            r_bad_sfs = client.post(
                "/api/plugins/jobs/submit",
                content=b"{}",
                headers={"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"},
            )
            self.assertEqual(r_bad_sfs.status_code, 403)

            r_bad_ct = client.post(
                "/api/plugins/jobs/submit",
                content=b"plain",
                headers={"Content-Type": "text/plain"},
            )
            self.assertEqual(r_bad_ct.status_code, 415)

            oversized = b'{"x":"' + (b"a" * (1024 * 1024 + 64)) + b'"}'
            r_big_api = client.post(
                "/api/plugins/jobs/1001/report",
                content=oversized,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_big_api.status_code, 413)

            r_big_mcp = client.post(
                "/mcp",
                content=oversized,
                headers=self._mcp_headers(),
            )
            self.assertEqual(r_big_mcp.status_code, 413)

    def test_asgi_forward_auth_rbac_and_module_gating(self) -> None:
        fa_yaml = self.root / "plugins-fa.yaml"
        fa_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "auth": {"strategy": "forward-auth"},
                    "plugins": {
                        "auth": {
                            "forward-auth": {
                                "enabled": True,
                                "trustProxyHeaders": True,
                                "trustedProxies": ["127.0.0.1", "testclient"],
                                "adminGroups": ["admins"],
                            }
                        },
                        "modules": {
                            "zones": {
                                "enabled": True,
                                "zones": {"zone-a": {"mountPath": str(self.zone_dir), "local": True}},
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        # Note: use real Uvicorn TCP on 127.0.0.1 so `remote_addr == "127.0.0.1"` matches trustedProxies!
        app = create_hub_asgi_app(
            self.root / "hub-fa",
            mock_mode=True,
            monitoring_mode="always",
            plugins_config_path=fa_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        srv = _UvicornThread(app)
        srv.start()
        try:
            def _req(method: str, path: str, *, body: dict | None = None, headers: dict[str, str] | None = None):
                conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10.0)
                try:
                    raw_b = json.dumps(body).encode("utf-8") if body is not None else None
                    hdrs = dict(headers or {})
                    if raw_b is not None:
                        hdrs.setdefault("Content-Type", "application/json")
                    conn.request(method, path, body=raw_b, headers=hdrs)
                    r = conn.getresponse()
                    data = r.read()
                    return r.status, {k.lower(): v for k, v in r.getheaders()}, (json.loads(data) if data else None)
                finally:
                    conn.close()

            # 1. Unauthenticated caller -> 401 on zones storage & /mcp
            st_u1, _, _ = _req("GET", "/api/plugins/zones/storage")
            self.assertEqual(st_u1, 401)
            st_u2, _, _ = _req(
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers=self._mcp_headers(),
            )
            self.assertEqual(st_u2, 401)

            # 2. Viewer role -> allowed on GET /api/plugins/zones/storage & MCP zone_storage_info, DENIED on write tools
            viewer_hdrs = self._mcp_headers({"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "viewer"})
            st_v1, _, v_zs = _req("GET", "/api/plugins/zones/storage", headers={"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "viewer"})
            self.assertEqual(st_v1, 200, v_zs)

            st_v2, _, v_mcp = _req(
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "zone_storage_info", "arguments": {}}},
                headers=viewer_hdrs,
            )
            self.assertEqual(st_v2, 200)
            self.assertFalse(v_mcp["result"]["isError"])

            st_v3, _, v_write = _req(
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "slurm_submit_job", "arguments": {"name": "nope", "command": "echo hi"}},
                },
                headers=viewer_hdrs,
            )
            self.assertEqual(st_v3, 200)
            self.assertTrue(v_write["result"]["isError"])
            self.assertIn("FORBIDDEN", v_write["result"]["content"][0]["text"])

            # 3. Member role -> DENIED on admin tool slurm_drain_gpu
            member_hdrs = self._mcp_headers({"X-Auth-Request-User": "alice", "X-Auth-Request-Groups": "researchers"})
            st_m1, _, m_admin = _req(
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "slurm_drain_gpu", "arguments": {"node": "node-main", "gpu_index": 0}},
                },
                headers=member_hdrs,
            )
            self.assertEqual(st_m1, 200)
            self.assertTrue(m_admin["result"]["isError"])
            self.assertIn("FORBIDDEN", m_admin["result"]["content"][0]["text"])

            # 4. Admin role -> ALLOWED on slurm_drain_gpu
            admin_hdrs = self._mcp_headers({"X-Auth-Request-User": "rootadmin", "X-Auth-Request-Groups": "admins"})
            st_a1, _, a_drain = _req(
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "slurm_drain_gpu", "arguments": {"node": "node-main", "gpu_index": 0, "reason": "asgi_test"}},
                },
                headers=admin_hdrs,
            )
            self.assertEqual(st_a1, 200)
            self.assertFalse(a_drain["result"]["isError"], a_drain)

            # 5. Live Uvicorn SSE on BOTH `/events` and `/api/stream` + viewer count cleanup
            for sse_path in ("/events", "/api/stream"):
                conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
                resp = None
                try:
                    conn.request("GET", sse_path, headers={"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "viewer"})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/event-stream", (resp.getheader("Content-Type") or "").lower())
                    self.assertEqual(resp.getheader("X-Accel-Buffering"), "no")
                    seen: list[str] = []
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and "ping" not in seen:
                        ln = resp.fp.readline().decode("utf-8", errors="replace").strip()
                        if ln.startswith("event:"):
                            seen.append(ln[6:].strip())
                    self.assertEqual(seen[:2], ["snapshot", "plugins"], f"{sse_path} seen={seen}")
                    self.assertIn("ping", seen, f"{sse_path} missing ping")
                    if sse_path == "/events":
                        # Verify live broadcast wakes the async SSE bridge immediately via asyncio.Event
                        app.state.hub_kernel.sse_hub.broadcast("event", {"message": "instant-wakeup"})
                        got_event = False
                        ev_deadline = time.monotonic() + 2.0
                        while time.monotonic() < ev_deadline:
                            ln = resp.fp.readline().decode("utf-8", errors="replace").strip()
                            if "instant-wakeup" in ln:
                                got_event = True
                                break
                        self.assertTrue(got_event, "Async SSE wakeup bridge failed to deliver live event promptly")
                finally:
                    if resp is not None:
                        resp.close()
                    conn.close()

            # Wait briefly for SSE disconnect cleanup -> viewer count drops back to 0
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and app.state.hub_kernel.sse_hub.client_count > 0:
                time.sleep(0.05)
            self.assertEqual(app.state.hub_kernel.sse_hub.client_count, 0)

            # 6. Dynamic module gating: disable ai-mcp -> /mcp returns 404
            app.state.hub_kernel.plugin_host.modules["ai-mcp"]["enabled"] = False
            st_off, _, _ = _req(
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": 6, "method": "tools/list"},
                headers=admin_hdrs,
            )
            self.assertEqual(st_off, 404)
        finally:
            srv.stop()

    def test_asgi_accepts_preexisting_hub_kernel_without_closing_it(self) -> None:
        kernel = create_hub_kernel(
            mock_mode=True,
            monitoring_mode="on-demand",
            sqlite_path=":memory:",
            config_dict=self.kernel_cfg,
        )
        try:
            app = create_hub_asgi_app(kernel=kernel, enable_legacy_api=False)
            with TestClient(app) as client:
                r = client.get("/api/plugins/zones/storage")
                self.assertEqual(r.status_code, 200)
                self.assertTrue(len(r.json()["zones"]) >= 1)
            # Kernel was injected externally so lifespan must not close its SQLite store
            self.assertFalse(kernel.store._closed)
        finally:
            kernel.stop()


if __name__ == "__main__":
    unittest.main()
