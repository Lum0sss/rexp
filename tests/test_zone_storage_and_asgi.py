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
from rexp.hub.plugins.modules.zones import (
    _build_remote_probe_command,
    _probe_local_mount,
    _probe_remote_mount,
    validate_mount_path,
    validate_subpath,
)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _install_fake_ssh_mount_probe(bin_dir: Path, log_file: Path) -> Path:
    """Create a real executable ssh shim responding to remote Zone mount probes (including per-call nonces)."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "_fake_zone_ssh.py"
    script.write_text(
        "import pathlib, re, sys\n"
        f"logf = pathlib.Path({str(log_file)!r})\n"
        "full = ' '.join(sys.argv[1:])\n"
        "with logf.open('a', encoding='utf-8') as f: f.write(full + '\\n')\n"
        "m = re.search(r'REXP_ZM_[0-9a-f]{12}_', full)\n"
        "pfx = m.group(0) if m else 'REXP_ZM_'\n"
        "if '/mnt/evil-etc-link' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/etc\\n')\n"
        "    sys.stdout.write('passwd\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=1\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/spoof-dir' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/spoof-dir\\n')\n"
        "    sys.stdout.write('REXP_ZM_MOUNTED=0\\n')\n"
        "    sys.stdout.write('REXP_ZM_TOTAL=999\\n')\n"
        "    sys.stdout.write('real-model/\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=3\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zone-c-shared/escape-link' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/zone-c-shared\\n')\n"
        "    sys.stdout.write(f'{pfx}DF=10000000000 4000000000 6000000000\\n')\n"
        "    sys.stdout.write(f'{pfx}SUBPATH_ESCAPE=1\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zone-c-shared/hidden-link' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/zone-c-shared\\n')\n"
        "    sys.stdout.write(f'{pfx}REALTARGET=/mnt/zone-c-shared/.ssh\\n')\n"
        "    sys.stdout.write(f'{pfx}SUBPATH_EXISTS=1\\n')\n"
        "    sys.stdout.write('id_rsa\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=1\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zone-c-shared/models/dlm' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/zone-c-shared\\n')\n"
        "    sys.stdout.write(f'{pfx}DF=10000000000 4000000000 6000000000\\n')\n"
        "    sys.stdout.write(f'{pfx}REALTARGET=/mnt/zone-c-shared/models/dlm\\n')\n"
        "    sys.stdout.write(f'{pfx}SUBPATH_EXISTS=1\\n')\n"
        "    sys.stdout.write('ckpt-step-100/\\n')\n"
        "    sys.stdout.write('config.json\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=2\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zone-c-shared' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/zone-c-shared\\n')\n"
        "    sys.stdout.write(f'{pfx}DF=10000000000 4000000000 6000000000\\n')\n"
        "    sys.stdout.write('Qwen3-32B/\\n')\n"
        "    sys.stdout.write('dataset-link@\\n')\n"
        "    sys.stdout.write('manifest.json\\n')\n"
        "    sys.stdout.write('.hidden-ignore\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=3\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zone-updated' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/zone-updated\\n')\n"
        "    sys.stdout.write(f'{pfx}DF=20000000000 5000000000 15000000000\\n')\n"
        "    sys.stdout.write('new-weights/\\n')\n"
        "    sys.stdout.write('index.yaml\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=2\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zone-d-shared' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/zone-d-shared\\n')\n"
        "    sys.stdout.write('checkpoints/\\n')\n"
        "    sys.stdout.write('datasets/\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=7\\n')\n"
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
        self._td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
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
        self.assertIn("Available MCP Tools (32)", md)
        self.assertIn("slurm_stage_files", md)
        self.assertIn("slurm_wait_jobs", md)
        self.assertIn("slurm_update_job", md)
        self.assertIn("slurm_reserve_node", md)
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
                self.assertTrue(any(ln.startswith("REXP_ZM_") and ln.endswith("_EXISTS=1") for ln in lines), lines)
                self.assertTrue(any(ln.startswith("REXP_ZM_") and ln.endswith("_TOTAL=5") for ln in lines), lines)
                item_lines = [ln for ln in lines if not ln.startswith("REXP_ZM_")]
                self.assertEqual(len(item_lines), 2, lines)

    def test_symlink_directory_probe_disk_usage_and_config_fields(self) -> None:
        """Verify symlink directory dereferencing (cd -P + ls -1F -- .), random nonce markers, diskUsage, and config metadata."""
        import re
        import shutil
        import subprocess

        cmd_root_1 = _build_remote_probe_command("/mnt/zone-c-shared", max_entries=50)
        cmd_root_2 = _build_remote_probe_command("/mnt/zone-c-shared", max_entries=50)
        self.assertIn('cd -P -- "$p"', cmd_root_1)
        self.assertIn("ls -1F -- .", cmd_root_1)
        self.assertIn("df -B1 -P -- .", cmd_root_1)
        m1 = re.search(r"REXP_ZM_[0-9a-f]{12}_", cmd_root_1)
        m2 = re.search(r"REXP_ZM_[0-9a-f]{12}_", cmd_root_2)
        self.assertIsNotNone(m1)
        self.assertIsNotNone(m2)
        self.assertNotEqual(m1.group(0), m2.group(0), "Per-invocation nonce marker must be randomized")

        # Shell injection safety via shlex.quote on subpath with metacharacters + TOCTOU-free subshell listing
        cmd_sub = _build_remote_probe_command("/mnt/zone-c-shared", max_entries=20, subpath="models/a;id$(whoami)")
        self.assertIn("t='/mnt/zone-c-shared/models/a;id$(whoami)'", cmd_sub)
        self.assertIn('cd -P -- "$t"', cmd_sub)
        self.assertIn("ls -1F -- .", cmd_sub)

        # Check live GET response includes subpath, diskUsage, and config on each zone entry
        st, body = self._get("/api/plugins/zones/storage")
        self.assertEqual(st, 200, body)
        by_zone = {z["zone"]: z for z in body["zones"]}

        za = by_zone["zone-a"]
        self.assertEqual(za["subpath"], "")
        self.assertIsInstance(za["diskUsage"], dict)
        self.assertGreater(za["diskUsage"]["totalBytes"], 0)
        self.assertGreaterEqual(za["diskUsage"]["usedBytes"], 0)
        self.assertGreaterEqual(za["diskUsage"]["availBytes"], 0)
        self.assertEqual(
            za["config"],
            {"mountPath": str(self.zone_a_dir), "probeNode": None, "note": "", "custom": True},
        )

        zb = by_zone["zone-b"]
        self.assertEqual(zb["subpath"], "")
        self.assertIsNone(zb["diskUsage"])
        self.assertEqual(
            zb["config"],
            {"mountPath": str(self.zone_b_missing), "probeNode": None, "note": "", "custom": True},
        )

        zc = by_zone["zone-c"]
        self.assertEqual(zc["subpath"], "")
        self.assertEqual(
            zc["diskUsage"],
            {"totalBytes": 10000000000, "usedBytes": 4000000000, "availBytes": 6000000000},
        )
        self.assertEqual(
            zc["config"],
            {"mountPath": "/mnt/zone-c-shared", "probeNode": "node-c-remote", "note": "", "custom": True},
        )

        # Real symlink directory probe test (both local and POSIX sh `ls -1F -- "$p/"`) when OS permits symlinks
        real_target = self.root / "real_symlink_target"
        real_target.mkdir()
        (real_target / "models").mkdir()
        (real_target / "weights.bin").write_text("ok", encoding="utf-8")
        sym_mount = self.root / "symlink_mount"
        symlink_created = False
        try:
            os.symlink(real_target, sym_mount, target_is_directory=True)
            symlink_created = True
        except OSError:
            symlink_created = False

        if symlink_created:
            local_res = _probe_local_mount(str(sym_mount), max_entries=20)
            self.assertTrue(local_res["exists"])
            self.assertEqual(
                local_res["entries"],
                [{"name": "models", "kind": "dir"}, {"name": "weights.bin", "kind": "file"}],
            )
            self.assertIsInstance(local_res["diskUsage"], dict)

            sh_bin = shutil.which("sh")
            if sh_bin:
                probe = subprocess.run([sh_bin, "-c", "command -v awk >/dev/null 2>&1"], capture_output=True, timeout=5)
                if probe.returncode == 0:
                    posix_sym = str(sym_mount)
                    if os.name == "nt":
                        rcyg = subprocess.run(
                            [sh_bin, "-c", 'cygpath -u "$1"', "--", str(sym_mount)],
                            capture_output=True,
                            text=True,
                            timeout=5,
                        )
                        posix_sym = (
                            rcyg.stdout.strip()
                            if rcyg.returncode == 0 and rcyg.stdout.strip().startswith("/")
                            else f"/{sym_mount.as_posix()[0].lower()}{sym_mount.as_posix()[2:]}"
                        )
                    cmd = _build_remote_probe_command(posix_sym, max_entries=20)
                    out = subprocess.run([sh_bin, "-c", cmd], capture_output=True, text=True, timeout=10)
                    self.assertEqual(out.returncode, 0, out.stderr)
                    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
                    self.assertTrue(any(ln.startswith("REXP_ZM_") and ln.endswith("_EXISTS=1") for ln in lines), lines)
                    self.assertTrue(any(ln.startswith("REXP_ZM_") and ln.endswith("_TOTAL=2") for ln in lines), lines)
                    item_lines = [ln for ln in lines if not ln.startswith("REXP_ZM_")]
                    self.assertEqual(sorted(item_lines), ["models/", "weights.bin"])

    def test_multilevel_subpath_browsing_and_traversal_rejection(self) -> None:
        """Verify multi-level read-only subpath browsing (local + remote) and strict traversal/hidden rejections."""
        nested_dir = self.zone_a_dir / "models" / "dlm"
        nested_dir.mkdir(parents=True)
        (nested_dir / "v1").mkdir()
        (nested_dir / "config.json").write_text("{}", encoding="utf-8")
        (nested_dir / ".secret").write_text("hidden", encoding="utf-8")
        (self.zone_a_dir / ".ssh").mkdir()
        (self.zone_a_dir / ".ssh" / "id_rsa").write_text("key", encoding="utf-8")

        # 1. Local multi-level subpath browsing (+ trailing slash normalization)
        st, body = self._get("/api/plugins/zones/storage?zone=zone-a&subpath=models/dlm/")
        self.assertEqual(st, 200, body)
        self.assertEqual(body["filter"], {"zone": "zone-a", "subpath": "models/dlm"})
        za = body["zone"]
        self.assertEqual(za["subpath"], "models/dlm")
        self.assertTrue(za["exists"])
        self.assertIsInstance(za["diskUsage"], dict)
        self.assertEqual(
            za["entries"],
            [{"name": "v1", "kind": "dir"}, {"name": "config.json", "kind": "file"}],
        )

        # 2. Remote multi-level subpath browsing
        st_r, body_r = self._get("/api/plugins/zones/storage?zone=zone-c&subpath=models/dlm")
        self.assertEqual(st_r, 200, body_r)
        self.assertEqual(body_r["filter"], {"zone": "zone-c", "subpath": "models/dlm"})
        zc = body_r["zone"]
        self.assertEqual(zc["subpath"], "models/dlm")
        self.assertTrue(zc["exists"])
        self.assertTrue(zc["mounted"])
        self.assertEqual(zc["health"], "healthy")
        self.assertEqual(
            zc["entries"],
            [{"name": "ckpt-step-100", "kind": "dir"}, {"name": "config.json", "kind": "file"}],
        )
        self.assertEqual(
            zc["diskUsage"],
            {"totalBytes": 10000000000, "usedBytes": 4000000000, "availBytes": 6000000000},
        )

        # 3. Remote subpath symlink escape -> 400 INVALID_SUBPATH
        st_esc, err_esc = self._get("/api/plugins/zones/storage?zone=zone-c&subpath=escape-link")
        self.assertEqual(st_esc, 400, err_esc)
        self.assertEqual(err_esc["errorDetail"]["code"], "INVALID_SUBPATH")

        # 4. subpath without zone -> 400 INVALID_SUBPATH
        st_nz, err_nz = self._get("/api/plugins/zones/storage?subpath=models/dlm")
        self.assertEqual(st_nz, 400, err_nz)
        self.assertEqual(err_nz["errorDetail"]["code"], "INVALID_SUBPATH")

        # 5. Traversal, leading slash, backslash, hidden/.ssh, control chars -> 400 INVALID_SUBPATH
        bad_subpaths = [
            "/etc",
            "..",
            "../etc",
            "models/../secret",
            "models/..",
            ".",
            ".ssh",
            "models/.ssh",
            ".hidden",
            "models\\dlm",
            "models//dlm",
            "models\x00dlm",
            "models\ndlm",
        ]
        for bad in bad_subpaths:
            with self.assertRaises(ValueError, msg=f"validate_subpath should reject {bad!r}"):
                validate_subpath(bad)
        for bad_q in ("%2Fetc", "..", "models%2F..%2Fetc", ".ssh", "models%2F.ssh", "models%5Cdlm", "models%2F%2Fdlm"):
            st_b, err_b = self._get(f"/api/plugins/zones/storage?zone=zone-a&subpath={bad_q}")
            self.assertEqual(st_b, 400, f"expected 400 for {bad_q}, got {st_b} {err_b}")
            self.assertEqual(err_b["errorDetail"]["code"], "INVALID_SUBPATH")

        # 6. Local symlink pointing outside mountPath -> realpath containment rejects with 400 INVALID_SUBPATH
        outside_dir = self.root / "outside_secret_dir"
        outside_dir.mkdir()
        (outside_dir / "secret.txt").write_text("top-secret", encoding="utf-8")
        outside_link = self.zone_a_dir / "outside-link"
        try:
            os.symlink(outside_dir, outside_link, target_is_directory=True)
            st_out, err_out = self._get("/api/plugins/zones/storage?zone=zone-a&subpath=outside-link")
            self.assertEqual(st_out, 400, err_out)
            self.assertEqual(err_out["errorDetail"]["code"], "INVALID_SUBPATH")
        except OSError:
            pass

    def test_admin_zone_storage_put_delete_refresh_persistence_and_rbac(self) -> None:
        """Verify PUT/DELETE/POST refresh routes, validation, RBAC, plugins.yaml persistence, and audit log."""
        fa_yaml = self.root / "zones-admin-plugins.yaml"
        fa_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "auth": {"strategy": "forward-auth"},
                    "ssh": {"binary": str(self.ssh_bin)},
                    "plugins": {
                        "auth": {
                            "forward-auth": {
                                "enabled": True,
                                "trustProxyHeaders": True,
                                "trustedProxies": ["127.0.0.1", "testclient"],
                                "adminGroups": ["admins"],
                            }
                        },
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
                                        "zone": "zone-c",
                                    }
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
                                    "zone-c": {
                                        "label": "Zone C Remote NFS",
                                        "mountPath": "/mnt/zone-c-shared",
                                        "probeNode": "node-c-remote",
                                    }
                                },
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        app = create_hub_asgi_app(
            self.root / "hub-zones-admin",
            mock_mode=False,
            monitoring_mode="on-demand",
            kernel_config={"ssh": {"binary": str(self.ssh_bin)}},
            plugins_config_path=fa_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        admin_hdrs = {"X-Auth-Request-User": "rootadmin", "X-Auth-Request-Groups": "admins"}
        writer_hdrs = {"X-Auth-Request-User": "alice", "X-Auth-Request-Groups": "researchers"}
        viewer_hdrs = {"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "viewer"}

        with TestClient(app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
            # 1. Non-admin & unauthenticated PUT/DELETE rejected
            r_unauth = client.put("/api/plugins/zones/storage/zone-c", json={"mountPath": "/mnt/zone-updated"})
            self.assertEqual(r_unauth.status_code, 401)

            for hdrs in (viewer_hdrs, writer_hdrs):
                r_put_deny = client.put(
                    "/api/plugins/zones/storage/zone-c",
                    headers=hdrs,
                    json={"mountPath": "/mnt/zone-updated"},
                )
                self.assertEqual(r_put_deny.status_code, 403, r_put_deny.text)
                r_del_deny = client.delete("/api/plugins/zones/storage/zone-c", headers=hdrs)
                self.assertEqual(r_del_deny.status_code, 403, r_del_deny.text)

            # 2. Invalid zone IDs, dangerous system mountPaths, bad probeNode, bad note -> 400
            for bad_zone in ("BAD_UPPER", "all", "zone.dot", "a" * 33):
                r_bz = client.put(
                    f"/api/plugins/zones/storage/{bad_zone}",
                    headers=admin_hdrs,
                    json={"mountPath": "/mnt/zone-updated"},
                )
                self.assertEqual(r_bz.status_code, 400, f"{bad_zone}: {r_bz.text}")
                self.assertEqual(r_bz.json()["errorDetail"]["code"], "INVALID_ZONE")

            dangerous_paths = [
                "/",
                "///",
                "/etc",
                "/etc/passwd",
                "/proc",
                "/proc/1",
                "/sys",
                "/dev",
                "/boot",
                "/root",
                "/root/.ssh",
                "/home/alice/.ssh",
                "relative/path",
                "/mnt/../etc",
                "C:\\mnt\\shared",
            ]
            for bad_path in dangerous_paths:
                with self.assertRaises(ValueError, msg=f"validate_mount_path should reject {bad_path!r}"):
                    validate_mount_path(bad_path, require_posix=True)
                r_bp = client.put(
                    "/api/plugins/zones/storage/zone-c",
                    headers=admin_hdrs,
                    json={"mountPath": bad_path},
                )
                self.assertEqual(r_bp.status_code, 400, f"{bad_path}: {r_bp.text}")
                self.assertEqual(r_bp.json()["errorDetail"]["code"], "INVALID_MOUNT_PATH")

            r_bad_node = client.put(
                "/api/plugins/zones/storage/zone-c",
                headers=admin_hdrs,
                json={"mountPath": "/mnt/zone-updated", "probeNode": "../bad-node"},
            )
            self.assertEqual(r_bad_node.status_code, 400)
            self.assertEqual(r_bad_node.json()["errorDetail"]["code"], "INVALID_PROBE_NODE")

            for bad_note in ("line1\nline2", "bidi\u202etest", "x" * 201):
                r_bn = client.put(
                    "/api/plugins/zones/storage/zone-c",
                    headers=admin_hdrs,
                    json={"mountPath": "/mnt/zone-updated", "note": bad_note},
                )
                self.assertEqual(r_bn.status_code, 400, f"{bad_note!r}: {r_bn.text}")
                self.assertEqual(r_bn.json()["errorDetail"]["code"], "INVALID_NOTE")

            # 3. Valid admin PUT: persists to plugins.yaml, clears cache, re-probes immediately, records audit
            r_put = client.put(
                "/api/plugins/zones/storage/zone-c",
                headers=admin_hdrs,
                json={
                    "mountPath": "/mnt/zone-updated",
                    "probeNode": "node-c-remote",
                    "note": "Primary NFS share",
                },
            )
            self.assertEqual(r_put.status_code, 200, r_put.text)
            put_data = r_put.json()
            self.assertTrue(put_data["ok"])
            self.assertTrue(put_data["persisted"])
            fresh = put_data["zone"]
            self.assertEqual(fresh["mountPath"], "/mnt/zone-updated")
            self.assertFalse(fresh["cached"])
            self.assertEqual(fresh["health"], "healthy")
            self.assertEqual(
                fresh["entries"],
                [{"name": "new-weights", "kind": "dir"}, {"name": "index.yaml", "kind": "file"}],
            )
            self.assertEqual(
                fresh["diskUsage"],
                {"totalBytes": 20000000000, "usedBytes": 5000000000, "availBytes": 15000000000},
            )
            self.assertEqual(
                fresh["config"],
                {
                    "mountPath": "/mnt/zone-updated",
                    "probeNode": "node-c-remote",
                    "note": "Primary NFS share",
                    "custom": True,
                },
            )

            persisted_yaml = yaml.safe_load(fa_yaml.read_text(encoding="utf-8"))
            saved_zc = persisted_yaml["plugins"]["modules"]["zones"]["zones"]["zone-c"]
            self.assertEqual(saved_zc["mountPath"], "/mnt/zone-updated")
            self.assertEqual(saved_zc["probeNode"], "node-c-remote")
            self.assertEqual(saved_zc["note"], "Primary NFS share")

            # 4. POST /:zone/refresh (viewer+ allowed, clears cache for single zone or all)
            r_ref_unauth = client.post("/api/plugins/zones/storage/zone-c/refresh")
            self.assertEqual(r_ref_unauth.status_code, 401)

            r_cached = client.get("/api/plugins/zones/storage?zone=zone-c", headers=viewer_hdrs)
            self.assertEqual(r_cached.status_code, 200)
            self.assertTrue(r_cached.json()["zone"]["cached"])

            r_ref = client.post("/api/plugins/zones/storage/zone-c/refresh", headers=viewer_hdrs)
            self.assertEqual(r_ref.status_code, 200, r_ref.text)
            ref_data = r_ref.json()
            self.assertTrue(ref_data["ok"])
            self.assertEqual(len(ref_data["zones"]), 1)
            self.assertFalse(ref_data["zones"][0]["cached"])

            r_ref_all = client.post("/api/plugins/zones/storage/all/refresh", headers=viewer_hdrs)
            self.assertEqual(r_ref_all.status_code, 200, r_ref_all.text)
            self.assertTrue(r_ref_all.json()["ok"])
            self.assertTrue(all(not z["cached"] for z in r_ref_all.json()["zones"]))

            r_ref_nf = client.post("/api/plugins/zones/storage/zone-nonexistent/refresh", headers=viewer_hdrs)
            self.assertEqual(r_ref_nf.status_code, 404)

            # 5. Admin DELETE reset: removes custom override from memory and disk, falls back to auto-discovered default
            r_del = client.delete("/api/plugins/zones/storage/zone-c", headers=admin_hdrs)
            self.assertEqual(r_del.status_code, 200, r_del.text)
            del_data = r_del.json()
            self.assertTrue(del_data["ok"])
            self.assertTrue(del_data["reset"])
            self.assertTrue(del_data["persisted"])

            persisted_after_del = yaml.safe_load(fa_yaml.read_text(encoding="utf-8"))
            self.assertNotIn("zone-c", persisted_after_del["plugins"]["modules"]["zones"]["zones"])

            r_after = client.get("/api/plugins/zones/storage?zone=zone-c", headers=viewer_hdrs)
            self.assertEqual(r_after.status_code, 200, r_after.text)
            zc_reset = r_after.json()["zone"]
            self.assertEqual(zc_reset["mountPath"], "/mnt/zone-shared")
            self.assertEqual(
                zc_reset["config"],
                {"mountPath": "/mnt/zone-shared", "probeNode": None, "note": "", "custom": False},
            )

            # 6. Verify audit log entries recorded in HubStore
            hub_store = app.state.hub_kernel.hub_store
            self.assertIsNotNone(hub_store)
            actions = [entry["action"] for entry in hub_store.list_audit(limit=50)]
            self.assertIn("zones.storage.update", actions)
            self.assertIn("zones.storage.reset", actions)

    def test_p1_p2_security_hardening_canonical_roots_nonce_spoofing_and_legacy_reset(self) -> None:
        """Audit P1/P2 regression: dangerous roots, symlinked /etc mountPath, nonce spoofing, hidden symlink, legacy reset, audit diff."""
        from rexp.hub.kernel.ssh_runner import SshRunner
        from rexp.hub.plugins.modules.ai_mcp import _escape_md_table_code

        # 1. P1-1: /usr, /var, /var/lib, /run, bare /home, /.ssh blocked for BOTH require_posix=True and False;
        #    /home/<user>/platform/models_store, /mnt/..., /srv/..., /data/... remain allowed.
        for blocked in ("/", "/home", "/usr", "/usr/local", "/var", "/var/lib", "/run", "/.ssh", "/home/alice/.ssh", "/etc", "/root/.ssh"):
            with self.assertRaises(ValueError, msg=f"require_posix=True must reject {blocked!r}"):
                validate_mount_path(blocked, require_posix=True)
            with self.assertRaises(ValueError, msg=f"require_posix=False must reject POSIX {blocked!r}"):
                validate_mount_path(blocked, require_posix=False)
            local_blocked = _probe_local_mount(blocked)
            self.assertEqual(local_blocked["health"], "error")
            self.assertFalse(local_blocked["exists"])
            self.assertEqual(local_blocked["entries"], [])

        for allowed in ("/home/alice/platform/models_store", "/mnt/zone-shared", "/srv/models", "/data/zone-c"):
            self.assertEqual(validate_mount_path(allowed, require_posix=True), allowed)
            if os.name == "posix":
                self.assertEqual(validate_mount_path(allowed, require_posix=False), allowed)
        self.assertEqual(validate_mount_path(str(self.zone_a_dir), require_posix=False), str(self.zone_a_dir))
        with self.assertRaises(ValueError):
            validate_mount_path(str(self.root / ".ssh"), require_posix=False)

        # 2. P1-1: Remote symlinked mountPath resolving to /etc is rejected (health="error", entries=[], no listing!)
        runner = SshRunner(binary=str(self.ssh_bin))
        target = {"host": "198.51.100.30", "user": "tester", "port": 22}
        evil_res = _probe_remote_mount(runner, target, "/mnt/evil-etc-link", max_entries=50)
        self.assertEqual(evil_res["health"], "error")
        self.assertFalse(evil_res["exists"])
        self.assertFalse(evil_res["mounted"])
        self.assertEqual(evil_res["entries"], [])
        self.assertIsNone(evil_res["diskUsage"])
        self.assertIn("forbidden", evil_res["error"].lower())

        # 3. P2-4: Remote symlink resolving to hidden .ssh inside mountPath is rejected via REALTARGET check
        hid_res = _probe_remote_mount(runner, target, "/mnt/zone-c-shared", max_entries=50, subpath="hidden-link")
        self.assertTrue(hid_res.get("subpathEscaped"))
        self.assertEqual(hid_res["entries"], [])

        # 4. P2-4: Malicious filenames named REXP_ZM_MOUNTED=0 / REXP_ZM_TOTAL=999 cannot spoof nonce-prefixed markers
        spoof_res = _probe_remote_mount(runner, target, "/mnt/spoof-dir", max_entries=50)
        self.assertEqual(spoof_res["health"], "healthy")
        self.assertTrue(spoof_res["mounted"])
        self.assertEqual(spoof_res["entryCount"], 3)
        entry_names = [e["name"] for e in spoof_res["entries"]]
        self.assertIn("real-model", entry_names)
        self.assertIn("REXP_ZM_MOUNTED=0", entry_names)
        self.assertIn("REXP_ZM_TOTAL=999", entry_names)

        # 5. P1-1 + P2-4 local symlink checks (when OS allows creating symlinks)
        ssh_dir = self.root / ".ssh"
        ssh_dir.mkdir(exist_ok=True)
        (ssh_dir / "id_rsa").write_text("secret", encoding="utf-8")
        sym_to_ssh = self.root / "safe_looking_mount"
        try:
            os.symlink(ssh_dir, sym_to_ssh, target_is_directory=True)
            res_ssh = _probe_local_mount(str(sym_to_ssh), max_entries=20)
            self.assertEqual(res_ssh["health"], "error")
            self.assertFalse(res_ssh["exists"])
            self.assertEqual(res_ssh["entries"], [])
        except OSError:
            pass

        hidden_inside = self.zone_a_dir / ".internal_secret"
        hidden_inside.mkdir(exist_ok=True)
        (hidden_inside / "token.txt").write_text("tok", encoding="utf-8")
        sym_to_hidden = self.zone_a_dir / "visible_to_hidden"
        try:
            os.symlink(hidden_inside, sym_to_hidden, target_is_directory=True)
            st_h, err_h = self._get("/api/plugins/zones/storage?zone=zone-a&subpath=visible_to_hidden")
            self.assertEqual(st_h, 400, err_h)
            self.assertEqual(err_h["errorDetail"]["code"], "INVALID_SUBPATH")
        except OSError:
            pass

        # 6. P1-2: Deleting last custom override MUST NOT resurrect legacy top-level manifest["zoneStorage"]["zones"]
        #    AND audit entries contain before/after diff
        legacy_yaml = self.root / "legacy-zone-storage.yaml"
        legacy_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "zoneStorage": {
                        "zones": {
                            "zone-legacy": {"mountPath": "/mnt/legacy-ghost"},
                        }
                    },
                    "plugins": {
                        "providers": {"static-ssh": {"enabled": False}, "slurm-nodes": {"enabled": False}, "mock": {"enabled": False}},
                        "modules": {
                            "zones": {
                                "enabled": True,
                                "zones": {
                                    "zone-only": {"mountPath": "/mnt/zone-updated", "probeNode": "node-c-remote"},
                                },
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        app = create_hub_asgi_app(
            self.root / "hub-legacy-reset",
            mock_mode=False,
            monitoring_mode="on-demand",
            kernel_config={"ssh": {"binary": str(self.ssh_bin)}},
            plugins_config_path=legacy_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        with TestClient(app) as client:
            r_del = client.delete("/api/plugins/zones/storage/zone-only")
            self.assertEqual(r_del.status_code, 200, r_del.text)
            self.assertTrue(r_del.json()["reset"])

            r_list = client.get("/api/plugins/zones/storage")
            self.assertEqual(r_list.status_code, 200)
            z_ids = [z["zone"] for z in r_list.json()["zones"]]
            self.assertNotIn("zone-legacy", z_ids)
            self.assertNotIn("zone-only", z_ids)

            audit_entries = app.state.hub_kernel.hub_store.list_audit(limit=10)
            reset_audit = next(e for e in audit_entries if e["action"] == "zones.storage.reset")
            self.assertEqual(reset_audit["detail"]["before"]["mountPath"], "/mnt/zone-updated")
            self.assertIsNone(reset_audit["detail"]["after"])

            # 7. P1-2: Validation errors on plugin manifest MUST NOT be bypassed by PUT/DELETE
            app.state.hub_kernel.registry._errors = [{"code": "TEST_INVALID", "message": "broken yaml"}]
            r_err = client.put(
                "/api/plugins/zones/storage/zone-new",
                json={"mountPath": "/mnt/zone-updated"},
            )
            self.assertEqual(r_err.status_code, 409, r_err.text)
            self.assertEqual(r_err.json()["errorDetail"]["code"], "MANIFEST_INVALID")

        # 8. P2-5: Markdown table cell escaping neutralizes backticks, pipes, and newlines
        escaped = _escape_md_table_code("evil`|cell\n|row2")
        self.assertNotIn("\n", escaped)
        self.assertIn("\\|", escaped)
        self.assertIn("\\`", escaped)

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

    def test_zone_cloud_and_cloud_tagged_nodes_excluded_from_shared_storage_probing(self) -> None:
        """Cloud containers (`zone-cloud` / `cloud`-tagged zones & scheduler features) are NEVER probed for /mnt/zone-shared."""
        cloud_ssh_log = self.root / "cloud_zone_ssh.log"
        cloud_ssh_bin = _install_fake_ssh_mount_probe(self.root / "cloud_bin", cloud_ssh_log)

        class _StubSlurmScheduler:
            id = "slurm"

            def is_available(self) -> bool:
                return True

            def list_nodes(self) -> list[dict]:
                return [
                    {
                        "name": "cloud-autodl-p6000",
                        "partitions": ["zone-cloud"],
                        "features": ["zone-cloud", "cloud", "autodl", "rtx_pro_6000"],
                        "state": ["IDLE"],
                    },
                    {
                        "name": "cloud-autodl-burst",
                        "partitions": ["zone-burst"],
                        "features": ["zone-burst", "cloud", "autodl"],
                        "state": ["IDLE"],
                    },
                    {
                        "name": "node-a-local",
                        "partitions": ["zone-a"],
                        "features": ["zone-a", "fp16"],
                        "state": ["IDLE"],
                    },
                ]

        cfg = {
            "ssh": {"binary": str(cloud_ssh_bin)},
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
                                "id": "cloud-autodl-p6000",
                                "name": "Cloud AutoDL PRO 6000",
                                "host": "198.51.100.77",
                                "user": "root",
                                "port": 28123,
                                "os": "linux",
                                "accelerator": "nvidia",
                                "zone": "zone-cloud",
                                "features": ["zone-cloud", "cloud", "autodl"],
                                "tags": ["cloud", "autodl", "slurm-attached"],
                            },
                            {
                                "id": "cloud-autodl-burst",
                                "name": "Cloud Burst Container",
                                "host": "198.51.100.78",
                                "user": "root",
                                "port": 28124,
                                "os": "linux",
                                "accelerator": "nvidia",
                                "zone": "zone-burst",
                                "features": ["zone-burst", "cloud", "autodl"],
                                "tags": ["cloud", "autodl", "slurm-attached"],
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
                        "zones": {
                            "zone-a": {
                                "label": "Zone A Local",
                                "mountPath": str(self.zone_a_dir),
                                "local": True,
                            }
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
            # Register our deterministic scheduler returning both zone-cloud and zone-a nodes
            kernel.plugin_host.register_scheduler(_StubSlurmScheduler(), enabled=True)
            kernel.plugin_host._refresh_schedulers()
            app = create_hub_asgi_app(kernel=kernel, enable_legacy_api=False)
            with TestClient(app) as client:
                r = client.get("/api/plugins/zones/storage")
                self.assertEqual(r.status_code, 200, r.text)
                zone_ids = [z["zone"] for z in r.json()["zones"]]
                self.assertEqual(zone_ids, ["zone-a"])
                self.assertNotIn("zone-cloud", zone_ids)
                self.assertNotIn("zone-burst", zone_ids)
                self.assertNotIn("cloud", zone_ids)

                # Explicit lookup for unconfigured zone-cloud -> 404 ZONE_NOT_FOUND
                r_cloud = client.get("/api/plugins/zones/storage?zone=zone-cloud")
                self.assertEqual(r_cloud.status_code, 404, r_cloud.text)
                self.assertEqual(r_cloud.json()["errorDetail"]["code"], "ZONE_NOT_FOUND")

                # Zero SSH probes were ever issued to cloud containers for /mnt/zone-shared!
                self.assertFalse(cloud_ssh_log.exists(), "Cloud containers must never be probed via SSH for /mnt/zone-shared")
        finally:
            kernel.stop()


class TestAsgiFastApiAndOfficialFastMcp(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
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

            # Trailing slash `/mcp/` also works without redirect and returns all 32 tools + annotations
            r_list = client.post(
                "/mcp/",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                headers=self._mcp_headers(),
                follow_redirects=False,
            )
            self.assertEqual(r_list.status_code, 200, r_list.text)
            tools = r_list.json()["result"]["tools"]
            names = {t["name"] for t in tools}
            self.assertEqual(len(tools), 32, sorted(names))
            self.assertIn("slurm_stage_files", names)
            self.assertIn("slurm_wait_jobs", names)
            self.assertIn("slurm_update_job", names)
            self.assertIn("slurm_reserve_node", names)
            self.assertIn("zone_storage_info", names)
            self.assertIn("zone_storage_update", names)
            self.assertIn("zone_storage_reset", names)
            self.assertIn("slurm_job_logs", names)
            self.assertIn("preemption_status", names)
            self.assertIn("scnet_hpc_queues", names)
            self.assertIn("scnet_hpc_jobs", names)
            self.assertIn("scnet_hpc_submit", names)
            self.assertIn("scnet_hpc_cancel", names)
            self.assertIn("scnet_efile_ls", names)
            self.assertIn("cloud_slurm_attach", names)
            self.assertIn("cloud_slurm_detach", names)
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

    def test_mcp_api_key_zone_storage_browse_update_reset_and_rbac(self) -> None:
        """Verify MCP zone_storage_info(subpath), zone_storage_update, and zone_storage_reset via Personal API Keys."""
        nested = self.zone_dir / "models" / "dlm"
        nested.mkdir(parents=True)
        (nested / "adapter.safetensors").write_text("ok", encoding="utf-8")

        ssh_log = self.root / "mcp_zone_ssh.log"
        ssh_bin = _install_fake_ssh_mount_probe(self.root / "mcp_bin", ssh_log)
        fa_yaml = self.root / "plugins-mcp-zones.yaml"
        fa_yaml.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": 1,
                    "auth": {"strategy": "forward-auth"},
                    "ssh": {"binary": str(ssh_bin)},
                    "plugins": {
                        "auth": {
                            "forward-auth": {
                                "enabled": True,
                                "trustProxyHeaders": True,
                                "trustedProxies": ["127.0.0.1", "testclient"],
                                "adminGroups": ["admins"],
                            }
                        },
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
                                        "zone": "zone-c",
                                    }
                                ],
                            },
                            "slurm-nodes": {"enabled": False},
                            "mock": {"enabled": False},
                        },
                        "modules": {
                            "zones": {
                                "enabled": True,
                                "defaultMountPath": "/mnt/zone-shared",
                                "cacheTtlSeconds": 30,
                                "zones": {
                                    "zone-a": {"mountPath": str(self.zone_dir), "local": True},
                                },
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        app = create_hub_asgi_app(
            self.root / "hub-mcp-apikey",
            mock_mode=False,
            monitoring_mode="on-demand",
            kernel_config={"ssh": {"binary": str(ssh_bin)}},
            plugins_config_path=fa_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        admin_fwd = {"X-Auth-Request-User": "rootadmin", "X-Auth-Request-Groups": "admins"}
        writer_fwd = {"X-Auth-Request-User": "alice", "X-Auth-Request-Groups": "researchers"}
        viewer_fwd = {"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "viewer"}

        with TestClient(app, base_url="http://127.0.0.1:8800", client=("127.0.0.1", 50000)) as client:
            # 1. Mint real Personal API keys for admin, writer, and viewer
            def _mint(fwd_hdrs: dict[str, str], name: str) -> str:
                r = client.post("/api/plugins/account-bindings/api-keys", headers=fwd_hdrs, json={"name": name})
                self.assertEqual(r.status_code, 200, r.text)
                return str(r.json()["apiKey"]["apiKey"])

            admin_key = _mint(admin_fwd, "Admin MCP Key")
            writer_key = _mint(writer_fwd, "Writer MCP Key")
            viewer_key = _mint(viewer_fwd, "Viewer MCP Key")

            def _mcp_call(api_key: str, tool_name: str, arguments: dict) -> tuple[int, dict]:
                r = client.post(
                    "/mcp",
                    headers=self._mcp_headers({"Authorization": f"Bearer {api_key}"}),
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": arguments},
                    },
                    follow_redirects=False,
                )
                return r.status_code, r.json()

            # 2. Viewer API key can browse nested subpath via MCP zone_storage_info
            st_info, res_info = _mcp_call(
                viewer_key,
                "zone_storage_info",
                {"zone": "zone-a", "subpath": "models/dlm"},
            )
            self.assertEqual(st_info, 200, res_info)
            self.assertFalse(res_info["result"]["isError"], res_info)
            info_payload = json.loads(res_info["result"]["content"][0]["text"])
            self.assertEqual(info_payload["zone"]["subpath"], "models/dlm")
            self.assertEqual(
                info_payload["zone"]["entries"],
                [{"name": "adapter.safetensors", "kind": "file"}],
            )

            # 3. Non-admin (viewer + writer) API keys DENIED on zone_storage_update & zone_storage_reset via /mcp and REST
            for non_admin_key in (viewer_key, writer_key):
                st_u, res_u = _mcp_call(
                    non_admin_key,
                    "zone_storage_update",
                    {"zone": "zone-e", "mount_path": "/mnt/zone-updated", "probe_node": "node-c-remote"},
                )
                self.assertEqual(st_u, 200)
                self.assertTrue(res_u["result"]["isError"], res_u)
                err_u = json.loads(res_u["result"]["content"][0]["text"])
                self.assertEqual(err_u["code"], "FORBIDDEN")

                st_r, res_r = _mcp_call(
                    non_admin_key,
                    "zone_storage_reset",
                    {"zone": "zone-a", "confirm": True},
                )
                self.assertEqual(st_r, 200)
                self.assertTrue(res_r["result"]["isError"], res_r)
                err_r = json.loads(res_r["result"]["content"][0]["text"])
                self.assertEqual(err_r["code"], "FORBIDDEN")

                r_rest_put = client.put(
                    "/api/plugins/zones/storage/zone-e",
                    headers={"Authorization": f"Bearer {non_admin_key}"},
                    json={"mountPath": "/mnt/zone-updated"},
                )
                self.assertEqual(r_rest_put.status_code, 403)

            # 4. Admin API key calling zone_storage_update via /mcp SUCCEEDS (200), persists, re-probes, and audits
            st_au, res_au = _mcp_call(
                admin_key,
                "zone_storage_update",
                {
                    "zone": "zone-e",
                    "mount_path": "/mnt/zone-updated",
                    "probe_node": "node-c-remote",
                    "note": "Managed via Admin MCP API Key",
                },
            )
            self.assertEqual(st_au, 200, res_au)
            self.assertFalse(res_au["result"]["isError"], res_au)
            au_payload = json.loads(res_au["result"]["content"][0]["text"])
            self.assertTrue(au_payload["ok"])
            self.assertTrue(au_payload["persisted"])
            self.assertEqual(au_payload["zone"]["zone"], "zone-e")
            self.assertEqual(au_payload["zone"]["mountPath"], "/mnt/zone-updated")
            self.assertEqual(au_payload["zone"]["health"], "healthy")
            self.assertEqual(au_payload["zone"]["config"]["note"], "Managed via Admin MCP API Key")
            self.assertEqual(
                au_payload["zone"]["entries"],
                [{"name": "new-weights", "kind": "dir"}, {"name": "index.yaml", "kind": "file"}],
            )

            disk_cfg = yaml.safe_load(fa_yaml.read_text(encoding="utf-8"))
            self.assertIn("zone-e", disk_cfg["plugins"]["modules"]["zones"]["zones"])

            # 5. Admin API key calling zone_storage_reset without confirm=True -> CONFIRMATION_REQUIRED
            st_nc, res_nc = _mcp_call(
                admin_key,
                "zone_storage_reset",
                {"zone": "zone-e", "confirm": False},
            )
            self.assertEqual(st_nc, 200)
            self.assertTrue(res_nc["result"]["isError"], res_nc)
            self.assertEqual(
                json.loads(res_nc["result"]["content"][0]["text"])["code"],
                "CONFIRMATION_REQUIRED",
            )

            # 6. Admin API key calling zone_storage_reset with confirm=True -> SUCCEEDS (200) and persists removal
            st_ar, res_ar = _mcp_call(
                admin_key,
                "zone_storage_reset",
                {"zone": "zone-e", "confirm": True},
            )
            self.assertEqual(st_ar, 200, res_ar)
            self.assertFalse(res_ar["result"]["isError"], res_ar)
            ar_payload = json.loads(res_ar["result"]["content"][0]["text"])
            self.assertTrue(ar_payload["ok"])
            self.assertTrue(ar_payload["reset"])
            self.assertTrue(ar_payload["persisted"])

            disk_cfg_after = yaml.safe_load(fa_yaml.read_text(encoding="utf-8"))
            self.assertNotIn("zone-e", disk_cfg_after["plugins"]["modules"]["zones"]["zones"])

            hub_store = app.state.hub_kernel.hub_store
            self.assertIsNotNone(hub_store)
            audit_actions = [e["action"] for e in hub_store.list_audit(limit=50)]
            self.assertIn("zones.storage.update", audit_actions)
            self.assertIn("zones.storage.reset", audit_actions)

    def test_asgi_security_middleware_multi_value_headers_single_unquote_and_mcp_parity(self) -> None:
        """Real TCP wire tests for P0 ASGI security fixes: multi-value ForwardAuth headers, middleware (no 405 bypass), single unquote, /api & /mcp/* 404, auth-before-disabled /mcp."""
        proxy_secret = "asgi-p0-wire-secret"
        fa_yaml = self.root / "plugins-asgi-p0.yaml"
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
                                "trustedProxies": ["127.0.0.1", "::1"],
                                "sharedSecretHeader": "x-rexp-proxy-secret",
                                "sharedSecret": proxy_secret,
                                "userHeader": "x-auth-request-user",
                                "fallbackUserHeader": "x-forwarded-user",
                                "emailHeader": "x-auth-request-email",
                                "groupsHeader": "x-auth-request-groups",
                                "adminGroups": ["admins"],
                                "writerGroups": ["writers"],
                            }
                        },
                        "modules": {
                            "ai-mcp": {"enabled": True},
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        app = create_hub_asgi_app(
            self.root / "hub-asgi-p0",
            mock_mode=True,
            monitoring_mode="on-demand",
            plugins_config_path=fa_yaml,
            web_root=self.web_dist,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        # Register a real echo route on hub_kernel.router to verify single percent-decoding parity
        app.state.hub_kernel.router.get(
            "/api/plugins/echo/:item",
            lambda req: {"item": req["params"]["item"]},
        )

        def _raw_http_send(
            port: int,
            method: str,
            raw_target: str,
            header_pairs: list[tuple[str, str]],
            body: bytes = b"",
        ) -> tuple[int, dict[str, str], bytes]:
            with socket.create_connection(("127.0.0.1", port), timeout=10.0) as sock:
                has_host = any(k.lower() == "host" for k, _ in header_pairs)
                lines = [f"{method} {raw_target} HTTP/1.1"]
                if not has_host:
                    lines.append(f"Host: 127.0.0.1:{port}")
                if body and not any(k.lower() == "content-length" for k, _ in header_pairs):
                    lines.append(f"Content-Length: {len(body)}")
                lines.append("Connection: close")
                for k, v in header_pairs:
                    lines.append(f"{k}: {v}")
                req = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body
                sock.sendall(req)
                chunks: list[bytes] = []
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
            raw = b"".join(chunks)
            head_bytes, _, resp_body = raw.partition(b"\r\n\r\n")
            head_lines = head_bytes.decode("latin-1").split("\r\n")
            status = int(head_lines[0].split(" ", 2)[1])
            resp_hdrs: dict[str, str] = {}
            for ln in head_lines[1:]:
                if ":" in ln:
                    hk, hv = ln.split(":", 1)
                    resp_hdrs[hk.strip().lower()] = hv.strip()
            return status, resp_hdrs, resp_body

        srv = _UvicornThread(app)
        srv.start()
        try:
            valid_admin = [
                ("X-Rexp-Proxy-Secret", proxy_secret),
                ("X-Auth-Request-User", "alice"),
                ("X-Auth-Request-Email", "alice@example.org"),
                ("X-Auth-Request-Groups", "admins"),
            ]

            # Control: single valid ForwardAuth headers -> 200 OK
            st_ok, _, raw_ok = _raw_http_send(srv.port, "GET", "/api/me", valid_admin)
            self.assertEqual(st_ok, 200, raw_ok)
            self.assertEqual(json.loads(raw_ok)["user"]["id"], "alice")

            # 1. Duplicate ForwardAuth headers MUST fail closed with 401 across /api/me, /mcp, /events, /api/stream
            dup_cases = [
                ("dup-user", valid_admin + [("X-Auth-Request-User", "root")]),
                (
                    "dup-fallback-user",
                    [
                        ("X-Rexp-Proxy-Secret", proxy_secret),
                        ("X-Forwarded-User", "alice"),
                        ("X-Forwarded-User", "admin"),
                        ("X-Auth-Request-Groups", "admins"),
                    ],
                ),
                ("dup-email", valid_admin + [("X-Auth-Request-Email", "evil@example.org")]),
                ("dup-groups", valid_admin + [("X-Auth-Request-Groups", "viewer")]),
                ("dup-secret", valid_admin + [("X-Rexp-Proxy-Secret", proxy_secret)]),
            ]
            for label, hdrs in dup_cases:
                st_me, _, _ = _raw_http_send(srv.port, "GET", "/api/me", hdrs)
                self.assertEqual(st_me, 401, f"{label} must fail 401 on /api/me")
                st_sse, _, _ = _raw_http_send(srv.port, "HEAD", "/events", hdrs)
                self.assertEqual(st_sse, 401, f"{label} must fail 401 on /events")
                st_mcp, _, _ = _raw_http_send(
                    srv.port,
                    "POST",
                    "/mcp",
                    hdrs
                    + [
                        ("Content-Type", "application/json"),
                        ("Accept", "application/json, text/event-stream"),
                    ],
                    b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}',
                )
                self.assertEqual(st_mcp, 401, f"{label} must fail 401 on /mcp")

            # Duplicate X-Forwarded-Proto MUST be rejected with 400 BAD_REQUEST
            dup_proto_hdrs = valid_admin + [
                ("X-Forwarded-Proto", "https"),
                ("X-Forwarded-Proto", "http"),
                ("Origin", f"http://127.0.0.1:{srv.port}"),
                ("Content-Type", "application/json"),
            ]
            st_proto_post, _, raw_proto = _raw_http_send(
                srv.port, "POST", "/api/plugins/jobs/submit", dup_proto_hdrs, b"{}"
            )
            self.assertEqual(st_proto_post, 400, raw_proto)
            self.assertEqual(json.loads(raw_proto)["errorDetail"]["code"], "BAD_REQUEST")

            st_proto_get, _, raw_proto_g = _raw_http_send(
                srv.port,
                "GET",
                "/api/ai/config",
                valid_admin + [("X-Forwarded-Proto", "https"), ("X-Forwarded-Proto", "http")],
            )
            self.assertEqual(st_proto_get, 400, raw_proto_g)

            # 2. ASGI middleware prevents 405 bypass on unmatched methods AND OPTIONS /api/* returns 204
            st_opt_hz, hdrs_opt_hz, _ = _raw_http_send(srv.port, "OPTIONS", "/api/healthz", [])
            self.assertEqual(st_opt_hz, 204)
            self.assertIn("OPTIONS", hdrs_opt_hz.get("access-control-allow-methods", ""))

            st_opt_evil, _, _ = _raw_http_send(
                srv.port, "OPTIONS", "/api/healthz", [("Host", "evil.example.com")]
            )
            self.assertEqual(st_opt_evil, 403)

            st_del_evil, _, _ = _raw_http_send(
                srv.port, "DELETE", "/api/healthz", [("Host", "evil.example.com")]
            )
            self.assertEqual(st_del_evil, 403)

            st_post_root_evil, _, _ = _raw_http_send(
                srv.port, "POST", "/", [("Host", "evil.example.com")]
            )
            self.assertEqual(st_post_root_evil, 403)

            st_post_root_dup_host, _, _ = _raw_http_send(
                srv.port,
                "POST",
                "/",
                [("Host", f"127.0.0.1:{srv.port}"), ("Host", "evil.example.com")],
            )
            self.assertEqual(st_post_root_dup_host, 400)

            st_del_sfs, _, _ = _raw_http_send(
                srv.port, "DELETE", "/api/healthz", [("Sec-Fetch-Site", "cross-site")]
            )
            self.assertEqual(st_del_sfs, 403)

            # 3. Eliminate double URL-unquoting (1:1 parity with http_api.py)
            st_pct25, _, raw_pct25 = _raw_http_send(
                srv.port, "GET", "/api/plugins/echo/a%252Fb", valid_admin
            )
            self.assertEqual(st_pct25, 200, raw_pct25)
            self.assertEqual(json.loads(raw_pct25)["item"], "a%2Fb")

            st_pct2f, _, raw_pct2f = _raw_http_send(
                srv.port, "GET", "/api/plugins/echo/a%2Fb", valid_admin
            )
            self.assertEqual(st_pct2f, 200, raw_pct2f)
            self.assertEqual(json.loads(raw_pct2f)["item"], "a/b")

            # Fallback when raw_path is omitted from synthetic ASGI scope: still NO double-unquote!
            captured: dict = {"status": 0, "body": b""}

            async def _call_no_raw_path() -> None:
                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/api/plugins/echo/a%2Fb",
                    "query_string": b"",
                    "headers": [
                        (b"host", f"127.0.0.1:{srv.port}".encode("latin-1")),
                        *[(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in valid_admin],
                    ],
                    "client": ("127.0.0.1", 50000),
                    "server": ("127.0.0.1", srv.port),
                }

                async def _recv():
                    return {"type": "http.request", "body": b"", "more_body": False}

                async def _send(msg):
                    if msg["type"] == "http.response.start":
                        captured["status"] = msg["status"]
                    elif msg["type"] == "http.response.body":
                        captured["body"] += msg.get("body", b"")

                await app(scope, _recv, _send)

            asyncio.run(_call_no_raw_path())
            self.assertEqual(captured["status"], 200, captured["body"])
            self.assertEqual(json.loads(captured["body"])["item"], "a%2Fb")

            # 4. SPA catch-all MUST NEVER swallow `/api` or `/mcp/<subpath>` (always 404 JSON err_envelope)
            for meth, bad_path in (
                ("GET", "/api"),
                ("GET", "/api/"),
                ("GET", "/mcp/unknown"),
                ("GET", "/mcp/v1/tools"),
                ("POST", "/mcp/unknown"),
            ):
                st_nf, hdrs_nf, raw_nf = _raw_http_send(srv.port, meth, bad_path, [])
                self.assertEqual(st_nf, 404, f"{meth} {bad_path} expected 404, got {st_nf}: {raw_nf!r}")
                self.assertIn("application/json", hdrs_nf.get("content-type", ""))
                self.assertEqual(json.loads(raw_nf)["errorDetail"]["code"], "NOT_FOUND")

            # 5. Auth MUST run BEFORE disabled-module check on `/mcp` (401 unauth vs 404 auth)
            app.state.hub_kernel.plugin_host.set_enabled("modules", "ai-mcp", False)
            try:
                mcp_body = b'{"jsonrpc":"2.0","id":9,"method":"tools/list"}'
                mcp_extra = [
                    ("Content-Type", "application/json"),
                    ("Accept", "application/json, text/event-stream"),
                ]
                st_unauth_off, _, _ = _raw_http_send(srv.port, "POST", "/mcp", mcp_extra, mcp_body)
                self.assertEqual(st_unauth_off, 401, "Unauthenticated /mcp must return 401 even when ai-mcp is disabled")

                st_auth_off, _, raw_auth_off = _raw_http_send(
                    srv.port, "POST", "/mcp", valid_admin + mcp_extra, mcp_body
                )
                self.assertEqual(st_auth_off, 404, raw_auth_off)
                self.assertEqual(json.loads(raw_auth_off)["errorDetail"]["code"], "NOT_FOUND")
            finally:
                app.state.hub_kernel.plugin_host.set_enabled("modules", "ai-mcp", True)

            # 6. Triple-transport parity (Round-2 + Milestone 4 30-tool parity):
            #    (a) Shared stdlib MCP metadata helpers match all 30 MCP_TOOL_SPECS entries
            from rexp.hub.plugins.modules.ai_mcp import (
                MCP_TOOL_SPECS,
                get_mcp_tool_annotations_dict,
                get_mcp_tool_description,
            )

            self.assertEqual(len(MCP_TOOL_SPECS), 32)
            for spec in MCP_TOOL_SPECS:
                tname = spec["name"]
                self.assertEqual(get_mcp_tool_description(tname), spec["description"])
                self.assertEqual(get_mcp_tool_annotations_dict(tname), spec["annotations"])
            self.assertEqual(get_mcp_tool_description("nonexistent_tool"), "")
            self.assertEqual(get_mcp_tool_annotations_dict("nonexistent_tool"), {})

            #    (b) ASGI POST /mcp rejects non-standard JSON NaN / Infinity / -Infinity / 1e999 / -1e999 (incl. nested & batch) with HTTP 400 -32700
            mcp_hdrs = valid_admin + [
                ("Content-Type", "application/json"),
                ("Accept", "application/json, text/event-stream"),
            ]
            bad_json_payloads = (
                b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"monitor_snapshot","arguments":{"min_free_vram_gb":NaN}}}',
                b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"monitor_snapshot","arguments":{"min_free_vram_gb":Infinity}}}',
                b'{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"monitor_snapshot","arguments":{"min_free_vram_gb":-Infinity}}}',
                b'{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"monitor_snapshot","arguments":{"min_free_vram_gb":1e999}}}',
                b'{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"monitor_snapshot","arguments":{"min_free_vram_gb":-1e999}}}',
                b'{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"slurm_report_job","arguments":{"job_id":"1","metrics":{"nested":{"loss":1e999}}}}}',
                b'[{"jsonrpc":"2.0","id":7,"method":"ping"},{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"monitor_snapshot","arguments":{"min_free_vram_gb":-1e999}}}]',
                b"\xff\xfe",
            )
            for bad_json in bad_json_payloads:
                st_nan, _, raw_nan = _raw_http_send(srv.port, "POST", "/mcp", mcp_hdrs, bad_json)
                self.assertEqual(st_nan, 400, f"Expected 400 for {bad_json!r}, got {st_nan}: {raw_nan!r}")
                parsed_nan = json.loads(raw_nan)
                self.assertEqual(parsed_nan["jsonrpc"], "2.0")
                self.assertIsNone(parsed_nan["id"])
                self.assertEqual(parsed_nan["error"]["code"], -32700)

            #    (b2) Exact 30-tool inputSchema property-key equality across HTTP /mcp, ASGI FastMCP, and Stdio MCP (P1-14)
            from rexp.hub.mcp import build_hub_mcp
            from rexp.hub.plugins.modules.ai_mcp import get_mcp_tool_input_schema

            stdio_30 = build_hub_mcp(base_url=f"http://127.0.0.1:{srv.port}", include_legacy=False)
            http_prop_map = {
                spec["name"]: set((get_mcp_tool_input_schema(spec["name"]).get("properties") or {}).keys())
                for spec in MCP_TOOL_SPECS
            }
            asgi_prop_map = {
                tool.name: set((tool.inputSchema.get("properties") or {}).keys())
                for tool in asyncio.run(app.state.fastmcp.list_tools())
            }
            stdio_prop_map = {
                tool.name: set((tool.inputSchema.get("properties") or {}).keys())
                for tool in asyncio.run(stdio_30.list_tools())
            }
            self.assertEqual(set(http_prop_map.keys()), set(asgi_prop_map.keys()))
            self.assertEqual(set(http_prop_map.keys()), set(stdio_prop_map.keys()))
            for tname in sorted(http_prop_map):
                self.assertEqual(
                    http_prop_map[tname],
                    asgi_prop_map[tname],
                    f"HTTP vs ASGI inputSchema properties mismatch for {tname}",
                )
                self.assertEqual(
                    http_prop_map[tname],
                    stdio_prop_map[tname],
                    f"HTTP vs Stdio inputSchema properties mismatch for {tname}",
                )
            self.assertTrue(
                {"stage_id", "stage_target_dir", "inline_files"}
                <= http_prop_map["slurm_submit_job"]
            )
            self.assertFalse(
                {"stageId", "stageTargetDir", "inlineFiles"}
                & http_prop_map["slurm_submit_job"]
            )
            self.assertIn("ttlSeconds", http_prop_map["slurm_stage_files"])
            self.assertNotIn("ttl_seconds", http_prop_map["slurm_stage_files"])
            self.assertIn("ttlSeconds", asgi_prop_map["slurm_stage_files"])
            self.assertIn("ttlSeconds", stdio_prop_map["slurm_stage_files"])

            st_sk, _, raw_sk = _raw_http_send(srv.port, "GET", "/api/ai/skill?format=json", valid_admin)
            self.assertEqual(st_sk, 200, raw_sk)
            sk_md = json.loads(raw_sk)["markdown"]
            self.assertIn("stage_id", sk_md)
            self.assertIn("inline_files", sk_md)
            self.assertIn("stage_target_dir", sk_md)

            #    (c) ASGI unmatched-method POST /not-a-route returns REXP err_envelope (NOT FastAPI {"detail": ...})
            st_405, _, raw_405 = _raw_http_send(
                srv.port,
                "POST",
                "/not-a-route",
                [("Content-Type", "application/json")],
                b"{}",
            )
            self.assertEqual(st_405, 405, raw_405)
            body_405 = json.loads(raw_405)
            self.assertFalse(body_405["ok"])
            self.assertEqual(body_405["errorDetail"]["code"], "METHOD_NOT_ALLOWED")
            self.assertNotIn("detail", body_405)

            #    (d) Stdlib HTTP server (make_hub_server) ALSO rejects duplicate X-Forwarded-Proto with 400
            #        AND rejects 1e999 / -1e999 (single, nested, batch) on POST /mcp with HTTP 400 -32700!
            http_srv = make_hub_server(
                str(self.root / "hub-http-dup-proto"),
                "127.0.0.1",
                0,
                mock_mode=True,
                monitoring_mode="on-demand",
            )
            http_thread = threading.Thread(target=http_srv.serve_forever, daemon=True)
            http_thread.start()
            try:
                st_http_dup_proto, _, raw_http_dup_proto = _raw_http_send(
                    http_srv.server_port,
                    "GET",
                    "/api/healthz",
                    [("X-Forwarded-Proto", "https"), ("X-Forwarded-Proto", "http")],
                )
                self.assertEqual(st_http_dup_proto, 400, raw_http_dup_proto)

                for bad_json in bad_json_payloads:
                    st_hnan, _, raw_hnan = _raw_http_send(
                        http_srv.server_port,
                        "POST",
                        "/mcp",
                        [("Content-Type", "application/json")],
                        bad_json,
                    )
                    self.assertEqual(st_hnan, 400, f"stdlib /mcp expected 400 for {bad_json!r}, got {st_hnan}: {raw_hnan!r}")
                    parsed_hnan = json.loads(raw_hnan)
                    self.assertEqual(parsed_hnan["jsonrpc"], "2.0")
                    self.assertIsNone(parsed_hnan["id"])
                    self.assertEqual(parsed_hnan["error"]["code"], -32700)
            finally:
                http_srv.shutdown()
                http_srv.server_close()
                http_thread.join(timeout=3.0)

            # 7. Milestone 3 Part 3A: ASGI Slurm Job File Staging (JSON + binary streaming, HEAD, dual-auth download, submit + FastMCP)
            import hashlib
            from rexp.hub.job_staging import build_deterministic_tar_gz
            from rexp.hub.plugins.modules.jobs import get_stage_store

            alice_writer = [
                ("X-Rexp-Proxy-Secret", proxy_secret),
                ("X-Auth-Request-User", "alice_w"),
                ("X-Auth-Request-Groups", "writers"),
            ]
            bob_writer = [
                ("X-Rexp-Proxy-Secret", proxy_secret),
                ("X-Auth-Request-User", "bob_w"),
                ("X-Auth-Request-Groups", "writers"),
            ]
            viewer_hdrs = [
                ("X-Rexp-Proxy-Secret", proxy_secret),
                ("X-Auth-Request-User", "view_u"),
                ("X-Auth-Request-Groups", "viewers"),
            ]

            # 7a. Binary streaming upload by viewer -> 403 BEFORE disk write
            tgz_data, _ = build_deterministic_tar_gz(
                [{"path": "train.py", "content": "print('ASGI_STAGE_OK')\n"}]
            )
            tgz_sha = hashlib.sha256(tgz_data).hexdigest()
            st_v_bin, _, _ = _raw_http_send(
                srv.port,
                "POST",
                "/api/plugins/jobs/stage",
                viewer_hdrs + [("Content-Type", "application/gzip")],
                tgz_data,
            )
            self.assertEqual(st_v_bin, 403)

            # 7b. Binary streaming upload by alice_w -> 200 with SHA-256 stageId
            st_a_bin, _, raw_a_bin = _raw_http_send(
                srv.port,
                "POST",
                "/api/plugins/jobs/stage",
                alice_writer
                + [
                    ("Content-Type", "application/gzip"),
                    ("X-REXP-Stage-Label", "asgi-bin"),
                    ("X-REXP-Stage-Sha256", tgz_sha),
                ],
                tgz_data,
            )
            self.assertEqual(st_a_bin, 200, raw_a_bin)
            self.assertEqual(json.loads(raw_a_bin)["stageId"], tgz_sha)

            # 7c. HEAD /api/plugins/jobs/stages/:stageId -> owner 200, non-owner bob_w 404 (no existence oracle), missing 404
            st_hd_ok, hd_hdrs, hd_body = _raw_http_send(
                srv.port, "HEAD", f"/api/plugins/jobs/stages/{tgz_sha}", alice_writer
            )
            self.assertEqual(st_hd_ok, 200)
            self.assertEqual(hd_body, b"")
            self.assertEqual(hd_hdrs.get("x-rexp-stage-sha256"), tgz_sha)

            st_hd_bob, _, _ = _raw_http_send(
                srv.port, "HEAD", f"/api/plugins/jobs/stages/{tgz_sha}", bob_writer
            )
            self.assertEqual(st_hd_bob, 404)

            st_hd_nf, _, _ = _raw_http_send(
                srv.port, "HEAD", f"/api/plugins/jobs/stages/{'f' * 64}", alice_writer
            )
            self.assertEqual(st_hd_nf, 404)

            # 7d. Dual-auth GET /download: scoped HMAC Bearer header bypasses ForwardAuth; ?token= query param REJECTED (401); tampered -> 401; non-owner bob_w -> 404!
            stage_store = get_stage_store(app.state.hub_kernel)
            hmac_tok = stage_store.issue_download_token(tgz_sha, ttl_s=3600)
            st_dl_qs, _, _ = _raw_http_send(
                srv.port,
                "GET",
                f"/api/plugins/jobs/stages/{tgz_sha}/download?token={hmac_tok}",
                [],
            )
            self.assertEqual(st_dl_qs, 401, "Query-string ?token= must be rejected on ASGI stage download (P2-14)")

            st_dl_tok, dl_hdrs, dl_body = _raw_http_send(
                srv.port,
                "GET",
                f"/api/plugins/jobs/stages/{tgz_sha}/download",
                [("Authorization", f"Bearer {hmac_tok}")],
            )
            self.assertEqual(st_dl_tok, 200)
            self.assertEqual(dl_hdrs.get("x-rexp-stage-sha256"), tgz_sha)
            self.assertEqual(dl_body, tgz_data)

            bad_hmac = hmac_tok[:-1] + ("0" if hmac_tok[-1] != "0" else "1")
            st_dl_bad, _, _ = _raw_http_send(
                srv.port,
                "GET",
                f"/api/plugins/jobs/stages/{tgz_sha}/download",
                [("Authorization", f"Bearer {bad_hmac}")],
            )
            self.assertEqual(st_dl_bad, 401)

            st_dl_bob, _, _ = _raw_http_send(
                srv.port,
                "GET",
                f"/api/plugins/jobs/stages/{tgz_sha}/download",
                bob_writer,
            )
            self.assertEqual(st_dl_bob, 404)

            # 7e. FastMCP slurm_stage_files + slurm_submit_job(inline_files=...) over real ASGI `/mcp`!
            mcp_alice = alice_writer + [
                ("Content-Type", "application/json"),
                ("Accept", "application/json, text/event-stream"),
            ]
            st_fm_stage, _, raw_fm_stage = _raw_http_send(
                srv.port,
                "POST",
                "/mcp",
                mcp_alice,
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 71,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_stage_files",
                            "arguments": {
                                "label": "fastmcp-stage",
                                "files": [{"path": "run.py", "content": "print('FASTMCP_STAGE')\n"}],
                            },
                        },
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_fm_stage, 200, raw_fm_stage)
            fm_stage_doc = json.loads(raw_fm_stage)
            self.assertFalse(fm_stage_doc["result"]["isError"], fm_stage_doc)
            fm_stage_payload = json.loads(fm_stage_doc["result"]["content"][0]["text"])
            self.assertEqual(len(fm_stage_payload["stageId"]), 64)

            st_fm_sub, _, raw_fm_sub = _raw_http_send(
                srv.port,
                "POST",
                "/mcp",
                mcp_alice,
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 72,
                        "method": "tools/call",
                        "params": {
                            "name": "slurm_submit_job",
                            "arguments": {
                                "name": "fastmcp-inline-job",
                                "command": "python run.py",
                                "inline_files": [{"path": "run.py", "content": "print('FASTMCP_INLINE')\n"}],
                            },
                        },
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_fm_sub, 200, raw_fm_sub)
            fm_sub_doc = json.loads(raw_fm_sub)
            self.assertFalse(fm_sub_doc["result"]["isError"], fm_sub_doc)
            fm_sub_payload = json.loads(fm_sub_doc["result"]["content"][0]["text"])
            self.assertEqual(len(fm_sub_payload["details"]["stageId"]), 64)
            self.assertIn(fm_sub_payload["jobId"], stage_store.list_pinned_jobs(fm_sub_payload["details"]["stageId"]))
        finally:
            srv.stop()

    def test_p1_15_serve_hub_asgi_disables_uvicorn_proxy_headers_and_blocks_forged_xff(self) -> None:
        """P1-15 regression: serve_hub_asgi passes proxy_headers=False so forged X-Forwarded-For cannot spoof trustedProxies."""
        import ast
        import inspect
        import uvicorn
        from rexp.hub.asgi import serve_hub_asgi

        # 1. Verify serve_hub_asgi passes proxy_headers=False explicitly to uvicorn.run(...)
        src = inspect.getsource(serve_hub_asgi)
        tree = ast.parse(src)
        uvicorn_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run"
        ]
        self.assertTrue(uvicorn_calls, "Expected uvicorn.run(...) call inside serve_hub_asgi")
        has_proxy_headers_false = any(
            kw.arg == "proxy_headers"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is False
            for call in uvicorn_calls
            for kw in call.keywords
        )
        self.assertTrue(
            has_proxy_headers_false,
            "serve_hub_asgi MUST pass proxy_headers=False to uvicorn.run(...)",
        )

        # 2. Real TCP Uvicorn server configured with proxy_headers=False and remote trustedProxies (198.51.100.10):
        #    A local client connecting from 127.0.0.1 forging X-Forwarded-For: 198.51.100.10 MUST receive 401!
        proxy_secret = "p1-15-proxy-secret"
        fa_yaml = self.root / "p1-15-plugins.yaml"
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
                                "trustedProxies": ["198.51.100.10"],
                                "sharedSecret": proxy_secret,
                                "adminGroups": ["admins"],
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        app = create_hub_asgi_app(
            self.root / "hub-p1-15",
            mock_mode=True,
            monitoring_mode="on-demand",
            plugins_config_path=fa_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        cfg = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="critical",
            access_log=False,
            proxy_headers=False,
        )
        server = uvicorn.Server(cfg)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        deadline = time.monotonic() + 10.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(server.started, "Uvicorn server failed to start")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
            try:
                conn.request(
                    "GET",
                    "/api/me",
                    headers={
                        "Host": f"127.0.0.1:{port}",
                        "X-Forwarded-For": "198.51.100.10",
                        "X-Forwarded-Proto": "https",
                        "X-Rexp-Proxy-Secret": proxy_secret,
                        "X-Auth-Request-User": "spoofed-admin",
                        "X-Auth-Request-Groups": "admins",
                    },
                )
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(
                    resp.status,
                    401,
                    f"Forged X-Forwarded-For MUST fail 401 when proxy_headers=False, got {resp.status}: {body!r}",
                )
            finally:
                conn.close()
        finally:
            server.should_exit = True
            t.join(timeout=10.0)

    def test_asgi_native_async_wait_45_concurrent_nonblocking_429_and_cancel_slot_release(self) -> None:
        """P0-3 regression: 45 concurrent ASGI waits must not block event loop/thread pool, enforce 429 cap, and release slots on cancel."""
        import asyncio
        import httpx
        from rexp.hub.plugins.modules.jobs import get_job_wait_broker

        proxy_secret = "p0-3-wait-secret"
        fa_yaml = self.root / "p0-3-wait-plugins.yaml"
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
                                "trustedProxies": ["127.0.0.1/32"],
                                "sharedSecret": proxy_secret,
                                "adminGroups": ["admins"],
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        app = create_hub_asgi_app(
            self.root / "hub-p0-3-wait",
            mock_mode=True,
            monitoring_mode="always",
            plugins_config_path=fa_yaml,
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )

        srv = _UvicornThread(app)
        srv.start()
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            broker = get_job_wait_broker(app.state.hub_kernel)

            def _user_headers(idx: int) -> dict[str, str]:
                return {
                    "X-Rexp-Proxy-Secret": proxy_secret,
                    "X-Auth-Request-User": f"waiter-{idx}",
                    "X-Auth-Request-Groups": "admins",
                    "Content-Type": "application/json",
                }

            async def _exercise() -> None:
                # Use raw async TCP connections for the 45 concurrent wait requests so closing them
                # deterministically sends TCP FIN/RST across both Linux and Windows ProactorEventLoop
                # (httpx task cancellation alone does not close pooled sockets promptly on Windows).
                wait_body_bytes = json.dumps(
                    {
                        "jobIds": ["101"],
                        "timeoutSeconds": 15,
                        "pollIntervalSeconds": 2,
                        "mode": "all",
                    }
                ).encode("utf-8")

                writers: list[asyncio.StreamWriter] = []
                readers: list[asyncio.StreamReader] = []

                async def _open_and_send(i: int) -> tuple[int, asyncio.StreamReader, asyncio.StreamWriter]:
                    reader, writer = await asyncio.open_connection("127.0.0.1", srv.port)
                    req_raw = (
                        f"POST /api/plugins/jobs/wait HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{srv.port}\r\n"
                        f"X-Rexp-Proxy-Secret: {proxy_secret}\r\n"
                        f"X-Auth-Request-User: waiter-{i % 9}\r\n"
                        f"X-Auth-Request-Groups: admins\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(wait_body_bytes)}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("utf-8") + wait_body_bytes
                    writer.write(req_raw)
                    await writer.drain()
                    return i, reader, writer

                async def _read_status(reader: asyncio.StreamReader) -> int:
                    status_line = await reader.readline()
                    if not status_line:
                        return 0
                    parts = status_line.decode("latin1", errors="replace").split()
                    return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

                opened = await asyncio.gather(*[_open_and_send(i) for i in range(45)])
                for _, r, w in opened:
                    readers.append(r)
                    writers.append(w)

                read_tasks = [asyncio.create_task(_read_status(r)) for r in readers]

                # Wait briefly until excess requests have returned 429 and active slots hit cap (32)
                ready_deadline = time.monotonic() + 4.0
                while time.monotonic() < ready_deadline:
                    done_count = sum(1 for t in read_tasks if t.done())
                    if done_count >= 13 and broker._active_total >= 32:
                        break
                    await asyncio.sleep(0.05)

                limits = httpx.Limits(max_connections=20, max_keepalive_connections=20)
                async with httpx.AsyncClient(base_url=base_url, timeout=15.0, limits=limits) as client:
                    # 1. Verify GET /api/plugins/jobs/status stays fast (< 500ms) while all 32 waiters are active
                    probe_t0 = time.monotonic()
                    status_resp = await client.get("/api/plugins/jobs/status", headers=_user_headers(0))
                    probe_elapsed = time.monotonic() - probe_t0
                    self.assertEqual(status_resp.status_code, 200, status_resp.text)
                    self.assertLess(
                        probe_elapsed,
                        0.5,
                        f"GET /api/plugins/jobs/status took {probe_elapsed:.3f}s (>= 0.5s) during 32 active ASGI waits",
                    )

                    # 2. Verify excess waiters received 429 TOO_MANY_REQUESTS
                    done_tasks = [t for t in read_tasks if t.done()]
                    pending_indices = [idx for idx, t in enumerate(read_tasks) if not t.done()]
                    statuses_done = [t.result() for t in done_tasks]
                    count_429 = sum(1 for s in statuses_done if s == 429)
                    self.assertEqual(
                        count_429,
                        13,
                        f"Expected 13 excess waiters to get 429 (45 - 32 global cap), got {count_429}; done={statuses_done}",
                    )
                    self.assertEqual(len(pending_indices), 32, f"Expected 32 active waits, got {len(pending_indices)}")

                    # 3. Verify FastMCP slurm_wait_jobs also shares the same broker (returns 429 isError while saturated)
                    mcp_resp = await client.post(
                        "/mcp",
                        json={
                            "jsonrpc": "2.0",
                            "id": 901,
                            "method": "tools/call",
                            "params": {
                                "name": "slurm_wait_jobs",
                                "arguments": {
                                    "job_ids": ["101"],
                                    "timeout_seconds": 1,
                                    "poll_interval_seconds": 0.5,
                                    "mode": "any",
                                },
                            },
                        },
                        headers={
                            **_user_headers(0),
                            "Accept": "application/json, text/event-stream",
                        },
                    )
                    self.assertEqual(mcp_resp.status_code, 200, mcp_resp.text)
                    mcp_doc = mcp_resp.json()
                    self.assertTrue(mcp_doc["result"]["isError"], mcp_doc)
                    self.assertIn("TOO_MANY_REQUESTS", mcp_doc["result"]["content"][0]["text"])

                    # 4. Close all 32 active TCP sockets and verify slots are cleanly released well before the 15s timeout
                    cancel_t0 = time.monotonic()
                    for w in writers:
                        try:
                            w.close()
                        except Exception:
                            pass
                    for t in read_tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*read_tasks, return_exceptions=True)

                    release_deadline = time.monotonic() + 3.0
                    while broker._active_total > 0 and time.monotonic() < release_deadline:
                        await asyncio.sleep(0.05)
                    release_elapsed = time.monotonic() - cancel_t0
                    self.assertEqual(
                        broker._active_total,
                        0,
                        f"Waiter slots leaked after disconnect: active_total={broker._active_total}, by_user={broker._active_by_user}",
                    )
                    self.assertEqual(broker._active_by_user, {})
                    self.assertLess(release_elapsed, 3.0, f"Disconnected waits took too long to release slots: {release_elapsed:.3f}s")

                    # 5. Fresh HTTP wait AND FastMCP slurm_wait_jobs succeed immediately after slot release!
                    fresh_http = await client.post(
                        "/api/plugins/jobs/wait",
                        json={"jobIds": ["101"], "timeoutSeconds": 1, "pollIntervalSeconds": 0.5, "mode": "all"},
                        headers=_user_headers(0),
                    )
                    self.assertEqual(fresh_http.status_code, 200, fresh_http.text)
                    self.assertTrue(fresh_http.json().get("ok"))
                    self.assertTrue(fresh_http.json().get("timedOut"))

                    fresh_mcp = await client.post(
                        "/mcp",
                        json={
                            "jsonrpc": "2.0",
                            "id": 902,
                            "method": "tools/call",
                            "params": {
                                "name": "slurm_wait_jobs",
                                "arguments": {
                                    "job_ids": ["101"],
                                    "timeout_seconds": 1,
                                    "poll_interval_seconds": 0.5,
                                    "mode": "all",
                                },
                            },
                        },
                        headers={
                            **_user_headers(0),
                            "Accept": "application/json, text/event-stream",
                        },
                    )
                    self.assertEqual(fresh_mcp.status_code, 200, fresh_mcp.text)
                    fresh_mcp_doc = fresh_mcp.json()
                    self.assertFalse(fresh_mcp_doc["result"]["isError"], fresh_mcp_doc)
                    self.assertTrue(json.loads(fresh_mcp_doc["result"]["content"][0]["text"]).get("ok"))

                    # Final slot check: 0 slots held
                    self.assertEqual(broker._active_total, 0)

            asyncio.run(_exercise())
        finally:
            srv.stop()


class WindowsWslZoneProbeTests(unittest.TestCase):
    def test_windows_node_uses_wsl_base64_wrapper_and_strips_utf16_nuls(self) -> None:
        from rexp.hub.plugins.modules.zones import _probe_remote_mount

        captured_cmds: list[str] = []

        class _FakeRunner:
            def exec(self, target, cmd, timeout_s=10.0):
                captured_cmds.append(cmd)
                self.assert_target = target
                # Decode the base64 payload from `wsl -- sh -c "printf %s <b64> | base64 -d | sh"`
                import base64 as _b64, re as _re
                m = _re.search(r"printf %s ([A-Za-z0-9+/=]+)", cmd)
                assert m is not None, f"Expected base64 WSL wrapper, got: {cmd!r}"
                inner = _b64.b64decode(m.group(1)).decode("utf-8")
                m_pfx = _re.search(r"(REXP_ZM_[0-9a-f]+_)", inner)
                assert m_pfx is not None
                pfx = m_pfx.group(1)
                # Simulate wsl.exe UTF-16LE warning preamble with NUL bytes followed by clean markers
                utf16_banner = "w\x00s\x00l\x00:\x00 warning\x00\n"
                stdout = (
                    utf16_banner
                    + f"{pfx}EXISTS=1\n"
                    + f"{pfx}MOUNTED=0\n"
                    + f"{pfx}REALROOT=/mnt/zone-shared\n"
                    + f"{pfx}FORBIDDEN_ROOT=0\n"
                    + f"{pfx}TOTAL=2\n"
                    + "wsl_models/\n"
                    + "hf_hub/\n"
                )
                return {"ok": True, "returncode": 0, "stdout": stdout, "stderr": ""}

        res = _probe_remote_mount(
            _FakeRunner(),
            {"alias": "et-99"},
            "/mnt/zone-shared",
            is_windows=True,
        )
        self.assertEqual(len(captured_cmds), 1)
        self.assertTrue(captured_cmds[0].startswith("wsl -- sh -c "))
        self.assertTrue(res["exists"])
        self.assertEqual(res["health"], "directory_only")
        self.assertEqual([e["name"] for e in res["entries"]], ["hf_hub", "wsl_models"])
        self.assertEqual(res["error"], "")


if __name__ == "__main__":
    unittest.main()
