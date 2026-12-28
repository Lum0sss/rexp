from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from rexp.hub.http_api import make_hub_server
from rexp.hub.plugins.modules.zones import (
    _build_inode_usage,
    _build_remote_probe_command,
    _inode_exhausted_warning,
    _is_inode_exhausted,
    _probe_local_mount,
    _probe_remote_mount,
)
from rexp.hub.kernel.ssh_runner import SshRunner


def _install_inode_ssh_shim(bin_dir: Path) -> Path:
    """Install a real executable ssh shim emitting various df -i INODES= scenarios."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "_fake_inode_ssh.py"
    script.write_text(
        "import re, sys\n"
        "full = ' '.join(sys.argv[1:])\n"
        "m = re.search(r'REXP_ZM_[0-9a-f]{12}_', full)\n"
        "pfx = m.group(0) if m else 'REXP_ZM_'\n"
        "if '/mnt/autodl-full/models' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/autodl-full\\n')\n"
        "    sys.stdout.write(f'{pfx}DF=536870912000 107374182400 429496729600\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=196608 196608 0\\n')\n"
        "    sys.stdout.write(f'{pfx}REALTARGET=/mnt/autodl-full/models\\n')\n"
        "    sys.stdout.write(f'{pfx}SUBPATH_EXISTS=1\\n')\n"
        "    sys.stdout.write('ckpt.bin\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=1\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/autodl-full' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/autodl-full\\n')\n"
        "    sys.stdout.write(f'{pfx}DF=536870912000 107374182400 429496729600\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=196608 196608 0\\n')\n"
        "    sys.stdout.write('models/\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=1\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/edge-995' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/edge-995\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=1000 995 5\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=0\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/edge-994' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/edge-994\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=1000 994 6\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=0\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/normal-fs' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/normal-fs\\n')\n"
        "    sys.stdout.write(f'{pfx}DF=100000000000 20000000000 80000000000\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=1000000 12345 987655\\n')\n"
        "    sys.stdout.write('datasets/\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=1\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/zero-inodes' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/zero-inodes\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=0 0 0\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=0\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/no-inodes-marker' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/no-inodes-marker\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=0\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/huge-995-many-free' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/huge-995-many-free\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=10000000 9950000 50000\\n')\n"
        "    sys.stdout.write(f'{pfx}READONLY=0\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=0\\n')\n"
        "    sys.exit(0)\n"
        "if '/mnt/ro-squashfs' in full:\n"
        "    sys.stdout.write(f'{pfx}MOUNTED=1\\n')\n"
        "    sys.stdout.write(f'{pfx}EXISTS=1\\n')\n"
        "    sys.stdout.write(f'{pfx}REALROOT=/mnt/ro-squashfs\\n')\n"
        "    sys.stdout.write(f'{pfx}INODES=50000 50000 0\\n')\n"
        "    sys.stdout.write(f'{pfx}READONLY=1\\n')\n"
        "    sys.stdout.write(f'{pfx}TOTAL=0\\n')\n"
        "    sys.exit(0)\n"
        "sys.stderr.write('unexpected mount path\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = bin_dir / "inode_ssh.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = bin_dir / "inode_ssh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
    return wrapper


class TestZoneInodeHelpersAndCommand(unittest.TestCase):
    def test_inode_helpers_thresholds_and_warning(self) -> None:
        self.assertIsNone(_build_inode_usage(0, 0, 0))
        self.assertIsNone(_build_inode_usage(-1, 0, 0))

        full = _build_inode_usage(196608, 196608, 0)
        self.assertEqual(
            full,
            {
                "totalInodes": 196608,
                "usedInodes": 196608,
                "availInodes": 0,
                "usedPct": 100.0,
            },
        )
        self.assertTrue(_is_inode_exhausted(full))
        warn = _inode_exhausted_warning(full)
        self.assertIn("100%", warn)
        self.assertIn("0 free inodes", warn)
        self.assertIn("ENOSPC", warn)

        # Boundary: 99.5% exhausted, 99.4% not exhausted
        at_995 = _build_inode_usage(1000, 995, 5)
        self.assertEqual(at_995["usedPct"], 99.5)
        self.assertTrue(_is_inode_exhausted(at_995))
        self.assertIn("99.50%", _inode_exhausted_warning(at_995))

        at_994 = _build_inode_usage(1000, 994, 6)
        self.assertEqual(at_994["usedPct"], 99.4)
        self.assertFalse(_is_inode_exhausted(at_994))
        self.assertEqual(_inode_exhausted_warning(at_994), "")

        # Available == 0 even if usedPct < 99.5 (reserved inodes for root)
        reserved_full = _build_inode_usage(1000, 900, 0)
        self.assertTrue(_is_inode_exhausted(reserved_full))

        # P2-18: >= 99.5% used with >= 10000 free inodes MUST NOT false-alarm as exhausted!
        huge_many_free = _build_inode_usage(10_000_000, 9_950_000, 50_000)
        self.assertEqual(huge_many_free["usedPct"], 99.5)
        self.assertFalse(_is_inode_exhausted(huge_many_free))
        self.assertEqual(_inode_exhausted_warning(huge_many_free), "")

        # Boundary: 99.5% with 9999 free inodes -> exhausted; with 10000 free inodes -> NOT exhausted
        at_9999 = _build_inode_usage(2_000_000, 1_990_001, 9_999)
        self.assertTrue(_is_inode_exhausted(at_9999))
        at_10000 = _build_inode_usage(2_000_000, 1_990_000, 10_000)
        self.assertFalse(_is_inode_exhausted(at_10000))

        # P2-18: Read-only mount reporting IFree=0 MUST NOT false-alarm!
        self.assertFalse(_is_inode_exhausted(full, read_only=True))
        self.assertEqual(_inode_exhausted_warning(full, read_only=True), "")

        self.assertFalse(_is_inode_exhausted(None))
        self.assertEqual(_inode_exhausted_warning(None), "")

    def test_remote_probe_command_includes_df_inodes_and_valid_posix_syntax(self) -> None:
        pfx = "REXP_ZM_0123456789ab_"
        cmd_root = _build_remote_probe_command("/mnt/shared", max_entries=50, marker_prefix=pfx)
        cmd_sub = _build_remote_probe_command("/mnt/shared", max_entries=50, subpath="models", marker_prefix=pfx)

        self.assertIn("df -i -P -- .", cmd_root)
        self.assertIn(f"{pfx}INODES=%s %s %s", cmd_root)
        self.assertIn(f"{pfx}READONLY=1", cmd_root)
        self.assertIn('df -i -P -- "$rp/"', cmd_sub)
        self.assertIn(f"{pfx}INODES=%s %s %s", cmd_sub)
        self.assertIn(f"{pfx}READONLY=1", cmd_sub)

        bash_bin = shutil.which("bash")
        if bash_bin:
            for name, cmd in (("root", cmd_root), ("subpath", cmd_sub)):
                with self.subTest(variant=name):
                    proc = subprocess.run(
                        [bash_bin, "--posix", "-n"],
                        input=cmd,
                        text=True,
                        capture_output=True,
                        timeout=10,
                    )
                    self.assertEqual(proc.returncode, 0, msg=f"bash -n failed: {proc.stderr}")

    @unittest.skipUnless(os.name == "posix", "Real /bin/sh df -i -P execution runs on POSIX")
    def test_remote_probe_command_executes_real_df_inodes_on_posix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pfx = "REXP_ZM_abcdef012345_"
            cmd = _build_remote_probe_command(tmp, max_entries=20, marker_prefix=pfx)
            proc = subprocess.run(
                ["/bin/sh", "-c", cmd],
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn(f"{pfx}EXISTS=1", proc.stdout)
            m = re.search(rf"^{pfx}INODES=(\d+) (\d+) (\d+)$", proc.stdout, flags=re.MULTILINE)
            # Some virtual container filesystems report '-' for df -i; when numeric, verify structure
            if m:
                total_i, used_i, avail_i = int(m.group(1)), int(m.group(2)), int(m.group(3))
                self.assertGreaterEqual(total_i, 0)
                self.assertGreaterEqual(used_i, 0)
                self.assertGreaterEqual(avail_i, 0)


class TestZoneInodeProbesAndHttpReport(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.ssh_bin = _install_inode_ssh_shim(self.root / "bin")
        self.runner = SshRunner(binary=str(self.ssh_bin))
        self.ssh_target = {"host": "198.51.100.42", "user": "tester", "port": 22}

    def tearDown(self) -> None:
        try:
            self.runner.stop_all()
        except Exception:
            pass
        self._td.cleanup()

    def test_probe_remote_mount_parses_inodes_and_detects_exhaustion(self) -> None:
        # 1. Exhausted (196608/196608, 0 free)
        res_full = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/autodl-full")
        self.assertEqual(res_full["health"], "healthy")
        self.assertEqual(
            res_full["inodeUsage"],
            {
                "totalInodes": 196608,
                "usedInodes": 196608,
                "availInodes": 0,
                "usedPct": 100.0,
            },
        )
        self.assertTrue(res_full["inodeExhausted"])
        self.assertIn("ENOSPC", res_full["warning"])

        # 2. Subpath also reports inode exhaustion
        res_sub = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/autodl-full", subpath="models")
        self.assertEqual(res_sub["health"], "healthy")
        self.assertTrue(res_sub["inodeExhausted"])
        self.assertEqual(res_sub["inodeUsage"]["availInodes"], 0)
        self.assertEqual(res_sub["entries"], [{"name": "ckpt.bin", "kind": "file"}])

        # 3. Threshold 99.5% vs 99.4%
        res_995 = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/edge-995")
        self.assertTrue(res_995["inodeExhausted"])
        self.assertEqual(res_995["inodeUsage"]["usedPct"], 99.5)
        self.assertIn("ENOSPC", res_995["warning"])

        res_994 = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/edge-994")
        self.assertFalse(res_994["inodeExhausted"])
        self.assertEqual(res_994["inodeUsage"]["usedPct"], 99.4)
        self.assertEqual(res_994["warning"], "")

        # 4. Normal inode usage
        res_ok = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/normal-fs")
        self.assertEqual(res_ok["health"], "healthy")
        self.assertEqual(
            res_ok["inodeUsage"],
            {
                "totalInodes": 1000000,
                "usedInodes": 12345,
                "availInodes": 987655,
                "usedPct": 1.23,
            },
        )
        self.assertFalse(res_ok["inodeExhausted"])
        self.assertEqual(res_ok["warning"], "")

        # 5. Zero inodes or missing INODES= marker -> inodeUsage=None, inodeExhausted=False
        res_zero = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/zero-inodes")
        self.assertIsNone(res_zero["inodeUsage"])
        self.assertFalse(res_zero["inodeExhausted"])
        self.assertEqual(res_zero["warning"], "")

        res_none = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/no-inodes-marker")
        self.assertIsNone(res_none["inodeUsage"])
        self.assertFalse(res_none["inodeExhausted"])
        self.assertEqual(res_none["warning"], "")

        # 6. P2-18: Large filesystem at 99.5% with 50,000 free inodes -> NOT exhausted
        res_huge = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/huge-995-many-free")
        self.assertEqual(res_huge["inodeUsage"]["usedPct"], 99.5)
        self.assertEqual(res_huge["inodeUsage"]["availInodes"], 50000)
        self.assertFalse(res_huge["readOnly"])
        self.assertFalse(res_huge["inodeExhausted"])
        self.assertEqual(res_huge["warning"], "")

        # 7. P2-18: Read-only filesystem reporting IFree=0 -> readOnly=True, inodeExhausted=False, zero warning!
        res_ro = _probe_remote_mount(self.runner, self.ssh_target, "/mnt/ro-squashfs")
        self.assertEqual(res_ro["inodeUsage"]["availInodes"], 0)
        self.assertTrue(res_ro["readOnly"])
        self.assertFalse(res_ro["inodeExhausted"])
        self.assertEqual(res_ro["warning"], "")

    def test_probe_local_mount_reports_statvfs_inodes(self) -> None:
        local_dir = self.root / "local_zone"
        local_dir.mkdir()
        (local_dir / "model.bin").write_bytes(b"abc")

        res = _probe_local_mount(str(local_dir))
        self.assertTrue(res["exists"])
        self.assertIn("inodeUsage", res)
        self.assertIn("inodeExhausted", res)
        self.assertIn("warning", res)
        if hasattr(os, "statvfs"):
            st = os.statvfs(str(local_dir))
            if st.f_files > 0:
                iu = res["inodeUsage"]
                self.assertIsInstance(iu, dict)
                self.assertGreater(iu["totalInodes"], 0)
                self.assertGreaterEqual(iu["usedPct"], 0.0)
                self.assertLessEqual(iu["usedPct"], 100.0)
            else:
                self.assertIsNone(res["inodeUsage"])
        else:
            self.assertIsNone(res["inodeUsage"])
            self.assertFalse(res["inodeExhausted"])
            self.assertEqual(res["warning"], "")

    def test_zones_http_storage_report_exposes_inode_usage_exhausted_and_warning(self) -> None:
        kernel_cfg = {
            "ssh": {"binary": str(self.ssh_bin)},
            "plugins": {
                "providers": {
                    "static-ssh": {
                        "enabled": True,
                        "hosts": [
                            {
                                "id": "node-remote-1",
                                "name": "Remote Probe Node",
                                "host": "198.51.100.42",
                                "user": "tester",
                                "port": 22,
                                "os": "linux",
                                "accelerator": "none",
                                "noGpu": True,
                                "zone": "zone-full",
                            }
                        ],
                    },
                    "slurm-nodes": {"enabled": False},
                    "mock": {"enabled": False},
                },
                "modules": {
                    "zones": {
                        "enabled": True,
                        "cacheTtlSeconds": 30,
                        "zones": {
                            "zone-full": {
                                "label": "AutoDL Exhausted Zone",
                                "mountPath": "/mnt/autodl-full",
                                "probeNode": "node-remote-1",
                            },
                            "zone-ok": {
                                "label": "Healthy Normal Zone",
                                "mountPath": "/mnt/normal-fs",
                                "probeNode": "node-remote-1",
                            },
                            "zone-ro": {
                                "label": "Read-Only Archive Zone",
                                "mountPath": "/mnt/ro-squashfs",
                                "probeNode": "node-remote-1",
                            },
                        },
                    }
                },
            },
        }
        server = make_hub_server(
            str(self.root / "hub"),
            "127.0.0.1",
            0,
            kernel_config=kernel_cfg,
            monitoring_mode="on-demand",
            sqlite_path=":memory:",
            sse_coalesce_ms=50,
            sse_heartbeat_ms=250,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10.0)
            try:
                conn.request("GET", "/api/plugins/zones/storage")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()

            self.assertEqual(resp.status, 200, body)
            by_zone = {z["zone"]: z for z in body["zones"]}

            z_full = by_zone["zone-full"]
            self.assertEqual(z_full["health"], "healthy")
            self.assertTrue(z_full["inodeExhausted"])
            self.assertEqual(
                z_full["inodeUsage"],
                {
                    "totalInodes": 196608,
                    "usedInodes": 196608,
                    "availInodes": 0,
                    "usedPct": 100.0,
                },
            )
            self.assertIn("ENOSPC", z_full["warning"])

            z_ok = by_zone["zone-ok"]
            self.assertEqual(z_ok["health"], "healthy")
            self.assertFalse(z_ok["inodeExhausted"])
            self.assertEqual(z_ok["inodeUsage"]["availInodes"], 987655)
            self.assertEqual(z_ok["warning"], "")

            z_ro = by_zone["zone-ro"]
            self.assertEqual(z_ro["health"], "healthy")
            self.assertTrue(z_ro["readOnly"])
            self.assertFalse(z_ro["inodeExhausted"])
            self.assertEqual(z_ro["warning"], "")
        finally:
            server.shutdown()
            thread.join(timeout=3.0)
            server.server_close()


if __name__ == "__main__":
    unittest.main()
