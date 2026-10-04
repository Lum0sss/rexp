"""Project requirements are checked before any environment is changed."""

from __future__ import annotations

import sys
import os
import subprocess
import zipfile
from pathlib import Path
from unittest import mock

from rexp.core.paths import Paths
from rexp.server.dependencies import check_project_dependencies, install_project_dependencies
from tests.helpers import PlatformTestCase


class TestProjectDependencies(PlatformTestCase):
    def test_installs_checked_requirements_into_isolated_environment(self):
        self.create_project()
        requirements = self.root / "research" / "p1" / "v1" / "requirements.txt"
        requirements.write_text("demo-pkg==0.1\n", encoding="utf-8")
        wheels = self.root.parent / "wheels"
        wheels.mkdir()
        wheel = wheels / "demo_pkg-0.1-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("demo_pkg/__init__.py", "VALUE = 1\n")
            archive.writestr(
                "demo_pkg-0.1.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: demo-pkg\nVersion: 0.1\n",
            )
            archive.writestr(
                "demo_pkg-0.1.dist-info/WHEEL",
                "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            )
            archive.writestr("demo_pkg-0.1.dist-info/RECORD", "")
        environment = self.root.parent / "deps-venv"
        subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.run_cli("node", "env", "add", "research", "--python", str(python))
        before = check_project_dependencies(Paths(self.root), "p1", "v1", "research")
        self.assertEqual(before["requirements"][0]["status"], "missing")
        with mock.patch.dict(os.environ, {"PIP_NO_INDEX": "1", "PIP_FIND_LINKS": str(wheels)}):
            record = install_project_dependencies(
                Paths(self.root), "p1", "v1", "research", before["sha256"]
            )
        self.assertTrue(record["after"]["ready"])
        self.assertEqual(record["after"]["requirements"][0]["installed"], "0.1")
        self.assertTrue(Path(record["record_file"]).is_file())

    def test_check_reports_missing_package_and_blocks_platform_install(self):
        self.create_project()
        requirements = self.root / "research" / "p1" / "v1" / "requirements.txt"
        requirements.write_text("package-that-is-not-installed-xyz==1.0\n", encoding="utf-8")
        self.run_cli("node", "env", "add", "research", "--python", sys.executable)
        report = check_project_dependencies(Paths(self.root), "p1", "v1", "research")
        self.assertEqual(report["python"], sys.executable)
        self.assertEqual(report["requirements"][0]["status"], "missing")
        self.assertFalse(report["ready"])
        self.assertTrue(report["is_platform_python"])
        with self.assertRaisesRegex(ValueError, "changed since the check"):
            install_project_dependencies(Paths(self.root), "p1", "v1", "research", "bad-hash")
        with self.assertRaisesRegex(RuntimeError, "platform Python"):
            install_project_dependencies(Paths(self.root), "p1", "v1", "research", report["sha256"])

    def test_rejects_pip_options_and_requires_explicit_install_confirmation(self):
        self.create_project()
        requirements = self.root / "research" / "p1" / "v1" / "requirements.txt"
        requirements.write_text("-r ../../other.txt\n", encoding="utf-8")
        self.run_cli("node", "env", "add", "research", "--python", sys.executable)
        with self.assertRaisesRegex(ValueError, "pip options/includes"):
            check_project_dependencies(Paths(self.root), "p1", "v1", "research")
        requirements.write_text("some-package[extra]>=1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "extras are not supported"):
            check_project_dependencies(Paths(self.root), "p1", "v1", "research")
        denied = self.run_cli(
            "project", "deps", "install", "p1", "v1", "--environment", "research",
            "--sha256", "anything", check=False,
        )
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn("--yes", denied.stdout + denied.stderr)
