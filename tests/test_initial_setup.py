"""Initialization isolation, Conda discovery and reusable default analysis envs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from rexp.core.config import init_platform, load_nodes_config
from rexp.core.conda import environment_python, find_conda_exe
from rexp.server.setup import setup_default_environment
from rexp.server.scheduler import resolve_conda_python, _conda_cache
from tests.helpers import REPO


class TestInitialSetup(unittest.TestCase):
    def test_plugin_initialization_is_visible_to_plain_terminal_and_can_select_existing_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            env = {**os.environ, "REXP_HOME": str(Path(tmp) / "home"), "PLATFORM_ROOT": str(root)}
            command = [sys.executable, str(REPO / "lab.py"), "init", "--root", str(root), "--skip-default-env", "--yes"]
            subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            env.pop("PLATFORM_ROOT")
            result = subprocess.run([sys.executable, str(REPO / "lab.py"), "doctor", "--json"],
                                    env=env, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["platform_root"], str(root.resolve()))
            # Repeating setup preserves existing data and can explicitly save its root.
            (root / "preserve.txt").write_text("keep")
            subprocess.run(command + ["--save-default"], env=env, capture_output=True, text=True, check=True)
            self.assertEqual((root / "preserve.txt").read_text(), "keep")

    def test_conda_discovery_from_named_environment_and_base_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "miniconda"
            conda = base / "Scripts" / "conda.exe"
            conda.parent.mkdir(parents=True)
            conda.touch()
            prefix = base / "envs" / "platform"
            with mock.patch.dict(os.environ, {"CONDA_EXE": ""}), mock.patch("shutil.which", return_value=None), mock.patch.object(sys, "prefix", str(prefix)):
                self.assertEqual(find_conda_exe(), str(conda))
            python = environment_python(base)
            python.parent.mkdir(parents=True, exist_ok=True)
            python.touch()
            _conda_cache.pop("base", None)
            info = {"root_prefix": str(base), "envs": [str(base), str(prefix)]}
            with mock.patch("rexp.server.scheduler._find_conda_exe", return_value=str(conda)), mock.patch("rexp.server.scheduler.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(info))):
                self.assertEqual(resolve_conda_python("base"), str(python))
            _conda_cache.pop("base", None)

    def test_default_is_created_separate_and_registered_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = init_platform(Path(tmp) / "root")
            directory = Path(tmp) / "envs" / "rexp-default"
            python = environment_python(directory)
            python.parent.mkdir(parents=True)
            python.touch()
            info = [{"envs": []}, {"envs": [str(directory)]}]
            with mock.patch("rexp.server.setup.conda_info", side_effect=info), mock.patch("rexp.server.setup.find_conda_exe", return_value="conda"), mock.patch("rexp.server.setup.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="ready", stderr="")) as run:
                result = setup_default_environment(paths)
                self.assertTrue(result["created"])
                args = run.call_args_list[0].args[0]
                self.assertIn("numpy", args)
                self.assertNotIn("torch", args)
                registered = load_nodes_config(paths).environments["default"]
                self.assertEqual(registered.python, str(python))
                self.assertEqual(registered.conda_env, "rexp-default")
                self.assertFalse(setup_default_environment(paths)["registered"])
                self.assertEqual(run.call_count, 2)

    def test_failed_creation_keeps_root_and_does_not_register_unusable_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = init_platform(Path(tmp) / "root")
            with mock.patch("rexp.server.setup.conda_info", return_value={"envs": []}), mock.patch("rexp.server.setup.find_conda_exe", return_value="conda"), mock.patch("rexp.server.setup.subprocess.run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="download failed")):
                with self.assertRaisesRegex(RuntimeError, "download failed"):
                    setup_default_environment(paths)
            self.assertTrue(paths.platform_config().exists())
            self.assertNotIn("default", load_nodes_config(paths).environments)
