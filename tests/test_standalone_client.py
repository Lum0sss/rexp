"""Standalone rexp_client package works against a live server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.api import PlatformApiServer
from tests.helpers import PlatformTestCase, REPO

CLIENT_ROOT = REPO / "client"


class TestStandaloneClient(PlatformTestCase):
    def setUp(self):
        super().setUp()
        self._client_cfg = tempfile.mkdtemp(prefix="rexp_saclient_") + "/client.yaml"
        os.environ["REXP_CLIENT_CONFIG"] = self._client_cfg

    def tearDown(self):
        os.environ.pop("REXP_CLIENT_CONFIG", None)
        if getattr(self, "api", None) is not None:
            self.api.stop()
            self.api_store.close()
        super().tearDown()

    def _rcli(self, *args):
        env = {
            **os.environ,
            "REXP_CLIENT_CONFIG": self._client_cfg,
            "PYTHONPATH": str(CLIENT_ROOT),
        }
        return subprocess.run(
            [sys.executable, "-m", "rexp_client.cli", *args],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_standalone_flow(self):
        paths = Paths(self.root)
        store = StateStore(paths)
        self.api = PlatformApiServer(paths, store, scheduler=None)
        self.api.start(host="127.0.0.1", port=8890)
        self.api_store = store
        time.sleep(1)

        r = self._rcli("config", "set", "--url", "http://127.0.0.1:8890")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self._rcli("ping")
        self.assertIn("OK", r.stdout)
        r = self._rcli("skills")
        skills = json.loads(r.stdout)
        self.assertIn("experiment-authoring", skills)

        r = self._rcli("project-create", "demo", "--version", "v1")
        self.assertEqual(r.returncode, 0, r.stderr)

        proj = Path(tempfile.mkdtemp(prefix="rexp_proj_"))
        (proj / "experiment").mkdir()
        (proj / "configs").mkdir()
        (proj / "experiment" / "experiment.py").write_text(
            "class Experiment:\n    def __init__(self, config, ctx): pass\n", encoding="utf-8"
        )
        (proj / "configs" / "smoke.yaml").write_text(
            "experiment:\n  name: toy\n  version: 1\n  target: {node: auto}\n  resources: {gpu_count: 0}\n",
            encoding="utf-8",
        )
        r = self._rcli("upload", "demo", "v1", str(proj))
        self.assertEqual(r.returncode, 0, r.stderr)

        cfg_path = str(self.root / "research" / "demo" / "v1" / "configs" / "smoke.yaml")
        r = self._rcli("submit", "demo", "v1", "--config", cfg_path)
        rec = json.loads(r.stdout)
        self.assertEqual(rec["run_id"], "run_001")
        self.assertIn("run_001", self._rcli("queue").stdout)
        self.assertIn("run_001", self._rcli("run", "run_001").stdout)
        self.assertIn("CANCELLED", self._rcli("cancel", "run_001").stdout)
