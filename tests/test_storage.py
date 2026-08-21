"""Storage unit tests: atomic checkpoints, checksums, artifacts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rexp.core.storage import (
    latest_checkpoint,
    list_checkpoints,
    save_artifact,
    save_checkpoint,
)


class TestStorage(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_checkpoint_history_and_latest(self):
        save_checkpoint(self.run_dir, 1, {"a": 1})
        save_checkpoint(self.run_dir, 2, {"a": 2})
        latest = latest_checkpoint(self.run_dir)
        self.assertEqual(latest["progress"], 2)
        self.assertEqual(latest["payload"]["a"], 2)
        self.assertEqual(len(list_checkpoints(self.run_dir)), 2)

    def test_corrupt_checkpoint_is_detected(self):
        save_checkpoint(self.run_dir, 1, {"a": 1})
        (self.run_dir / "checkpoints" / "ckpt_1.json").write_text("{corrupt", encoding="utf-8")
        self.assertIsNone(latest_checkpoint(self.run_dir))

    def test_artifact_types(self):
        save_artifact(self.run_dir, "m.json", {"x": 1})
        save_artifact(self.run_dir, "t.txt", "hello")
        save_artifact(self.run_dir, "b.bin", b"\x00\x01")
        self.assertTrue((self.run_dir / "artifacts" / "m.json").exists())
        self.assertTrue((self.run_dir / "artifacts" / "t.txt").exists())
        self.assertTrue((self.run_dir / "artifacts" / "b.bin").exists())

