"""Compatibility of experiment descriptions and planned sample counts."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from rexp.core.paths import Paths
from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore


class TestRunMetadata(unittest.TestCase):
    def test_old_experiment_config_still_loads(self):
        config = ExperimentConfig.from_yaml_text("experiment:\n  name: old-run\n")
        self.assertIsNone(config.description)
        self.assertIsNone(config.total_samples)

    def test_planned_samples_must_be_positive_integer(self):
        for value in (0, -2, 1.5, "128"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                ExperimentConfig.model_validate({"name": "test", "total_samples": value})

    def test_existing_run_database_is_migrated_without_losing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = Paths(Path(directory))
            paths.state_db().parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(paths.state_db())
            connection.execute(
                "CREATE TABLE runs (run_id TEXT PRIMARY KEY, project TEXT NOT NULL, "
                "version TEXT NOT NULL, status TEXT NOT NULL, config_snapshot TEXT, progress REAL)"
            )
            connection.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                ("run_001", "legacy", "v1", "COMPLETED", "name: old-run\n", 12.0),
            )
            connection.commit()
            connection.close()
            store = StateStore(paths)
            try:
                old = store.get_run("run_001")
                self.assertEqual(old["progress"], 12.0)
                self.assertGreater(old['queue_order'], 0)
                self.assertIsNone(old['tune_yield'])
                self.assertIsNone(old["description"])
                self.assertIsNone(old["total_samples"])
                store.update_run("run_001", description="检测缓存休眠信号", total_samples=128)
                self.assertEqual(store.get_run("run_001")["total_samples"], 128)
            finally:
                store.close()
