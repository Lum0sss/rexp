"""Completeness and determinism tests for CI unittest sharding."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.helpers import REPO
from tools.run_test_shard import (
    discover_test_files,
    load_shard_suite,
    partition_shards,
    select_shard,
)

TESTS_DIR = REPO / "tests"
SHARD_SCRIPT = REPO / "tools" / "run_test_shard.py"


class TestCISharding(unittest.TestCase):
    def test_eight_shards_cover_all_tests_disjointly_and_non_empty(self):
        all_files = discover_test_files(TESTS_DIR)
        self.assertGreaterEqual(len(all_files), 8)

        shards = partition_shards(all_files, total=8, base_dir=TESTS_DIR)
        self.assertEqual(len(shards), 8)

        for idx, bucket in enumerate(shards, start=1):
            self.assertTrue(bucket, f"Shard {idx}/8 should not be empty")

        seen: set[Path] = set()
        for idx, bucket in enumerate(shards, start=1):
            bucket_set = set(bucket)
            self.assertEqual(len(bucket_set), len(bucket), f"Duplicate entries within shard {idx}")
            overlap = seen & bucket_set
            self.assertEqual(overlap, set(), f"Shard {idx} overlaps earlier shards: {overlap}")
            seen |= bucket_set

        self.assertEqual(seen, set(all_files))

    def test_sharding_is_deterministic_and_select_shard_matches_partition(self):
        all_files = discover_test_files(TESTS_DIR)
        first = partition_shards(all_files, total=8, base_dir=TESTS_DIR)
        second = partition_shards(list(reversed(all_files)), total=8, base_dir=TESTS_DIR)
        self.assertEqual(first, second)

        for idx in range(1, 9):
            self.assertEqual(
                select_shard(all_files, shard=idx, total=8, base_dir=TESTS_DIR),
                first[idx - 1],
            )

    def test_sharded_test_case_count_matches_full_discovery(self):
        all_files = discover_test_files(TESTS_DIR)
        shards = partition_shards(all_files, total=8, base_dir=TESTS_DIR)

        sharded_total = sum(
            load_shard_suite(bucket, tests_dir=TESTS_DIR).countTestCases()
            for bucket in shards
        )
        full_total = unittest.TestLoader().discover(
            start_dir=str(TESTS_DIR),
            pattern="test*.py",
            top_level_dir=str(TESTS_DIR),
        ).countTestCases()
        self.assertEqual(sharded_total, full_total)

    def test_temp_tree_subpackage_dedup_nonpackage_skip_empty_shard_and_sys_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fake_tests"
            pkg = root / "subpkg_shard_fixture"
            non_pkg = root / "not_a_pkg"
            pkg.mkdir(parents=True)
            non_pkg.mkdir(parents=True)

            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (root / "test_shard_dup_fixture.py").write_text(
                "import unittest\nclass T1(unittest.TestCase):\n    def test_a(self): pass\n",
                encoding="utf-8",
            )
            (root / "testalpha_fixture.py").write_text(
                "import unittest\nclass T2(unittest.TestCase):\n    def test_b(self): pass\n",
                encoding="utf-8",
            )
            (pkg / "test_shard_dup_fixture.py").write_text(
                "import unittest\nclass T3(unittest.TestCase):\n    def test_c(self): pass\n",
                encoding="utf-8",
            )
            # No __init__.py -> must be skipped just like unittest discover
            (non_pkg / "test_ignored_fixture.py").write_text(
                "import unittest\nclass T4(unittest.TestCase):\n    def test_d(self): pass\n",
                encoding="utf-8",
            )

            discovered = discover_test_files(root)
            rels = [p.relative_to(root).as_posix() for p in discovered]
            self.assertEqual(
                rels,
                [
                    "subpkg_shard_fixture/test_shard_dup_fixture.py",
                    "test_shard_dup_fixture.py",
                    "testalpha_fixture.py",
                ],
            )

            # Empty shard behavior when total > len(files)
            shards = partition_shards(discovered, total=5, base_dir=root)
            self.assertEqual(len(shards), 5)
            self.assertEqual(sum(1 for b in shards if not b), 2)

            before_path = list(sys.path)
            loaded_mods = [
                "subpkg_shard_fixture",
                "subpkg_shard_fixture.test_shard_dup_fixture",
                "test_shard_dup_fixture",
                "testalpha_fixture",
            ]
            try:
                counts = [load_shard_suite(b, tests_dir=root).countTestCases() for b in shards]
                self.assertEqual(sum(counts), 3)
                self.assertEqual(sys.path, before_path)
            finally:
                for mod in loaded_mods:
                    sys.modules.pop(mod, None)

    def test_invalid_shard_bounds_raise_errors(self):
        all_files = discover_test_files(TESTS_DIR)
        for bad_shard, bad_total in ((0, 8), (-1, 8), (9, 8), (1, 0), (1, -2)):
            with self.subTest(shard=bad_shard, total=bad_total):
                with self.assertRaises(ValueError):
                    select_shard(all_files, shard=bad_shard, total=bad_total, base_dir=TESTS_DIR)

        with self.assertRaises(ValueError):
            partition_shards(all_files, total=0, base_dir=TESTS_DIR)

        for cli_args in (["--shard", "0", "--total", "8"], ["--shard", "9", "--total", "8"]):
            res = subprocess.run(
                [sys.executable, str(SHARD_SCRIPT), *cli_args],
                cwd=REPO,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            self.assertNotEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
