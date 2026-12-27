"""Deterministic LPT-balanced unittest shard runner for parallel CI execution."""

from __future__ import annotations

import argparse
import fnmatch
import sys
import time
import unittest
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TESTS_DIR = REPO_ROOT / "tests"
DEFAULT_TOTAL_SHARDS = 8


def discover_test_files(tests_dir: Path = DEFAULT_TESTS_DIR) -> list[Path]:
    """Return all ``test*.py`` files under ``tests_dir`` matching ``unittest discover``.

    Recurses into subpackages that contain an ``__init__.py`` file (skipping
    ``__pycache__`` and hidden directories), matching ``unittest.TestLoader.discover``
    traversal semantics.
    """
    base = Path(tests_dir).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Tests directory does not exist: {base}")

    files: list[Path] = []

    def _walk(current: Path) -> None:
        for entry in sorted(current.iterdir(), key=lambda p: p.name):
            if entry.is_file():
                if fnmatch.fnmatch(entry.name, "test*.py"):
                    files.append(entry)
            elif entry.is_dir():
                if entry.name == "__pycache__" or entry.name.startswith("."):
                    continue
                if (entry / "__init__.py").is_file():
                    _walk(entry)

    _walk(base)
    files.sort(key=lambda p: p.relative_to(base).as_posix())
    return files


def partition_shards(
    files: Sequence[Path],
    total: int = DEFAULT_TOTAL_SHARDS,
    *,
    base_dir: Path | None = None,
) -> list[list[Path]]:
    """Partition ``files`` into ``total`` shards using deterministic LPT greedy balancing."""
    if total < 1:
        raise ValueError(f"total shards must be >= 1, got {total}")

    resolved_base = Path(base_dir).resolve() if base_dir is not None else None

    def rel_key(path: Path) -> str:
        resolved = Path(path).resolve()
        if resolved_base is not None:
            try:
                return resolved.relative_to(resolved_base).as_posix()
            except ValueError:
                pass
        return resolved.as_posix()

    weighted = [(Path(p).stat().st_size, rel_key(p), Path(p)) for p in files]
    weighted.sort(key=lambda item: (-item[0], item[1]))

    buckets: list[list[Path]] = [[] for _ in range(total)]
    loads = [0] * total

    for size, _key, path in weighted:
        target = min(range(total), key=lambda i: (loads[i], len(buckets[i]), i))
        buckets[target].append(path)
        loads[target] += size

    for bucket in buckets:
        bucket.sort(key=rel_key)
    return buckets


def select_shard(
    files: Sequence[Path],
    shard: int,
    total: int = DEFAULT_TOTAL_SHARDS,
    *,
    base_dir: Path | None = None,
) -> list[Path]:
    """Return the 1-indexed ``shard`` slice out of ``total`` shards."""
    if total < 1:
        raise ValueError(f"total shards must be >= 1, got {total}")
    if shard < 1 or shard > total:
        raise ValueError(f"shard must be between 1 and {total}, got {shard}")
    return partition_shards(files, total, base_dir=base_dir)[shard - 1]


def _make_import_error_case(module_name: str, exc: BaseException) -> unittest.TestCase:
    class _LoadFailure(unittest.TestCase):
        def test_import(self) -> None:
            raise AssertionError(f"Failed to import test module {module_name!r}: {type(exc).__name__}: {exc}") from exc

    _LoadFailure.__name__ = f"ImportError_{module_name.replace('.', '_')}"
    return _LoadFailure("test_import")


def load_shard_suite(files: Sequence[Path], tests_dir: Path = DEFAULT_TESTS_DIR) -> unittest.TestSuite:
    """Load all unittest cases from the given test files by dotted package name (`tests.<mod>`).

    Temporarily adds the package parent directory to ``sys.path`` during module loading
    and ALWAYS restores ``sys.path`` afterward. Per-file import errors are isolated into
    failing test cases so the remaining files in the shard still execute and report.
    """
    base = Path(tests_dir).resolve()
    is_package = (base / "__init__.py").is_file() and base.name.isidentifier()
    import_root = base.parent if is_package else base

    orig_sys_path = list(sys.path)
    try:
        for entry in (str(REPO_ROOT), str(import_root)):
            if entry not in sys.path:
                sys.path.insert(0, entry)

        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        for path in files:
            resolved = Path(path).resolve()
            rel = resolved.relative_to(base)
            mod_parts = (*rel.parts[:-1], rel.stem)
            module_name = ".".join((base.name, *mod_parts)) if is_package else ".".join(mod_parts)
            try:
                suite.addTests(loader.loadTestsFromName(module_name))
            except Exception as exc:
                suite.addTest(_make_import_error_case(module_name, exc))
        return suite
    finally:
        sys.path[:] = orig_sys_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a deterministic shard of Python unittest files.")
    parser.add_argument("--shard", type=int, required=True, help="1-based shard index (1..total).")
    parser.add_argument(
        "--total",
        type=int,
        default=DEFAULT_TOTAL_SHARDS,
        help=f"Total number of shards (default: {DEFAULT_TOTAL_SHARDS}).",
    )
    parser.add_argument(
        "--tests-dir",
        type=Path,
        default=DEFAULT_TESTS_DIR,
        help="Path to the unittest tests directory.",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print assigned test files for this shard and exit without running.",
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        type=int,
        default=2,
        help="unittest runner verbosity (default: 2).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tests_dir = args.tests_dir.resolve()
    all_files = discover_test_files(tests_dir)
    try:
        assigned = select_shard(all_files, args.shard, args.total, base_dir=tests_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rel_names = [p.resolve().relative_to(tests_dir).as_posix() for p in assigned]
    total_bytes = sum(p.stat().st_size for p in assigned)
    print(
        f"[shard {args.shard}/{args.total}] assigned {len(assigned)}/{len(all_files)} "
        f"file(s) ({total_bytes} bytes): {', '.join(rel_names)}",
        flush=True,
    )

    if args.list_only:
        return 0

    orig_sys_path = list(sys.path)
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        started = time.monotonic()
        suite = load_shard_suite(assigned, tests_dir=tests_dir)
        runner = unittest.TextTestRunner(verbosity=args.verbosity)
        result = runner.run(suite)
        elapsed = time.monotonic() - started
    finally:
        sys.path[:] = orig_sys_path

    print(
        f"[shard {args.shard}/{args.total}] summary: files={len(assigned)} "
        f"tests={result.testsRun} skipped={len(result.skipped)} "
        f"failures={len(result.failures)} errors={len(result.errors)} "
        f"duration={elapsed:.2f}s",
        flush=True,
    )
    if assigned and result.testsRun == 0:
        print(
            f"[shard {args.shard}/{args.total}] ERROR: {len(assigned)} file(s) assigned but 0 tests ran!",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
