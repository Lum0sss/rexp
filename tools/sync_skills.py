"""Sync public skills and documentation into the wheel package.

Run this after editing skills/<name>/SKILL.md, then rebuild/upload the package.
Usage: python tools/sync_skills.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "skills"
DST = ROOT / "rexp" / "skills"
DOC_NAMES = ("architecture.md", "schemas.md", "使用说明书.md")


def _iter_pairs() -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for src_dir in sorted(d for d in SRC.iterdir() if d.is_dir()):
        md = src_dir / "SKILL.md"
        if md.exists():
            pairs.append((md, DST / src_dir.name / "SKILL.md"))
    for name in DOC_NAMES:
        pairs.append((ROOT / "docs" / name, ROOT / "rexp" / "docs" / name))
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync public skills and docs into rexp/ wheel package.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify mirrors match source files byte-for-byte without writing; exit non-zero on drift.",
    )
    args = parser.parse_args(argv)
    pairs = _iter_pairs()
    if args.check:
        drifted: list[tuple[Path, Path]] = []
        for src, dest in pairs:
            if not dest.is_file() or src.read_bytes() != dest.read_bytes():
                drifted.append((src, dest))
        if drifted:
            for src, dest in drifted:
                print(f"OUT OF SYNC: {src} != {dest}", file=sys.stderr)
            print("Run `python tools/sync_skills.py` to synchronize.", file=sys.stderr)
            return 1
        print(f"ok ({len(pairs)} files in sync)")
        return 0

    synced_skills = 0
    for src, dest in pairs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        print(f"synced {src} -> {dest}")
        if src.name == "SKILL.md":
            synced_skills += 1
    print(f"done ({synced_skills} skills, {len(DOC_NAMES)} documents)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
