"""Sync public skills and documentation into the wheel package.

Run this after editing skills/<name>/SKILL.md, then rebuild/upload the package.
Usage: python tools/sync_skills.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "skills"
DST = ROOT / "rexp" / "skills"


def main() -> None:
    synced = 0
    for src_dir in sorted(d for d in SRC.iterdir() if d.is_dir()):
        md = src_dir / "SKILL.md"
        if not md.exists():
            continue
        dest = DST / src_dir.name / "SKILL.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(md, dest)
        print(f"synced {md} -> {dest}")
        synced += 1
    doc_names = ("architecture.md", "schemas.md", "使用说明书.md")
    for name in doc_names:
        src = ROOT / "docs" / name
        dest = ROOT / "rexp" / "docs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        print(f"synced {src} -> {dest}")
    print(f"done ({synced} skills, {len(doc_names)} documents)")


if __name__ == "__main__":
    main()
