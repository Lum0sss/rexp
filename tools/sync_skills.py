"""Sync repo-root skills/ (canonical) into rexp/skills/ so wheels ship them.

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
    print(f"done ({synced} skills)")


if __name__ == "__main__":
    main()
