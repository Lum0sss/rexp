"""Find project templates in a checkout or installed wheel."""

from __future__ import annotations

from pathlib import Path

from rexp.core.paths import Paths


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _source_roots():
    checkout = PACKAGE_ROOT.parent
    if (checkout / "pyproject.toml").is_file() and (checkout / "rexp").is_dir():
        yield checkout


def template_root(paths: Paths) -> Path:
    for root in _source_roots():
        candidate = root / "rexp" / "cli" / "templates"
        if candidate.is_dir():
            return candidate
    return PACKAGE_ROOT / "cli" / "templates"
