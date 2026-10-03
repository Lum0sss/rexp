"""Find project templates and documentation in a checkout or installed wheel."""

from __future__ import annotations

from pathlib import Path

from rexp.core.config import load_platform_config
from rexp.core.paths import Paths


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _source_roots(paths: Paths):
    configured = load_platform_config(paths).platform_repo
    if configured:
        yield Path(configured).expanduser()
    checkout = PACKAGE_ROOT.parent
    if (checkout / "pyproject.toml").is_file() and (checkout / "rexp").is_dir():
        yield checkout


def template_root(paths: Paths) -> Path:
    for root in _source_roots(paths):
        candidate = root / "rexp" / "cli" / "templates"
        if candidate.is_dir():
            return candidate
    return PACKAGE_ROOT / "cli" / "templates"


def documentation_file(paths: Paths, name: str) -> Path:
    for root in _source_roots(paths):
        candidate = root / "docs" / name
        if candidate.is_file():
            return candidate
    return PACKAGE_ROOT / "docs" / name
