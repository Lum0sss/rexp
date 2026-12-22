"""Path manager: every runtime path is derived from PLATFORM_ROOT.

Business code must never hard-code absolute paths; use these accessors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_PLATFORM_ROOT = "PLATFORM_ROOT"
INTERNAL_DIR = ".platform"
from rexp.core.machine import MACHINE_CONFIG as USER_CONFIG  # noqa: E402


class Paths:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    # ---- data roots -------------------------------------------------
    def research_dir(self) -> Path:
        return self.root / "research"

    def runs_dir(self) -> Path:
        return self.root / "runs"

    def models_dir(self) -> Path:
        return self.root / "models_store"

    def datasets_dir(self) -> Path:
        return self.root / "datasets_store"

    def cache_dir(self) -> Path:
        return self.root / "cache"

    def tmp_dir(self) -> Path:
        return self.root / "tmp"

    def config_dir(self) -> Path:
        return self.root / "configs"

    def docs_dir(self) -> Path:
        return self.root / "docs"

    def skills_dir(self) -> Path:
        return self.root / "skills"

    def internal_dir(self) -> Path:
        return self.root / INTERNAL_DIR

    def state_db(self) -> Path:
        return self.internal_dir() / "state.db"

    def stop_request(self) -> Path:
        return self.internal_dir() / "stop.request"

    def platform_config(self) -> Path:
        return self.config_dir() / "platform.yaml"

    def nodes_config(self) -> Path:
        return self.config_dir() / "nodes.yaml"

    # ---- project / run paths ---------------------------------------
    def project_dir(self, project: str, version: str) -> Path:
        for label, value in (("project", project), ("version", version)):
            if not value or value in (".", "..") or any(char in value for char in ("/", "\\", "\0", ":")):
                raise ValueError(f"invalid {label}: {value!r} (use a single directory name)")
        return self.research_dir() / project / version

    def source_dir(self, run: dict) -> Path:
        return Path(run["source_directory"]) if run.get("source_directory") else self.project_dir(run["project"], run["version"])

    def experiment_dir(self, project: str, version: str) -> Path:
        return self.project_dir(project, version) / "experiment"

    def evaluation_dir(self, project: str, version: str) -> Path:
        return self.project_dir(project, version) / "evaluation"

    def analysis_dir(self, project: str, version: str) -> Path:
        return self.project_dir(project, version) / "analysis"

    def run_dir(self, project: str, version: str, run_id: str, owner_name: str | None = None) -> Path:
        if owner_name:
            if owner_name in (".", "..") or any(char in owner_name for char in ("/", "\\", "\0", ":")):
                raise ValueError(f"invalid owner_name: {owner_name!r}")
            return self.runs_dir() / owner_name / project / version / run_id
        return self.runs_dir() / project / version / run_id

    def run_dir_for(self, run: dict) -> Path:
        if run.get("run_dir"):
            return Path(run["run_dir"])
        owner = run.get("owner_name")
        if owner:
            scoped = self.run_dir(run["project"], run["version"], run["run_id"], owner_name=owner)
            legacy = self.run_dir(run["project"], run["version"], run["run_id"])
            if not scoped.exists() and legacy.exists():
                return legacy
            return scoped
        return self.run_dir(run["project"], run["version"], run["run_id"])

    def run_subdirs(self, project: str, version: str, run_id: str, owner_name: str | None = None) -> dict[str, Path]:
        rd = self.run_dir(project, version, run_id, owner_name=owner_name)
        return {
            "run": rd,
            "metadata": rd / "metadata",
            "logs": rd / "logs",
            "checkpoints": rd / "checkpoints",
            "artifacts": rd / "artifacts",
            "evaluation": rd / "evaluation",
            "analysis": rd / "analysis",
        }

    def ensure(self) -> None:
        # New installations are private to the current OS account. Preserve an
        # existing directory's permissions, including intentionally shared roots.
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for d in (
            self.research_dir(),
            self.runs_dir(),
            self.models_dir(),
            self.datasets_dir(),
            self.cache_dir(),
            self.tmp_dir(),
            self.config_dir(),
            self.internal_dir(),
        ):
            d.mkdir(parents=True, exist_ok=True)


def resolve_platform_root(cli_root: str | None = None, interactive: bool = False) -> Path:
    """CLI arg > PLATFORM_ROOT env var > interactive prompt > error."""
    if cli_root:
        return Path(cli_root).expanduser().resolve()
    env_root = os.environ.get(ENV_PLATFORM_ROOT)
    if env_root:
        return Path(env_root).expanduser().resolve()
    user_root = read_user_config_root()
    if user_root:
        return user_root
    if interactive and sys.stdin.isatty():
        from rich.prompt import Prompt

        answer = Prompt.ask("Experiment Platform root directory")
        if answer:
            return Path(answer).expanduser().resolve()
    raise RuntimeError(
        "No platform root configured. Run `rexp init --root <directory>`, set the "
        "PLATFORM_ROOT environment variable, or create %s" % USER_CONFIG
    )


def read_user_config_root() -> Path | None:
    from rexp.core.machine import machine_platform_root

    root = machine_platform_root()
    if root:
        return Path(root).expanduser().resolve()
    return None


def write_user_config_root(root: Path) -> None:
    from rexp.core.machine import load_machine_config, save_machine_config

    cfg = load_machine_config()
    cfg["platform_root"] = str(root)
    save_machine_config(cfg)
