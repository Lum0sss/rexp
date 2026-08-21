"""Path manager: every runtime path is derived from PLATFORM_ROOT.

Business code must never hard-code absolute paths; use these accessors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_PLATFORM_ROOT = "PLATFORM_ROOT"
INTERNAL_DIR = ".platform"
USER_CONFIG = Path.home() / ".rexp" / "config.yaml"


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

    def plugins_dir(self) -> Path:
        return self.root / "plugins"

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
        return self.research_dir() / project / version

    def experiment_dir(self, project: str, version: str) -> Path:
        return self.project_dir(project, version) / "experiment"

    def evaluation_dir(self, project: str, version: str) -> Path:
        return self.project_dir(project, version) / "evaluation"

    def analysis_dir(self, project: str, version: str) -> Path:
        return self.project_dir(project, version) / "analysis"

    def run_dir(self, project: str, version: str, run_id: str) -> Path:
        return self.runs_dir() / project / version / run_id

    def run_subdirs(self, project: str, version: str, run_id: str) -> dict[str, Path]:
        rd = self.run_dir(project, version, run_id)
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
        for d in (
            self.research_dir(),
            self.runs_dir(),
            self.models_dir(),
            self.datasets_dir(),
            self.cache_dir(),
            self.tmp_dir(),
            self.config_dir(),
            self.internal_dir(),
            self.plugins_dir(),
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
        "No platform root configured. Run `lab init --root <directory>`, set the "
        "PLATFORM_ROOT environment variable, or create %s" % USER_CONFIG
    )


def read_user_config_root() -> Path | None:
    try:
        if USER_CONFIG.exists():
            import yaml

            data = yaml.safe_load(USER_CONFIG.read_text(encoding="utf-8")) or {}
            root = data.get("platform_root")
            if root:
                return Path(root).expanduser().resolve()
    except Exception:
        pass
    return None


def write_user_config_root(root: Path) -> None:
    try:
        import yaml

        USER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        USER_CONFIG.write_text(
            yaml.safe_dump({"platform_root": str(root)}, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    except Exception:
        pass

