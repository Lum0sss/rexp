"""Per-machine local config stored in the user home directory (like ~/.codex).

Folder: ~/.rexp/  (override the base directory with the REXP_HOME env var)
  config.yaml  — SSH-user config: platform_root, node_id, runtime_python, command_entry
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

HOME_DIR = Path(os.environ.get("REXP_HOME", Path.home() / ".rexp"))
MACHINE_CONFIG = HOME_DIR / "config.yaml"


def machine_dir() -> Path:
    return HOME_DIR


def load_machine_config() -> dict:
    try:
        if MACHINE_CONFIG.exists():
            import yaml

            data = yaml.safe_load(MACHINE_CONFIG.read_text(encoding="utf-8")) or {}
            clean = {k: v for k, v in data.items() if k != "server" and v is not None}
            if "server" in data:
                try:
                    save_machine_config(clean)
                except OSError:
                    # A read-only config still remains usable; migration can retry later.
                    pass
            return clean
    except Exception:
        pass
    return {}


def save_machine_config(cfg: dict) -> None:
    import yaml

    HOME_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    clean = {k: v for k, v in cfg.items() if k != "server" and v is not None}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=HOME_DIR,
                                     prefix=".config-", suffix=".tmp", delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            yaml.safe_dump(clean, tmp, sort_keys=False, allow_unicode=True)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        temp_path.replace(MACHINE_CONFIG)
    finally:
        temp_path.unlink(missing_ok=True)


def machine_platform_root() -> str | None:
    return load_machine_config().get("platform_root")
