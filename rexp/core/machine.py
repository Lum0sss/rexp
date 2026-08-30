"""Per-machine local config stored in the user home directory (like ~/.codex).

Folder: ~/.rexp/  (override the base directory with the REXP_HOME env var)
  config.yaml  — server/machine config: platform_root, node_id, server {host, port}
  client.yaml  — client connection config (managed by rexp.client.config)
"""

from __future__ import annotations

import os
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
            return {k: v for k, v in data.items() if v is not None}
    except Exception:
        pass
    return {}


def save_machine_config(cfg: dict) -> None:
    import yaml

    HOME_DIR.mkdir(parents=True, exist_ok=True)
    MACHINE_CONFIG.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def machine_platform_root() -> str | None:
    return load_machine_config().get("platform_root")


def machine_server() -> dict:
    server = load_machine_config().get("server") or {}
    return {"host": server.get("host"), "port": server.get("port")}

