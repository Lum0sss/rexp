"""Load/save platform and node configuration, and initialize a new root."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Optional

import yaml

from rexp.core.paths import Paths
from rexp.core.schemas import NodeConfig, PlatformConfig
from rexp.core.state_store import StateStore
from rexp.version import __version__


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_platform_config(paths: Paths) -> PlatformConfig:
    p = paths.platform_config()
    if not p.exists():
        raise FileNotFoundError(f"Platform not initialized: {p}. Run `lab init` first.")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    had_legacy_server = "server" in raw
    if had_legacy_server:
        raw.pop("server")
    cfg = PlatformConfig.model_validate(raw)
    # The stored version was baked at `lab init`; keep it in sync with the
    # installed package so `lab status` / node records show the real platform
    # version after an upgrade (one-time write, then stable).
    if cfg.platform_version != __version__ or had_legacy_server:
        cfg.platform_version = __version__
        save_platform_config(paths, cfg)
    return cfg


def save_platform_config(paths: Paths, cfg: PlatformConfig) -> None:
    _atomic_write(
        paths.platform_config(),
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
    )


def load_nodes_config(paths: Paths) -> NodeConfig:
    p = paths.nodes_config()
    if not p.exists():
        raise FileNotFoundError(f"Node config missing: {p}")
    return NodeConfig.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {})


def save_nodes_config(paths: Paths, cfg: NodeConfig) -> None:
    _atomic_write(
        paths.nodes_config(),
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
    )


def init_platform(
    root: Path,
    node_id: Optional[str] = None,
    git_commit: Optional[str] = None,
    repo_dir: Optional[str] = None,
) -> Paths:
    """Create the runtime skeleton under PLATFORM_ROOT (never inside the code repo)."""
    paths = Paths(root)
    paths.ensure()
    if paths.platform_config().exists():
        raise RuntimeError(
            f"Platform already initialized at {paths.root}. "
            "Choose another root or delete its configs/platform.yaml first."
        )
    cfg = PlatformConfig(
        platform_root=str(paths.root),
        node_id=node_id or socket.gethostname(),
        platform_version=__version__,
        git_commit=git_commit,
        platform_repo=str(Path(repo_dir).resolve()) if repo_dir else "",
    )
    save_platform_config(paths, cfg)
    save_nodes_config(paths, NodeConfig(node_id=cfg.node_id))
    store = StateStore(paths)
    store.init_schema()
    store.close()
    return paths
