"""Model / dataset asset registry stored under PLATFORM_ROOT.

Layout:
  models_store/<name>/asset.yaml + files
  datasets_store/<name>/asset.yaml + files

Every asset is a directory with an asset.yaml manifest, so experiment code can
reference the absolute path from platform facts and never auto-downloads into
system caches.

Direct service calls can download in a background thread and report progress
through the manifest. Short-lived CLI and stdio MCP calls use a blocking download
so their process cannot exit before the asset reaches ready or failed.
"""

from __future__ import annotations

import os
import importlib.util
import re
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

from rexp.core.paths import Paths

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
MANIFEST = "asset.yaml"
_SOURCES = ("local", "modelscope", "huggingface")
_PROGRESS_INTERVAL = 1.5
_STALL_SECONDS = 120
_HF_MIRROR = "https://hf-mirror.com"


def _require_download_sdk(source: str) -> None:
    module = "modelscope" if source == "modelscope" else "huggingface_hub"
    if importlib.util.find_spec(module) is None:
        raise RuntimeError(
            f"{module} SDK is missing from the platform Python {sys.executable}; "
            f"install it with `{sys.executable} -m pip install {module}` and retry the same asset name"
        )


def _hf_endpoint() -> str:
    configured = os.environ.get("HF_ENDPOINT")
    if configured:
        return configured
    try:
        import urllib.request

        with urllib.request.urlopen(
            urllib.request.Request("https://huggingface.co", method="HEAD"), timeout=3
        ):
            pass
        os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        return "https://huggingface.co"
    except Exception:
        os.environ["HF_ENDPOINT"] = _HF_MIRROR
        return _HF_MIRROR


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dir_size(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _file_count(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.is_file())


def _manifest_path(root: Path) -> Path:
    return root / MANIFEST


def _read_manifest(root: Path) -> dict:
    p = _manifest_path(root)
    if not p.exists():
        raise FileNotFoundError(f"no asset manifest at {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _write_manifest(root: Path, meta: dict) -> None:
    # Atomic write: the progress monitor rewrites this file every ~1.5s while
    # requests may be reading it; a plain truncate would lock the file on
    # Windows and surface PermissionError to readers.
    text = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)
    tmp = _manifest_path(root).with_name(MANIFEST + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(_manifest_path(root))


def _validate_name(name: str) -> str:
    name = (name or "").strip()
    if not _NAME_RE.match(name) or name in (".", ".."):
        raise ValueError(f"invalid asset name: {name!r} (use letters/digits/._- only)")
    return name


def _ensure_inside(store_root: Path, target: Path) -> Path:
    target = target.resolve()
    root_res = store_root.resolve()
    if os.path.commonpath([str(root_res), str(target)]) != str(root_res):
        raise ValueError(f"refusing path outside {store_root.name}: {target}")
    return target


def _scan(store_dir: Path, kind: str) -> list[dict]:
    if not store_dir.is_dir():
        return []
    out = []
    for d in sorted(p for p in store_dir.iterdir() if p.is_dir()):
        try:
            meta = _read_manifest(d)
        except FileNotFoundError:
            continue
        meta.setdefault("kind", kind)
        meta.setdefault("name", d.name)
        out.append(_asset_view(meta, d))
    return out


def _get_asset(store_dir: Path, name: str) -> dict:
    dest = _ensure_inside(store_dir, store_dir / _validate_name(name))
    if not dest.exists():
        raise FileNotFoundError(f"asset not found: {name}")
    meta = _read_manifest(dest)
    return _asset_view(meta, dest)


def _asset_view(meta: dict, dest: Path) -> dict:
    """Expose current occupancy from progress snapshots, including older manifests."""
    result = {**meta, "path": str(dest)}
    if meta.get("status") in {"downloading", "failed"}:
        result["size_bytes"] = max(meta.get("size_bytes") or 0,
                                   (meta.get("download") or {}).get("downloaded_bytes") or 0)
    return result


def _download(repo_id: str, source: str, dest: Path, kind: str = "model") -> None:
    repo_type = "dataset" if kind == "dataset" else None
    if source == "modelscope":
        try:
            from modelscope import snapshot_download  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "modelscope SDK not installed on the server; run "
                "`pip install modelscope` (server python), or add from a local --path"
            ) from exc
        snapshot_download(repo_id, local_dir=str(dest), repo_type=repo_type)
    else:
        endpoint = _hf_endpoint()
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub not installed on the server; run "
                "`pip install huggingface_hub`, or add from a local --path"
            ) from exc
        snapshot_download(repo_id, local_dir=str(dest), repo_type=repo_type, endpoint=endpoint)


def _monitor_progress(dest: Path, stop: threading.Event) -> None:
    last_bytes = -1
    last_change = time.time()
    while not stop.wait(_PROGRESS_INTERVAL):
        if not dest.exists():
            return
        try:
            meta = _read_manifest(dest)
        except Exception:
            continue
        if meta.get("status") != "downloading":
            return
        size = _dir_size(dest)
        now = time.time()
        if size != last_bytes:
            last_bytes = size
            last_change = now
        elif now - last_change >= _STALL_SECONDS:
            # No progress for a while: snapshot_download has no timeout and can
            # hang forever on an unreachable endpoint. Surface it as failed.
            _finalize_download(
                dest,
                error=(
                    f"download stalled: no progress for {int(_STALL_SECONDS)}s; "
                    "check network / use modelscope or a reachable HF mirror"
                ),
            )
            return
        try:
            meta.setdefault("download", {})["downloaded_bytes"] = size
            meta["size_bytes"] = size
            meta["download"]["message"] = f"downloaded {size} bytes"
            meta["updated_at"] = _now()
            _write_manifest(dest, meta)
        except Exception:
            pass


def _finalize_download(dest: Path, error: Optional[str]) -> None:
    if not dest.exists():
        return  # asset removed while downloading
    try:
        meta = _read_manifest(dest)
    except Exception:
        return
    if meta.get("status") != "downloading":
        return  # already finalized (e.g., stall detection marked it failed)
    dl = meta.setdefault("download", {})
    dl["finished_at"] = _now()
    meta["size_bytes"] = _dir_size(dest)
    meta["file_count"] = _file_count(dest)
    dl["downloaded_bytes"] = meta["size_bytes"]
    if error:
        meta["status"] = "failed"
        dl["error"] = error
        dl["message"] = "download failed"
    else:
        meta["status"] = "ready"
        dl["message"] = "download complete"
    meta["updated_at"] = _now()
    try:
        _write_manifest(dest, meta)
    except FileNotFoundError:
        if dest.exists():
            raise
        # A user removed the asset while the download was finishing.


def _run_download(dest: Path, meta: dict) -> None:
    stop = threading.Event()
    monitor = threading.Thread(target=_monitor_progress, args=(dest, stop), daemon=True)
    monitor.start()
    try:
        _download(meta["repo_id"], meta["source"], dest, kind=meta.get("kind", "model"))
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    else:
        error = None
    finally:
        stop.set()
    monitor.join(timeout=3)
    _finalize_download(dest, error)


def _add_asset(
    store_dir: Path,
    kind: str,
    name: str,
    source: Optional[str] = None,
    repo_id: Optional[str] = None,
    path: Optional[str] = None,
    description: Optional[str] = None,
    background: bool = True,
) -> dict:
    name = _validate_name(name)
    # Default source: modelscope for downloads (domestic-friendly), local for
    # path registration. Explicit values must be one of the supported sources.
    if source is None:
        source = "modelscope" if repo_id else "local"
    if source not in _SOURCES:
        raise ValueError(f"source must be one of {sorted(_SOURCES)}")
    if bool(path) == bool(repo_id):
        raise ValueError("provide exactly one of --path or --repo-id")
    if path and source != "local":
        raise ValueError("--path requires --source local")
    if repo_id and source == "local":
        raise ValueError("--repo-id requires --source modelscope or huggingface")
    dest = _ensure_inside(store_dir, store_dir / name)
    if dest.exists():
        raise ValueError(f"asset already exists: {name} (use update or remove first)")
    if repo_id:
        _require_download_sdk(source)
    store_dir.mkdir(parents=True, exist_ok=True)
    now = _now()
    meta = {
        "kind": kind,
        "name": name,
        "source": source,
        "repo_id": repo_id,
        "description": description or "",
        "added_at": now,
        "updated_at": now,
        "status": "ready",
        "download": None,
        "size_bytes": 0,
        "file_count": 0,
    }
    if path:
        src = Path(path).expanduser().resolve()
        if not src.is_dir():
            raise ValueError(f"local path is not a directory: {src}")
        shutil.copytree(src, dest)
        meta["size_bytes"] = _dir_size(dest)
        meta["file_count"] = _file_count(dest)
        _write_manifest(dest, meta)
        return _asset_view(meta, dest)
    if repo_id:
        dest.mkdir(parents=True, exist_ok=True)
        meta["status"] = "downloading"
        meta["download"] = {
            "started_at": now,
            "downloaded_bytes": 0,
            "total_bytes": None,
            "message": "download started",
        }
        if source == "huggingface":
            meta["download"]["endpoint"] = _hf_endpoint()
        _write_manifest(dest, meta)
        if background:
            threading.Thread(target=_run_download, args=(dest, meta), daemon=True).start()
        else:
            _run_download(dest, meta)
            meta = _read_manifest(dest)
        return _asset_view(meta, dest)
    raise ValueError("provide --path (local directory) or --repo-id (download)")


def _retry_asset(store_dir: Path, name: str, background: bool = True) -> dict:
    dest = _ensure_inside(store_dir, store_dir / _validate_name(name))
    meta = _read_manifest(dest)
    if meta.get("status") != "failed":
        raise ValueError(f"asset '{name}' is {meta.get('status')}; only failed downloads can be retried")
    source, repo_id = meta.get("source"), meta.get("repo_id")
    if source not in ("modelscope", "huggingface") or not repo_id:
        raise ValueError(f"asset '{name}' has no network download to retry")
    _require_download_sdk(source)
    attempts = list(meta.get("attempts") or [])
    attempts.append({"status": "failed", **(meta.get("download") or {})})
    now = _now()
    meta["attempts"] = attempts
    meta["status"] = "downloading"
    meta["updated_at"] = now
    meta["download"] = {
        "started_at": now,
        "downloaded_bytes": 0,
        "total_bytes": None,
        "message": "download restarted",
    }
    if source == "huggingface":
        meta["download"]["endpoint"] = _hf_endpoint()
    _write_manifest(dest, meta)
    if background:
        threading.Thread(target=_run_download, args=(dest, meta), daemon=True).start()
    else:
        _run_download(dest, meta)
        meta = _read_manifest(dest)
    return _asset_view(meta, dest)


def _update_asset(
    store_dir: Path,
    name: str,
    description: Optional[str] = None,
    source: Optional[str] = None,
    repo_id: Optional[str] = None,
) -> dict:
    dest = _ensure_inside(store_dir, store_dir / _validate_name(name))
    if not dest.exists():
        raise FileNotFoundError(f"asset not found: {name}")
    meta = _read_manifest(dest)
    if description is not None:
        meta["description"] = description
    if source is not None:
        if source not in _SOURCES:
            raise ValueError(f"source must be one of {sorted(_SOURCES)}")
        meta["source"] = source
    if repo_id is not None:
        meta["repo_id"] = repo_id
    meta["updated_at"] = _now()
    if meta.get("status") == "ready":
        meta["size_bytes"] = _dir_size(dest)
        meta["file_count"] = _file_count(dest)
    _write_manifest(dest, meta)
    return _asset_view(meta, dest)


def mark_stale_downloads(paths: Paths) -> int:
    """On server start: any asset still 'downloading' lost its download thread
    (the server restarted); mark it failed so it is not stuck forever."""
    marked = 0
    for store_dir in (paths.models_dir(), paths.datasets_dir()):
        if not store_dir.is_dir():
            continue
        for d in store_dir.iterdir():
            if not d.is_dir():
                continue
            try:
                meta = _read_manifest(d)
            except Exception:
                continue
            if meta.get("status") != "downloading":
                continue
            dl = meta.setdefault("download", {})
            dl["error"] = "server restarted during download; remove and re-add"
            dl["message"] = "download interrupted"
            meta["status"] = "failed"
            meta["updated_at"] = _now()
            try:
                _write_manifest(d, meta)
                marked += 1
            except Exception:
                pass
    return marked


def _remove_asset(store_dir: Path, name: str) -> dict:
    dest = _ensure_inside(store_dir, store_dir / _validate_name(name))
    if not dest.exists():
        raise FileNotFoundError(f"asset not found: {name}")
    shutil.rmtree(dest)
    return {"name": name, "removed": True}


# ---------------- models ----------------
def list_models(paths: Paths) -> list[dict]:
    return _scan(paths.models_dir(), "model")


def get_model(paths: Paths, name: str) -> dict:
    return _get_asset(paths.models_dir(), name)


def add_model(
    paths: Paths,
    name: str,
    source: Optional[str] = None,
    repo_id: Optional[str] = None,
    path: Optional[str] = None,
    description: Optional[str] = None,
    background: bool = True,
) -> dict:
    return _add_asset(paths.models_dir(), "model", name, source, repo_id, path, description, background)


def update_model(
    paths: Paths,
    name: str,
    description: Optional[str] = None,
    source: Optional[str] = None,
    repo_id: Optional[str] = None,
) -> dict:
    return _update_asset(paths.models_dir(), name, description, source, repo_id)


def remove_model(paths: Paths, name: str) -> dict:
    return _remove_asset(paths.models_dir(), name)


def retry_model(paths: Paths, name: str, background: bool = True) -> dict:
    return _retry_asset(paths.models_dir(), name, background)


# ---------------- datasets ----------------
def list_datasets(paths: Paths) -> list[dict]:
    return _scan(paths.datasets_dir(), "dataset")


def get_dataset(paths: Paths, name: str) -> dict:
    return _get_asset(paths.datasets_dir(), name)


def add_dataset(
    paths: Paths,
    name: str,
    source: Optional[str] = None,
    repo_id: Optional[str] = None,
    path: Optional[str] = None,
    description: Optional[str] = None,
    background: bool = True,
) -> dict:
    return _add_asset(paths.datasets_dir(), "dataset", name, source, repo_id, path, description, background)


def update_dataset(
    paths: Paths,
    name: str,
    description: Optional[str] = None,
    source: Optional[str] = None,
    repo_id: Optional[str] = None,
) -> dict:
    return _update_asset(paths.datasets_dir(), name, description, source, repo_id)


def remove_dataset(paths: Paths, name: str) -> dict:
    return _remove_asset(paths.datasets_dir(), name)


def retry_dataset(paths: Paths, name: str, background: bool = True) -> dict:
    return _retry_asset(paths.datasets_dir(), name, background)
