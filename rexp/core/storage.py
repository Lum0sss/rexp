"""Storage helpers: run directory layout, atomic checkpoint/artifact writes."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from rexp.core.paths import Paths


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json(path: Path, obj: Any) -> None:
    write_text_atomic(path, json.dumps(obj, ensure_ascii=False, indent=2))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def create_run_dirs(
    paths: Paths,
    project: str,
    version: str,
    run_id: str,
    owner_name: str | None = None,
    *,
    run_dir: str | Path | None = None,
) -> Path:
    rd = Path(run_dir) if run_dir else paths.run_dir(project, version, run_id, owner_name=owner_name)
    for sub in ("metadata", "logs", "checkpoints", "artifacts", "evaluation", "analysis", "analysis/plots"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    return rd


def save_checkpoint(run_dir: Path, progress: float, payload: Any, tag: Optional[str] = None) -> dict:
    """Atomically write a checkpoint + append to manifest. Never overwrites an existing file."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, bytes):
        data, ext = payload, ".pt"
    else:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ext = ".json"
    checksum = hashlib.sha256(data).hexdigest()
    filename = f"{tag or 'ckpt'}_{progress}{ext}"
    write_bytes_atomic(ckpt_dir / filename, data)
    meta = {
        "progress": progress,
        "file": filename,
        "checksum": checksum,
        "size": len(data),
        "tag": tag,
        "saved_at": now_iso(),
    }
    with (ckpt_dir / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    return meta


def _load_checkpoint(ckpt_dir: Path, meta: dict) -> Optional[dict]:
    try:
        path = (ckpt_dir / meta["file"]).resolve()
        if not path.is_relative_to(ckpt_dir.resolve()) or not path.is_file():
            return None
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta.get("checksum"):
            return None
        payload = data if path.suffix == ".pt" else json.loads(data.decode("utf-8"))
        return {"progress": meta.get("progress"), "file": meta["file"],
                "payload": payload, "saved_at": meta.get("saved_at")}
    except (ValueError, KeyError, TypeError, OSError):
        return None



def latest_checkpoint(run_dir: Path) -> Optional[dict]:
    manifest = run_dir / "checkpoints" / "manifest.jsonl"
    if not manifest.exists():
        return None
    for line in reversed(manifest.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            meta = json.loads(line)
        except ValueError:
            continue
        ck = _load_checkpoint(run_dir / "checkpoints", meta)
        if ck:
            return ck
    return None


def list_checkpoints(run_dir: Path) -> list[dict]:
    manifest = run_dir / "checkpoints" / "manifest.jsonl"
    out = []
    if not manifest.exists():
        return out
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            meta = json.loads(line)
        except ValueError:
            continue
        ck = _load_checkpoint(run_dir / "checkpoints", meta)
        if ck:
            out.append(ck)
    return out


def save_artifact(run_dir: Path, name: str, data: Any) -> None:
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        write_json(artifacts / name, data)
    elif isinstance(data, str):
        write_text_atomic(artifacts / name, data)
    elif isinstance(data, bytes):
        write_bytes_atomic(artifacts / name, data)
    else:
        raise TypeError(f"Unsupported artifact type for {name}: {type(data).__name__}")



def inspect_latest_checkpoint(run_dir: Path) -> Optional[dict]:
    """Validate checksum by streaming bytes; never load tensor data for a status query."""
    ckpt_dir = (run_dir / "checkpoints").resolve()
    manifest = ckpt_dir / "manifest.jsonl"
    if not manifest.is_file():
        return None
    for line in reversed(manifest.read_text(encoding="utf-8").splitlines()):
        try:
            meta = json.loads(line)
            file = (ckpt_dir / meta["file"]).resolve()
            if not file.is_relative_to(ckpt_dir) or not file.is_file():
                continue
            checksum = hashlib.sha256()
            with file.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    checksum.update(chunk)
            if checksum.hexdigest() != meta.get("checksum"):
                continue
            # JSON must also be decodable, just as the recovery path requires.
            if file.suffix != ".pt":
                json.loads(file.read_text(encoding="utf-8"))
            return {key: meta.get(key) for key in ("file", "progress", "saved_at", "size", "tag")}
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return None
