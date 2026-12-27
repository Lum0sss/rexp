"""Module 8: Zone Shared Storage Disclosure (mount health + 1-level read-only listing).

Exposes `GET /api/plugins/zones/storage` (`viewer+`) so users and AI agents can inspect
each Zone's auto-mounted shared folder (default `/mnt/zone-shared`), verify live mount
health (`mountpoint -q` / `os.path.ismount`), view a cached 1-level directory listing of
models, datasets, checkpoints, and shared data, and see `HF_HUB_OFFLINE=1` guidance before
submitting jobs.
"""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import threading
import time
from typing import Any, Mapping

from rexp.hub.kernel.contracts import parse_strict_bool
from rexp.hub.kernel.host import RouteError

DEFAULT_ZONE_MOUNT_PATH = "/mnt/zone-shared"
DEFAULT_CACHE_TTL_S = 30.0
DEFAULT_MAX_ENTRIES = 100
_MAX_ALLOWED_ENTRIES = 500
_MAX_CACHE_KEYS = 256
_PROBE_TIMEOUT_S = 8.0
_ZONE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def validate_zone_id(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text or not _ZONE_ID_RE.fullmatch(text):
        raise ValueError(f"Invalid zone identifier: {raw!r}")
    return text


def validate_mount_path(raw: Any, *, require_posix: bool = False) -> str:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Mount path must be non-empty")
    if "\x00" in text or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError(f"Mount path contains invalid control characters: {raw!r}")
    if require_posix:
        if "\\" in text or not text.startswith("/"):
            raise ValueError(f"Remote mount path must be a clean absolute POSIX path: {raw!r}")
        parts = PurePosixPath(text).parts
        if ".." in parts:
            raise ValueError(f"Mount path must not contain '..': {raw!r}")
        return str(PurePosixPath(text))
    p = Path(text)
    if not p.is_absolute():
        raise ValueError(f"Mount path must be absolute: {raw!r}")
    if ".." in p.parts:
        raise ValueError(f"Mount path must not contain '..': {raw!r}")
    return text


def _sort_entries(entries: list[dict[str, str]]) -> list[dict[str, str]]:
    order = {"dir": 0, "symlink": 1, "file": 2, "other": 3}
    return sorted(entries, key=lambda item: (order.get(item.get("kind", "other"), 3), item.get("name", "").lower(), item.get("name", "")))


def _probe_local_mount(mount_path: str, *, max_entries: int = DEFAULT_MAX_ENTRIES) -> dict[str, Any]:
    checked_at = int(time.time() * 1000)
    try:
        clean_path = validate_mount_path(mount_path, require_posix=False)
    except ValueError as exc:
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "invalid_path",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    is_mount = False
    check_method = "os.path.ismount"
    try:
        is_mount = bool(os.path.ismount(clean_path))
    except OSError:
        is_mount = False

    if os.name == "posix":
        mp_bin = shutil.which("mountpoint")
        if mp_bin:
            check_method = "mountpoint"
            try:
                proc = subprocess.run(
                    [mp_bin, "-q", "--", clean_path],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    shell=False,
                    check=False,
                )
                is_mount = is_mount or (proc.returncode == 0)
            except (OSError, subprocess.SubprocessError):
                check_method = "os.path.ismount"

    try:
        exists = os.path.isdir(clean_path)
    except OSError as exc:
        return {
            "exists": False,
            "mounted": is_mount,
            "mountCheckMethod": check_method,
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    if not exists:
        return {
            "exists": False,
            "mounted": is_mount,
            "mountCheckMethod": check_method,
            "health": "unmounted",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": "",
        }

    entries: list[dict[str, str]] = []
    try:
        with os.scandir(clean_path) as it:
            for entry in it:
                name = entry.name
                if not name or name.startswith("."):
                    continue
                try:
                    if entry.is_symlink():
                        kind = "symlink"
                    elif entry.is_dir(follow_symlinks=False):
                        kind = "dir"
                    elif entry.is_file(follow_symlinks=False):
                        kind = "file"
                    else:
                        kind = "other"
                except OSError:
                    kind = "other"
                entries.append({"name": name, "kind": kind})
    except OSError as exc:
        return {
            "exists": True,
            "mounted": is_mount,
            "mountCheckMethod": check_method,
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    sorted_entries = _sort_entries(entries)
    total_count = len(sorted_entries)
    truncated = total_count > max_entries
    visible = sorted_entries[:max_entries]
    health = "healthy" if is_mount else "directory_only"
    return {
        "exists": True,
        "mounted": is_mount,
        "mountCheckMethod": check_method,
        "health": health,
        "entries": visible,
        "entryCount": total_count,
        "truncated": truncated,
        "checkedAt": checked_at,
        "error": "",
    }


def _parse_ls_f_line(line: str) -> dict[str, str] | None:
    text = line.rstrip("\r\n")
    if not text or text.startswith("."):
        return None
    if text.endswith("/"):
        name = text[:-1]
        kind = "dir"
    elif text.endswith("@"):
        name = text[:-1]
        kind = "symlink"
    elif text.endswith("*"):
        name = text[:-1]
        kind = "file"
    elif text[-1] in ("|", "=", ">"):
        name = text[:-1]
        kind = "other"
    else:
        name = text
        kind = "file"
    if not name or "/" in name:
        return None
    return {"name": name, "kind": kind}


def _build_remote_probe_command(mount_path: str, *, max_entries: int) -> str:
    quoted = shlex.quote(mount_path)
    limit = max(1, int(max_entries))
    return (
        f"p={quoted}; "
        "if command -v mountpoint >/dev/null 2>&1; then "
        "  if mountpoint -q -- \"$p\" 2>/dev/null; then echo 'REXP_ZM_MOUNTED=1'; else echo 'REXP_ZM_MOUNTED=0'; fi; "
        "else echo 'REXP_ZM_MOUNTED=UNKNOWN'; fi; "
        "if [ -d \"$p\" ]; then "
        "  echo 'REXP_ZM_EXISTS=1'; "
        f"  ls -1F -- \"$p\" 2>/dev/null | awk -v lim={limit} '{{if ($0 != \"\" && substr($0,1,1) != \".\") {{n++; if (n <= lim) print}}}} END {{printf \"REXP_ZM_TOTAL=%d\\n\", n+0}}'; "
        "else echo 'REXP_ZM_EXISTS=0'; fi"
    )


def _probe_remote_mount(
    ssh_runner: Any,
    ssh_target: Mapping[str, Any],
    mount_path: str,
    *,
    max_entries: int = DEFAULT_MAX_ENTRIES,
) -> dict[str, Any]:
    checked_at = int(time.time() * 1000)
    try:
        clean_path = validate_mount_path(mount_path, require_posix=True)
    except ValueError as exc:
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "ssh:invalid_path",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    cmd = _build_remote_probe_command(clean_path, max_entries=max_entries)
    try:
        res = ssh_runner.exec(ssh_target, cmd, timeout_s=_PROBE_TIMEOUT_S)
    except Exception as exc:
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "ssh:mountpoint",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    stdout = str(res.get("stdout") or "")
    lines = stdout.splitlines()
    mounted_marker: str | None = None
    exists_marker: str | None = None
    total_marker: int | None = None
    raw_entries: list[dict[str, str]] = []
    for ln in lines:
        if ln.startswith("REXP_ZM_MOUNTED="):
            mounted_marker = ln.split("=", 1)[1].strip()
        elif ln.startswith("REXP_ZM_EXISTS="):
            exists_marker = ln.split("=", 1)[1].strip()
        elif ln.startswith("REXP_ZM_TOTAL="):
            raw_tot = ln.split("=", 1)[1].strip()
            if raw_tot.isdigit():
                total_marker = int(raw_tot)
        elif exists_marker == "1":
            parsed = _parse_ls_f_line(ln)
            if parsed is not None:
                raw_entries.append(parsed)

    if exists_marker is None:
        err_text = str(res.get("stderr") or "").strip() or f"Remote mount probe exited with code {res.get('returncode')}"
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "ssh:mountpoint",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": err_text[:240],
        }

    exists = exists_marker == "1"
    mounted = mounted_marker == "1"
    check_method = "ssh:mountpoint" if mounted_marker in ("0", "1") else "ssh:test_dir"
    if not exists:
        return {
            "exists": False,
            "mounted": mounted,
            "mountCheckMethod": check_method,
            "health": "unmounted",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "checkedAt": checked_at,
            "error": "",
        }

    sorted_entries = _sort_entries(raw_entries)
    total_count = max(total_marker, len(sorted_entries)) if total_marker is not None else len(sorted_entries)
    truncated = total_count > max_entries
    visible = sorted_entries[:max_entries]
    health = "healthy" if mounted else "directory_only"
    return {
        "exists": True,
        "mounted": mounted,
        "mountCheckMethod": check_method,
        "health": health,
        "entries": visible,
        "entryCount": total_count,
        "truncated": truncated,
        "checkedAt": checked_at,
        "error": "",
    }


class ZonesModulePlugin:
    id = "zones"
    name = "Zone Shared Storage"
    version = "0.2.0"
    description = "分区共享存储目录只读探针（挂载点健康检查、一级模型与数据目录列表、离线加载环境变量约定）。"

    def __init__(self) -> None:
        self._cache_lock = threading.Lock()
        self._cache: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}

    def _read_config(self, ctx: Any) -> dict[str, Any]:
        cfg = dict(ctx.get_plugin_config() or {})
        manifest = ctx.registry.get_manifest() if getattr(ctx, "registry", None) is not None else {}
        if isinstance(manifest, Mapping) and isinstance(manifest.get("zoneStorage"), Mapping):
            fallback = dict(manifest["zoneStorage"])
            if "zones" in fallback and not cfg.get("zones"):
                cfg["zones"] = fallback["zones"]
            for key in ("defaultMountPath", "cacheTtlSeconds", "maxEntries"):
                if key in fallback and key not in cfg:
                    cfg[key] = fallback[key]
        return cfg

    def _collect_zone_specs(self, ctx: Any, cfg: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], str, float, int]:
        default_mount = str(cfg.get("defaultMountPath") or DEFAULT_ZONE_MOUNT_PATH).strip() or DEFAULT_ZONE_MOUNT_PATH
        try:
            cache_ttl_s = max(0.0, float(cfg.get("cacheTtlSeconds", DEFAULT_CACHE_TTL_S)))
        except (TypeError, ValueError):
            cache_ttl_s = DEFAULT_CACHE_TTL_S
        try:
            max_entries = max(1, min(_MAX_ALLOWED_ENTRIES, int(cfg.get("maxEntries", DEFAULT_MAX_ENTRIES))))
        except (TypeError, ValueError):
            max_entries = DEFAULT_MAX_ENTRIES

        nodes_by_zone: dict[str, list[dict[str, Any]]] = {}
        raw_nodes = list(ctx.store.list_nodes()) if hasattr(ctx.store, "list_nodes") else list((ctx.store.nodes or {}).values())
        for node in raw_nodes:
            if not isinstance(node, Mapping):
                continue
            z = str(node.get("zone") or "").strip()
            if not z:
                continue
            try:
                z_clean = validate_zone_id(z)
            except ValueError:
                continue
            nodes_by_zone.setdefault(z_clean, []).append(dict(node))

        specs: dict[str, dict[str, Any]] = {}

        # 1. Explicit zone configurations
        raw_zones = cfg.get("zones")
        if isinstance(raw_zones, Mapping):
            for raw_zid, raw_val in raw_zones.items():
                try:
                    zid = validate_zone_id(raw_zid)
                except ValueError:
                    continue
                if isinstance(raw_val, str):
                    specs[zid] = {
                        "zone": zid,
                        "label": zid,
                        "mountPath": raw_val.strip() or default_mount,
                        "autoMounted": True,
                        "hfOffline": True,
                        "probeNode": None,
                        "local": False,
                    }
                elif isinstance(raw_val, Mapping):
                    specs[zid] = {
                        "zone": zid,
                        "label": str(raw_val.get("label") or zid).strip() or zid,
                        "mountPath": str(raw_val.get("mountPath") or raw_val.get("path") or default_mount).strip() or default_mount,
                        "autoMounted": bool(raw_val.get("autoMounted", True)),
                        "hfOffline": bool(raw_val.get("hfOffline", True)),
                        "probeNode": str(raw_val.get("probeNode") or "").strip() or None,
                        "local": bool(raw_val.get("local", False)),
                    }

        # 2. Discovered zones from store nodes (excluding 'cloud' unless explicitly configured)
        for zid in sorted(nodes_by_zone.keys()):
            if zid == "cloud" and zid not in specs:
                continue
            specs.setdefault(
                zid,
                {
                    "zone": zid,
                    "label": zid,
                    "mountPath": default_mount,
                    "autoMounted": True,
                    "hfOffline": True,
                    "probeNode": None,
                    "local": False,
                },
            )

        # 3. Discovered zone-* features from active scheduler nodes (if available)
        sched = ctx.get_scheduler() if hasattr(ctx, "get_scheduler") else None
        if sched is not None and hasattr(sched, "is_available") and sched.is_available():
            try:
                for sn in sched.list_nodes() or []:
                    for feat in sn.get("features") or []:
                        f_str = str(feat or "").strip()
                        if f_str.startswith("zone-"):
                            try:
                                zid = validate_zone_id(f_str)
                            except ValueError:
                                continue
                            specs.setdefault(
                                zid,
                                {
                                    "zone": zid,
                                    "label": zid,
                                    "mountPath": default_mount,
                                    "autoMounted": True,
                                    "hfOffline": True,
                                    "probeNode": None,
                                    "local": False,
                                },
                            )
            except Exception:
                pass

        return specs, nodes_by_zone, default_mount, cache_ttl_s, max_entries

    def _select_probe_target(
        self,
        spec: Mapping[str, Any],
        zone_nodes: list[dict[str, Any]],
        ctx: Any,
    ) -> tuple[str, str | None, Mapping[str, Any] | None]:
        """Return `(probe_mode, probe_node_id, ssh_target_or_none)`."""
        if spec.get("local"):
            return "local", spec.get("probeNode"), None

        explicit_node_id = spec.get("probeNode")
        if explicit_node_id:
            node = ctx.store.get_node(explicit_node_id)
            if node is None:
                return "missing_node", explicit_node_id, None
            ssh_cfg = node.get("ssh")
            if isinstance(ssh_cfg, Mapping):
                if ssh_cfg.get("local"):
                    return "local", explicit_node_id, None
                return "ssh", explicit_node_id, ssh_cfg
            return "unprobed", explicit_node_id, None

        # Prefer a local node in this zone
        for node in zone_nodes:
            ssh_cfg = node.get("ssh")
            if isinstance(ssh_cfg, Mapping) and ssh_cfg.get("local"):
                return "local", str(node.get("id") or ""), None

        # Next prefer a running node with SSH configured
        running_ssh = [
            n for n in zone_nodes
            if n.get("status") == "running" and isinstance(n.get("ssh"), Mapping) and not n["ssh"].get("local")
        ]
        if running_ssh:
            chosen = running_ssh[0]
            return "ssh", str(chosen.get("id") or ""), chosen["ssh"]

        # Any node with SSH configured
        any_ssh = [n for n in zone_nodes if isinstance(n.get("ssh"), Mapping) and not n["ssh"].get("local")]
        if any_ssh:
            chosen = any_ssh[0]
            return "ssh", str(chosen.get("id") or ""), chosen["ssh"]

        # Local fallback (e.g., single-host Hub or mock mode)
        first_id = str(zone_nodes[0].get("id") or "") if zone_nodes else None
        return "local", first_id or None, None

    def _probe_zone(
        self,
        spec: Mapping[str, Any],
        zone_nodes: list[dict[str, Any]],
        ctx: Any,
        *,
        cache_ttl_s: float,
        max_entries: int,
        refresh: bool = False,
    ) -> dict[str, Any]:
        zid = str(spec["zone"])
        mount_path = str(spec["mountPath"])
        probe_mode, probe_node_id, ssh_target = self._select_probe_target(spec, zone_nodes, ctx)
        cache_key = (zid, mount_path, f"{probe_mode}:{probe_node_id or ''}:{max_entries}")
        now_mono = time.monotonic()

        if not refresh and cache_ttl_s > 0.0:
            with self._cache_lock:
                hit = self._cache.get(cache_key)
                if hit is not None:
                    cached_at_mono, cached_probe = hit
                    if (now_mono - cached_at_mono) < cache_ttl_s:
                        probe_result = dict(cached_probe)
                        probe_result["cached"] = True
                        return self._format_zone_payload(spec, zone_nodes, probe_mode, probe_node_id, probe_result)

        if probe_mode == "missing_node":
            probe_result = {
                "exists": False,
                "mounted": False,
                "mountCheckMethod": "unprobed",
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "checkedAt": int(time.time() * 1000),
                "error": f"Configured probeNode not found in Hub store: {probe_node_id}",
            }
        elif probe_mode == "unprobed":
            probe_result = {
                "exists": False,
                "mounted": False,
                "mountCheckMethod": "unprobed",
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "checkedAt": int(time.time() * 1000),
                "error": f"Configured probeNode has no SSH or local execution config: {probe_node_id}",
            }
        elif probe_mode == "ssh" and ssh_target is not None and getattr(ctx, "ssh_runner", None) is not None:
            probe_result = _probe_remote_mount(ctx.ssh_runner, ssh_target, mount_path, max_entries=max_entries)
        else:
            probe_result = _probe_local_mount(mount_path, max_entries=max_entries)

        if cache_ttl_s > 0.0:
            with self._cache_lock:
                if cache_key not in self._cache and len(self._cache) >= _MAX_CACHE_KEYS:
                    self._cache.pop(next(iter(self._cache)), None)
                self._cache[cache_key] = (time.monotonic(), dict(probe_result))

        probe_result = dict(probe_result)
        probe_result["cached"] = False
        return self._format_zone_payload(spec, zone_nodes, probe_mode, probe_node_id, probe_result)

    @staticmethod
    def _format_zone_payload(
        spec: Mapping[str, Any],
        zone_nodes: list[dict[str, Any]],
        probe_mode: str,
        probe_node_id: str | None,
        probe_result: Mapping[str, Any],
    ) -> dict[str, Any]:
        mount_path = str(spec["mountPath"])
        hf_offline = bool(spec.get("hfOffline", True))
        env_hints = {
            "HF_HUB_OFFLINE": "1" if hf_offline else "0",
            "TRANSFORMERS_OFFLINE": "1" if hf_offline else "0",
            "REXP_ZONE_SHARED_DIR": mount_path,
        }
        return {
            "zone": str(spec["zone"]),
            "label": str(spec.get("label") or spec["zone"]),
            "mountPath": mount_path,
            "autoMounted": bool(spec.get("autoMounted", True)),
            "hfOffline": hf_offline,
            "envHints": env_hints,
            "nodes": sorted(str(n.get("id")) for n in zone_nodes if n.get("id")),
            "probeNode": probe_node_id,
            "probeMode": probe_mode,
            "mountCheckMethod": str(probe_result.get("mountCheckMethod") or "os.path.ismount"),
            "exists": bool(probe_result.get("exists")),
            "mounted": bool(probe_result.get("mounted")),
            "health": str(probe_result.get("health") or "unmounted"),
            "entries": list(probe_result.get("entries") or []),
            "entryCount": int(probe_result.get("entryCount") or 0),
            "truncated": bool(probe_result.get("truncated")),
            "checkedAt": int(probe_result.get("checkedAt") or int(time.time() * 1000)),
            "cached": bool(probe_result.get("cached")),
            "error": str(probe_result.get("error") or ""),
        }

    def get_storage_report(
        self,
        ctx: Any,
        *,
        zone: str | None = None,
        refresh: bool = False,
    ) -> dict[str, Any]:
        cfg = self._read_config(ctx)
        specs, nodes_by_zone, default_mount, cache_ttl_s, max_entries = self._collect_zone_specs(ctx, cfg)
        zone_filter: str | None = None
        if zone is not None and str(zone).strip() != "":
            try:
                zone_filter = validate_zone_id(zone)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_ZONE") from exc
            if zone_filter not in specs:
                raise RouteError(404, f"Zone not found: {zone_filter}", code="ZONE_NOT_FOUND")
            target_ids = [zone_filter]
        else:
            target_ids = sorted(specs.keys())

        results = [
            self._probe_zone(
                specs[zid],
                nodes_by_zone.get(zid, []),
                ctx,
                cache_ttl_s=cache_ttl_s,
                max_entries=max_entries,
                refresh=refresh,
            )
            for zid in target_ids
        ]

        payload: dict[str, Any] = {
            "zones": results,
            "defaultMountPath": default_mount,
            "hfOfflineRecommended": True,
            "checkedAt": int(time.time() * 1000),
        }
        if zone_filter is not None and results:
            payload["zone"] = results[0]
            payload["filter"] = {"zone": zone_filter}
        return payload

    def register_routes(self, router: Any, ctx: Any) -> None:
        def get_zone_storage(req: dict[str, Any]) -> dict[str, Any]:
            if req.get("user") is None:
                raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
            query = req.get("query") or {}
            raw_zone = query.get("zone")
            raw_refresh = query.get("refresh")
            try:
                refresh = parse_strict_bool(raw_refresh, "refresh", default=False)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc
            return self.get_storage_report(ctx, zone=raw_zone, refresh=refresh)

        router.get("/api/plugins/zones/storage", get_zone_storage)
