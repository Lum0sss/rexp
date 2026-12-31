"""Zero-agent Hygon DCU (`BW1000` / `gfx936`) & AMD ROCm SMI CollectorPlugin.

Supports nodes with `accelerator` in `("dcu", "amd", "rocm")` over SSH or local
execution. Runs `hy-smi --showuse --showmeminfo vram --showtemp --showpower
--showpids --json` (compatible with `/opt/hyhal/bin/hy-smi`, `source
/opt/dtk/env.sh`, and `rocm-smi --json` fallback), normalizes metrics into
canonical `GpuMetric` dicts, and feeds `ctx.store.update_gpus(...)` and
`ctx.store.update_processes(...)`.
"""
from __future__ import annotations

import json
import math
import re
import shlex
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import num_or_null

SUPPORTED_ACCELERATORS = frozenset({"dcu", "amd", "rocm"})
_PS_MARKER = "---REXP-PS---"
_CARD_KEY_RE = re.compile(r"^(?:card|dcu|hcu|gpu|device|dev)[_\-\s]*(\d+)$", re.IGNORECASE)
_PID_KEY_RE = re.compile(r"^PID\s*(\d+)$", re.IGNORECASE)
_SAFE_BIN_RE = re.compile(r"^[A-Za-z0-9_./:-]{1,256}$")
_MEM_WITH_UNIT_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(B|KB|KiB|MB|MiB|GB|GiB|TB|TiB)?\s*$", re.IGNORECASE)
_SENTINEL_STRS = frozenset({"", "n/a", "na", "none", "not supported", "unknown", "-", "0x0", "0x0000000000000000"})

_ARCH_FRIENDLY_NAMES: dict[str, str] = {
    "gfx936": "Hygon BW1000 (gfx936)",
    "gfx928": "Hygon K100 (gfx928)",
    "gfx926": "Hygon Z100 (gfx926)",
}


def build_hygon_smi_command(
    *,
    binary: str | None = None,
    include_ps: bool = True,
    device_indices: Sequence[int] | set[int] | None = None,
) -> str:
    """Build a POSIX shell command probing `hy-smi` (with DTK env) or `rocm-smi --json`."""
    if binary:
        clean_bin = str(binary).strip()
        if not _SAFE_BIN_RE.fullmatch(clean_bin):
            raise ValueError(f"Unsafe hy-smi/rocm-smi binary path: {binary!r}")
        bin_select = f"SMI={shlex.quote(clean_bin)}"
    else:
        bin_select = (
            "if [ -x /opt/hyhal/bin/hy-smi ]; then SMI=/opt/hyhal/bin/hy-smi; "
            "elif command -v hy-smi >/dev/null 2>&1; then SMI=$(command -v hy-smi); "
            "elif command -v rocm-smi >/dev/null 2>&1; then SMI=$(command -v rocm-smi); "
            "else echo 'HYGON_SMI_NOT_FOUND' >&2; exit 127; fi"
        )

    dev_flag = ""
    if device_indices is not None:
        clean_idxs = sorted({int(i) for i in device_indices if not isinstance(i, bool) and int(i) >= 0})
        if clean_idxs:
            dev_flag = f" -d {' '.join(str(i) for i in clean_idxs)}"

    ps_part = (
        f"; echo '{_PS_MARKER}':$rc; ps -eo pid=,user:64= 2>/dev/null || true"
        if include_ps
        else ""
    )
    inner = (
        "if [ -r /opt/dtk/env.sh ]; then . /opt/dtk/env.sh >/dev/null 2>&1 || true; fi; "
        f"{bin_select}; "
        f'"$SMI"{dev_flag} --showuse --showmeminfo vram --showtemp --showpower --showpids --json; '
        f"rc=$?{ps_part}; exit $rc"
    )
    return f"env LC_ALL=C sh -c {shlex.quote(inner)}"


def _is_sentinel(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    if not s:
        return True
    if s.startswith("[") and s.endswith("]"):
        return True
    return s.lower() in _SENTINEL_STRS


_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_JSON_LITERAL_RE = re.compile(r"(?:true|false|null)(?![A-Za-z0-9_])")
_VALUE_END_KINDS = frozenset({"STRING", "NUMBER", "LITERAL", "}", "]"})
_VALUE_START_KINDS = frozenset({"STRING", "NUMBER", "LITERAL", "{", "["})


def _repair_smi_json(text: str) -> str:
    """Escape-aware lexer repair for broken `hy-smi --showpower --json` output.

    Inserts missing commas at structural boundaries (`"val""Key"`, `}"Key"`, `]"Key"`,
    `number"Key"`, `}{`, etc.) without touching string interiors, and strips trailing commas
    before `}` or `]`.
    """
    n = len(text)
    i = 0
    tokens: list[tuple[str, str]] = []  # (kind, raw_text)

    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            tokens.append(("WS", text[i:j]))
            i = j
            continue
        if ch == '"':
            j = i + 1
            escaped = False
            while j < n:
                c = text[j]
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    j += 1
                    break
                j += 1
            tokens.append(("STRING", text[i:j]))
            i = j
            continue
        if ch in "{}[]:,":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch == "-" or ("0" <= ch <= "9"):
            m = _JSON_NUMBER_RE.match(text, i)
            if m:
                tokens.append(("NUMBER", m.group(0)))
                i = m.end()
                continue
        if ch in "tfn":
            m = _JSON_LITERAL_RE.match(text, i)
            if m:
                tokens.append(("LITERAL", m.group(0)))
                i = m.end()
                continue
        tokens.append(("OTHER", ch))
        i += 1

    # Pass 1: strip trailing commas before `}` or `]` (preserving whitespace)
    non_ws_indices = [idx for idx, (k, _) in enumerate(tokens) if k != "WS"]
    drop_indices: set[int] = set()
    for pos, tok_idx in enumerate(non_ws_indices):
        if tokens[tok_idx][0] == ",":
            if pos + 1 < len(non_ws_indices) and tokens[non_ws_indices[pos + 1]][0] in ("}", "]", ","):
                drop_indices.add(tok_idx)

    # Pass 2: emit tokens, inserting missing commas at structural value->value/key boundaries
    out: list[str] = []
    prev_sig_kind: str | None = None
    for idx, (kind, raw_tok) in enumerate(tokens):
        if idx in drop_indices:
            continue
        if kind == "WS":
            out.append(raw_tok)
            continue
        if prev_sig_kind in _VALUE_END_KINDS and kind in _VALUE_START_KINDS:
            out.append(",")
        out.append(raw_tok)
        prev_sig_kind = kind
    return "".join(out)


def _iter_outermost_object_spans(text: str) -> list[tuple[int, int]]:
    """Return `(start, end_exclusive)` spans of top-level (depth 0->1->0) `{...}` objects only.

    Never yields nested sub-objects such as `"system": {}` inside an enclosing root object.
    """
    spans: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    depth = 0
    start_idx = -1
    in_string = False
    escaped = False

    while i < n:
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                if depth > 0:
                    in_string = True
            elif ch == "{":
                if depth == 0:
                    start_idx = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start_idx >= 0:
                        spans.append((start_idx, i + 1))
                        start_idx = -1
        i += 1
    return spans


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty hy-smi/rocm-smi output")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

    # Extract ONLY outermost top-level `{...}` object(s); NEVER fall back to nested `{}` sub-objects.
    spans = _iter_outermost_object_spans(text)
    for start, end in spans:
        candidate = text[start:end]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        repaired = _repair_smi_json(candidate)
        try:
            obj = json.loads(repaired)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue

    raise ValueError("No valid JSON object found in hy-smi/rocm-smi output")


def _parse_ps_users(ps_text: str) -> dict[int, str]:
    users: dict[int, str] = {}
    for raw_line in str(ps_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        user = parts[1].strip().split()[0]
        if user:
            users[pid] = user
    return users


def _bytes_or_mem_to_mib(value: Any, *, key_hint: str = "", default_unit: str = "bytes") -> int | None:
    """Convert a hy-smi / rocm-smi memory field to MiB without misclassifying sub-1 MiB byte counts.

    Explicit units in the value string (e.g. `4096 MiB`, `20 GB`) take precedence, followed by
    explicit unit indicators in `key_hint` (e.g. `(B)`, `bytes`, `MiB`, `(MB)`, `(GB)`).
    Unitless raw fields default to `default_unit` (`"bytes"` for hy-smi/rocm-smi sysfs/KFD counters).
    """
    if value is None or isinstance(value, bool):
        return None
    hint_low = key_hint.strip().lower()

    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num) or num < 0:
            return None
        if "(b)" in hint_low or "bytes" in hint_low or hint_low.endswith(("_b", " byte", "_byte")):
            return int(round(num / (1024.0 * 1024.0)))
        if "(kb)" in hint_low or "(kib)" in hint_low or hint_low.endswith(("kib", "_kb", " kb")):
            return int(round(num / 1024.0))
        if "(mb)" in hint_low or "(mib)" in hint_low or hint_low.endswith(("mib", "_mb", " mb")):
            return int(round(num))
        if "(gb)" in hint_low or "(gib)" in hint_low or hint_low.endswith(("gib", "_gb", " gb")):
            return int(round(num * 1024.0))
        if "(tb)" in hint_low or "(tib)" in hint_low or hint_low.endswith(("tib", "_tb", " tb")):
            return int(round(num * 1024.0 * 1024.0))
        if default_unit.lower() in ("mb", "mib"):
            return int(round(num))
        return int(round(num / (1024.0 * 1024.0)))

    s = str(value).strip()
    if _is_sentinel(s):
        return None
    m = _MEM_WITH_UNIT_RE.fullmatch(s)
    if not m:
        num_val = num_or_null(s)
        if num_val is None:
            return None
        return _bytes_or_mem_to_mib(num_val, key_hint=key_hint, default_unit=default_unit)
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "b":
        return int(round(num / (1024.0 * 1024.0)))
    if unit in ("kb", "kib"):
        return int(round(num / 1024.0))
    if unit in ("mb", "mib"):
        return int(round(num))
    if unit in ("gb", "gib"):
        return int(round(num * 1024.0))
    if unit in ("tb", "tib"):
        return int(round(num * 1024.0 * 1024.0))
    return _bytes_or_mem_to_mib(num, key_hint=key_hint, default_unit=default_unit)


def _lookup_first(card: Mapping[str, Any], keys: Sequence[str]) -> tuple[str, Any] | None:
    lower_map = {str(k).lower(): (str(k), v) for k, v in card.items()}
    for key in keys:
        hit = lower_map.get(key.lower())
        if hit is not None and not _is_sentinel(hit[1]):
            return hit
    return None


def _extract_util(card: Mapping[str, Any]) -> int | None:
    hit = _lookup_first(
        card,
        (
            "HCU use (%)",
            "HCU Utilization (%)",
            "DCU use (%)",
            "GPU use (%)",
            "DCU Utilization (%)",
            "GPU Utilization (%)",
            "Average DCU Activity (%)",
            "gfx_activity",
            "utilization",
            "util",
        ),
    )
    if hit is not None:
        val = num_or_null(str(hit[1]).rstrip("%").strip())
        if val is not None:
            return max(0, min(100, int(round(val))))
    for k, v in card.items():
        kl = str(k).lower()
        if ("use (%)" in kl or "utilization" in kl) and not any(
            bad in kl for bad in ("mem", "vram", "hbm", "vcn", "dma", "pcie")
        ):
            if not _is_sentinel(v):
                val = num_or_null(str(v).rstrip("%").strip())
                if val is not None:
                    return max(0, min(100, int(round(val))))
    return None


def _extract_vram(card: Mapping[str, Any]) -> tuple[int | None, int | None]:
    total_hit = _lookup_first(
        card,
        (
            "VRAM Total Memory (B)",
            "VRAM Total Memory (MiB)",
            "VRAM Total Memory (MB)",
            "VRAM Total Memory (GB)",
            "VRAM Total (B)",
            "VRAM Total (MiB)",
            "VRAM Total (MB)",
            "Total Memory (B)",
            "vram_total_bytes",
            "mem_total_bytes",
            "memTotalMiB",
            "vram_total",
        ),
    )
    used_hit = _lookup_first(
        card,
        (
            "VRAM Total Used Memory (B)",
            "VRAM Used Memory (B)",
            "VRAM Total Used Memory (MiB)",
            "VRAM Used Memory (MiB)",
            "VRAM Total Used Memory (MB)",
            "VRAM Used Memory (MB)",
            "VRAM Used (B)",
            "VRAM Used (MiB)",
            "VRAM Used (MB)",
            "Used Memory (B)",
            "vram_used_bytes",
            "mem_used_bytes",
            "memUsedMiB",
            "vram_used",
        ),
    )
    total_mib = _bytes_or_mem_to_mib(total_hit[1], key_hint=total_hit[0]) if total_hit else None
    used_mib = _bytes_or_mem_to_mib(used_hit[1], key_hint=used_hit[0]) if used_hit else None
    return used_mib, total_mib


def _extract_temp(card: Mapping[str, Any]) -> float | None:
    hit = _lookup_first(
        card,
        (
            "Temperature (Sensor edge) (C)",
            "Temperature (Sensor junction) (C)",
            "Temperature (Sensor core) (C)",
            "Temperature (Sensor memory) (C)",
            "Temperature (Sensor mem) (C)",
            "Temperature (Sensor HBM 0) (C)",
            "Temperature (Sensor 1) (C)",
            "Temperature (C)",
            "Temp (C)",
            "temperature",
            "tempC",
        ),
    )
    if hit is not None:
        val = num_or_null(str(hit[1]).replace("C", "").replace("c", "").strip())
        if val is not None:
            return val
    for k, v in card.items():
        kl = str(k).lower()
        if "temp" in kl and not _is_sentinel(v):
            val = num_or_null(str(v).replace("C", "").replace("c", "").strip())
            if val is not None:
                return val
    return None


def _extract_power(card: Mapping[str, Any]) -> tuple[float | None, float | None]:
    pwr_hit = _lookup_first(
        card,
        (
            "Average Graphics Package Power (W)",
            "Current Socket Graphics Package Power (W)",
            "Socket Graphics Package Power (W)",
            "Average GFX Core Power (W)",
            "Average Power (W)",
            "Power (W)",
            "powerW",
            "power",
        ),
    )
    pwr = num_or_null(str(pwr_hit[1]).rstrip("Ww ").strip()) if pwr_hit else None
    if pwr is None:
        for k, v in card.items():
            kl = str(k).lower()
            if "power" in kl and "max" not in kl and "cap" not in kl and "limit" not in kl and not _is_sentinel(v):
                cand = num_or_null(str(v).rstrip("Ww ").strip())
                if cand is not None:
                    pwr = cand
                    break
    lim_hit = _lookup_first(
        card,
        (
            "Max Graphics Package Power (W)",
            "Power Cap (W)",
            "Power Limit (W)",
            "powerLimitW",
        ),
    )
    lim = num_or_null(str(lim_hit[1]).rstrip("Ww ").strip()) if lim_hit else None
    return pwr, lim


def _extract_fan(card: Mapping[str, Any]) -> float | None:
    hit = _lookup_first(card, ("Fan speed (%)", "Fan Speed (%)", "fanPct", "fan_speed"))
    if hit is None:
        return None
    return num_or_null(str(hit[1]).rstrip("% ").strip())


def _extract_clock(card: Mapping[str, Any]) -> float | None:
    hit = _lookup_first(card, ("sclk clock speed:", "SCLK (MHz)", "Clock (MHz)", "clockGrMHz"))
    if hit is None:
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(hit[1]))
    return num_or_null(m.group(1)) if m else None


def _extract_name(card: Mapping[str, Any], *, default_name: str) -> str:
    hit = _lookup_first(
        card,
        (
            "Card model",
            "Card Model",
            "Product Name",
            "Device Name",
            "DCU Model",
            "DCU Name",
            "Card series",
            "Card Series",
            "Card SKU",
            "name",
        ),
    )
    arch_hit = _lookup_first(card, ("GFX Version", "gfx_version", "Architecture", "arch"))
    arch = str(arch_hit[1]).strip().lower() if arch_hit else ""
    if hit is not None:
        raw_name = str(hit[1]).strip()
        if raw_name:
            return raw_name
    if arch and arch in _ARCH_FRIENDLY_NAMES:
        return _ARCH_FRIENDLY_NAMES[arch]
    if arch:
        return f"{default_name} ({arch})"
    return default_name


def _extract_uuid(card: Mapping[str, Any], *, index: int, prefix: str = "dcu") -> str:
    hit = _lookup_first(
        card,
        ("Unique ID", "UUID", "uuid", "Serial Number", "PCI Bus", "BDF", "Device ID"),
    )
    if hit is not None:
        val = str(hit[1]).strip()
        if val:
            return val
    return f"{prefix}-{index}"


def _extract_card_entries(payload: Mapping[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    cards: list[tuple[int, dict[str, Any]]] = []
    for k, v in payload.items():
        if not isinstance(v, Mapping):
            continue
        m = _CARD_KEY_RE.fullmatch(str(k).strip())
        if m:
            cards.append((int(m.group(1)), dict(v)))

    if not cards:
        for list_key in ("cards", "dcus", "devices", "gpus"):
            val = payload.get(list_key)
            if isinstance(val, list):
                for pos, item in enumerate(val):
                    if not isinstance(item, Mapping):
                        continue
                    idx_raw = item.get("index", item.get("card", item.get("dcu_id", pos)))
                    idx_val = num_or_null(idx_raw)
                    idx = int(idx_val) if idx_val is not None else pos
                    cards.append((idx, dict(item)))
                break

    cards.sort(key=lambda pair: pair[0])
    return cards


def _short_proc_name(full_name: str) -> str:
    clean = str(full_name or "").strip()
    if not clean:
        return "unknown"
    return re.split(r"[/\\]", clean)[-1] or clean


def _parse_gpu_indices_spec(raw: Any) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, int) and not isinstance(raw, bool):
        return [raw] if raw >= 0 else []
    if isinstance(raw, list):
        out: list[int] = []
        for x in raw:
            out.extend(_parse_gpu_indices_spec(x))
        return out
    s = str(raw).strip()
    if not s:
        return []
    out = []
    for part in re.split(r"[,\s]+", s):
        p = part.strip()
        if not p:
            continue
        m = _CARD_KEY_RE.fullmatch(p)
        if m:
            out.append(int(m.group(1)))
        elif p.isdigit():
            out.append(int(p))
    return out


def _choose_gpus_for_count(
    num_gpus: int,
    used_mib: int,
    gpus_by_idx: Mapping[int, dict[str, Any]],
    raw_mem_by_idx: Mapping[int, int] | None = None,
) -> list[int]:
    all_cards = list(gpus_by_idx.values())
    if not all_cards:
        return []
    mem_lookup = (
        raw_mem_by_idx
        if raw_mem_by_idx is not None
        else {idx: int(g.get("memUsedMiB") or 0) for idx, g in gpus_by_idx.items()}
    )
    count = max(1, min(len(all_cards), int(num_gpus)))
    if len(all_cards) == 1:
        return [int(all_cards[0]["index"])]
    active = [g for g in all_cards if int(mem_lookup.get(int(g["index"]), 0)) > 0]
    pool = active if len(active) >= count else all_cards
    if count == 1 and used_mib > 0:
        pool = sorted(
            pool,
            key=lambda g: (
                abs(int(mem_lookup.get(int(g["index"]), 0)) - used_mib),
                -int(mem_lookup.get(int(g["index"]), 0)),
                int(g["index"]),
            ),
        )
    else:
        pool = sorted(
            pool,
            key=lambda g: (-int(mem_lookup.get(int(g["index"]), 0)), int(g["index"])),
        )
    return [int(g["index"]) for g in pool[:count]]


def _extract_processes(
    payload: Mapping[str, Any],
    card_entries: Sequence[tuple[int, dict[str, Any]]],
    gpus_by_idx: Mapping[int, dict[str, Any]],
    *,
    pid_users: Mapping[int, str] | None = None,
    raw_mem_by_idx: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    def _add_proc(
        idx: int,
        pid: int,
        full_name: str,
        used_mib: int,
        user: str | None = None,
    ) -> None:
        gpu = gpus_by_idx.get(idx)
        if gpu is None or gpu.get("excluded"):
            return
        uuid = str(gpu["uuid"])
        key = (uuid, pid)
        if key in seen:
            return
        seen.add(key)
        entry: dict[str, Any] = {
            "gpuUuid": uuid,
            "pid": pid,
            "name": _short_proc_name(full_name),
            "fullName": str(full_name or "unknown").strip() or "unknown",
            "usedMiB": max(0, int(used_mib)),
        }
        resolved_user = user or (pid_users.get(pid) if pid_users else None)
        if resolved_user:
            entry["user"] = str(resolved_user)
        procs.append(entry)

    # 1. Per-card process lists or `PID<n>` keys inside card dicts
    for idx, card in card_entries:
        for list_key in ("Processes", "processes", "PIDs", "pids"):
            raw_list = card.get(list_key)
            if isinstance(raw_list, list):
                for item in raw_list:
                    if not isinstance(item, Mapping):
                        continue
                    pid_val = num_or_null(item.get("pid") or item.get("PID"))
                    if pid_val is None:
                        continue
                    fname = str(
                        item.get("fullName")
                        or item.get("process_name")
                        or item.get("Process Name")
                        or item.get("name")
                        or item.get("comm")
                        or "unknown"
                    )
                    mem_key = next(
                        (
                            k
                            for k in (
                                "usedMiB",
                                "vram_used_bytes",
                                "VRAM Used",
                                "vram_used",
                                "used_memory",
                                "memory",
                            )
                            if k in item and not _is_sentinel(item[k])
                        ),
                        "",
                    )
                    used_mib = _bytes_or_mem_to_mib(item[mem_key], key_hint=mem_key) if mem_key else 0
                    _add_proc(idx, int(pid_val), fname, int(used_mib or 0), user=item.get("user"))
        for k, v in card.items():
            m = _PID_KEY_RE.fullmatch(str(k).strip())
            if not m:
                continue
            pid = int(m.group(1))
            if isinstance(v, Mapping):
                fname = str(v.get("Process Name") or v.get("process_name") or v.get("name") or "unknown")
                mem_key = next(
                    (
                        mk
                        for mk in ("usedMiB", "VRAM Used", "vram_used_bytes", "vram_used", "used_memory")
                        if mk in v and not _is_sentinel(v[mk])
                    ),
                    "",
                )
                mem_hint = mem_key if mem_key == "usedMiB" else (f"{mem_key} (B)" if mem_key else "(B)")
                used_mib = _bytes_or_mem_to_mib(v[mem_key], key_hint=mem_hint) or 0 if mem_key else 0
                _add_proc(idx, pid, fname, used_mib, user=v.get("user"))
            else:
                parts = [p.strip() for p in str(v).split(",")]
                fname = parts[0] if parts and parts[0] else "unknown"
                mem_raw = parts[2] if len(parts) >= 3 else (parts[1] if len(parts) >= 2 else "0")
                used_mib = _bytes_or_mem_to_mib(mem_raw, key_hint="(B)") or 0
                _add_proc(idx, pid, fname, used_mib)

    # 2. Top-level `system` dict (`rocm-smi --showpids --json` / `hy-smi --showpids --json`)
    sys_section = payload.get("system")
    if isinstance(sys_section, Mapping):
        for k, v in sys_section.items():
            m = _PID_KEY_RE.fullmatch(str(k).strip())
            if not m:
                continue
            pid = int(m.group(1))
            if isinstance(v, Mapping):
                fname = str(v.get("Process Name") or v.get("process_name") or v.get("name") or "unknown")
                mem_key = next(
                    (
                        mk
                        for mk in ("usedMiB", "VRAM Used", "vram_used_bytes", "vram_used", "used_memory")
                        if mk in v and not _is_sentinel(v[mk])
                    ),
                    "",
                )
                mem_hint = mem_key if mem_key == "usedMiB" else (f"{mem_key} (B)" if mem_key else "(B)")
                used_mib = _bytes_or_mem_to_mib(v[mem_key], key_hint=mem_hint) or 0 if mem_key else 0
                explicit_gpus = (
                    v.get("GPU(s)")
                    if "GPU(s)" in v
                    else v.get("gpu_index", v.get("card", v.get("dcu_id")))
                )
                target_idxs = _parse_gpu_indices_spec(explicit_gpus)
                if not target_idxs:
                    num_g = int(num_or_null(v.get("num_gpus") or 1) or 1)
                    target_idxs = _choose_gpus_for_count(num_g, used_mib, gpus_by_idx, raw_mem_by_idx)
                for tidx in target_idxs:
                    _add_proc(tidx, pid, fname, used_mib, user=v.get("user"))
            else:
                parts = [p.strip() for p in str(v).split(",")]
                if not parts:
                    continue
                fname = parts[0] or "unknown"
                second = parts[1] if len(parts) >= 2 else "1"
                mem_raw = parts[2] if len(parts) >= 3 else "0"
                used_mib = _bytes_or_mem_to_mib(mem_raw, key_hint="(B)") or 0
                if _CARD_KEY_RE.fullmatch(second):
                    target_idxs = _parse_gpu_indices_spec(second)
                else:
                    num_g = int(num_or_null(second) or 1)
                    target_idxs = _choose_gpus_for_count(num_g, used_mib, gpus_by_idx, raw_mem_by_idx)
                for tidx in target_idxs:
                    _add_proc(tidx, pid, fname, used_mib)

    # 3. Top-level `processes` / `pids` list
    for list_key in ("processes", "pids"):
        raw_list = payload.get(list_key)
        if isinstance(raw_list, list):
            for item in raw_list:
                if not isinstance(item, Mapping):
                    continue
                pid_val = num_or_null(item.get("pid") or item.get("PID"))
                if pid_val is None:
                    continue
                fname = str(item.get("fullName") or item.get("process_name") or item.get("name") or "unknown")
                mem_raw = item.get("usedMiB", item.get("vram_used_bytes", item.get("vram_used", 0)))
                mem_hint = "usedMiB" if "usedMiB" in item else "(B)"
                used_mib = _bytes_or_mem_to_mib(mem_raw, key_hint=mem_hint) or 0
                explicit_gpus = item.get("gpu_index", item.get("card", item.get("dcu_id", item.get("index"))))
                target_idxs = _parse_gpu_indices_spec(explicit_gpus)
                if not target_idxs:
                    target_idxs = _choose_gpus_for_count(1, used_mib, gpus_by_idx, raw_mem_by_idx)
                for tidx in target_idxs:
                    _add_proc(tidx, int(pid_val), fname, used_mib, user=item.get("user"))

    return procs


def parse_hygon_smi_json(
    payload: Mapping[str, Any] | str,
    *,
    pid_users: Mapping[int, str] | None = None,
    excluded_gpus: Sequence[int] | set[int] | None = None,
    excluded_gpu_reasons: Mapping[str, str] | None = None,
    default_name: str = "Hygon DCU",
    gpu_filter: str | re.Pattern[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse `hy-smi --json` or `rocm-smi --json` into `(gpus, processes)`."""
    obj = _extract_json_object(payload) if isinstance(payload, str) else dict(payload)
    card_entries = _extract_card_entries(obj)

    excluded_set = (
        {int(i) for i in excluded_gpus if not isinstance(i, bool) and int(i) >= 0}
        if excluded_gpus
        else set()
    )
    excl_reasons = dict(excluded_gpu_reasons or {})
    filter_re = re.compile(gpu_filter) if isinstance(gpu_filter, str) and gpu_filter else gpu_filter

    gpus: list[dict[str, Any]] = []
    gpus_by_idx: dict[int, dict[str, Any]] = {}
    raw_mem_by_idx: dict[int, int] = {}

    for idx, card in card_entries:
        name = _extract_name(card, default_name=default_name)
        uuid = _extract_uuid(card, index=idx)
        mem_used, mem_total = _extract_vram(card)
        raw_mem_by_idx[idx] = int(mem_used or 0)
        # Check excluded indices BEFORE gpuFilter (matching nvidia_smi.py so faulty DCUs stay shielded!)
        if idx in excluded_set:
            gpu_metric: dict[str, Any] = {
                "index": idx,
                "uuid": uuid,
                "name": name or "Excluded DCU",
                "util": 0,
                "memUsedMiB": 0,
                "memTotalMiB": int(mem_total) if mem_total is not None else 0,
                "tempC": None,
                "powerW": None,
                "powerLimitW": None,
                "fanPct": None,
                "clockGrMHz": None,
                "pstate": None,
                "processes": [],
                "excluded": True,
                "excludedReason": excl_reasons.get(str(idx), "hardware_fault"),
            }
        else:
            if filter_re is not None and not filter_re.search(name):
                continue
            power_w, power_limit_w = _extract_power(card)
            gpu_metric = {
                "index": idx,
                "uuid": uuid,
                "name": name,
                "util": _extract_util(card),
                "memUsedMiB": mem_used,
                "memTotalMiB": mem_total,
                "tempC": _extract_temp(card),
                "powerW": power_w,
                "powerLimitW": power_limit_w,
                "fanPct": _extract_fan(card),
                "clockGrMHz": _extract_clock(card),
                "pstate": None,
                "processes": [],
            }
        gpus.append(gpu_metric)
        gpus_by_idx[idx] = gpu_metric

    procs = _extract_processes(
        obj,
        card_entries,
        gpus_by_idx,
        pid_users=pid_users,
        raw_mem_by_idx=raw_mem_by_idx,
    )
    procs_by_uuid: dict[str, list[dict[str, Any]]] = {}
    for p in procs:
        procs_by_uuid.setdefault(str(p["gpuUuid"]), []).append(dict(p))
    for g in gpus:
        if not g.get("excluded"):
            g["processes"] = procs_by_uuid.get(str(g["uuid"]), [])

    return gpus, procs


def parse_hygon_smi_output(
    stdout: str,
    *,
    excluded_gpus: Sequence[int] | set[int] | None = None,
    excluded_gpu_reasons: Mapping[str, str] | None = None,
    default_name: str = "Hygon DCU",
    gpu_filter: str | re.Pattern[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int | None]:
    """Parse combined `hy-smi --json` + `---REXP-PS---:<rc>` + `ps` output."""
    text = str(stdout or "")
    smi_part = text
    ps_part = ""
    smi_rc: int | None = None
    if _PS_MARKER in text:
        smi_part, rest = text.split(_PS_MARKER, 1)
        lines = rest.splitlines()
        if lines:
            first = lines[0].strip()
            if first.startswith(":"):
                try:
                    smi_rc = int(first[1:].strip())
                except ValueError:
                    smi_rc = None
            ps_part = "\n".join(lines[1:])
    pid_users = _parse_ps_users(ps_part) if ps_part else {}
    gpus, procs = parse_hygon_smi_json(
        smi_part,
        pid_users=pid_users,
        excluded_gpus=excluded_gpus,
        excluded_gpu_reasons=excluded_gpu_reasons,
        default_name=default_name,
        gpu_filter=gpu_filter,
    )
    return gpus, procs, smi_rc


class _CollectorHandle:
    def __init__(self, stop_fn: Any) -> None:
        self._stop_fn = stop_fn
        self._lock = threading.Lock()
        self._stopped = False

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop_fn()


def _resolve_healthy_dcu_indices(
    node: Mapping[str, Any],
    live_node: Mapping[str, Any] | None,
    excluded_set: set[int],
    known_real_indices: Sequence[int] | None = None,
) -> tuple[list[int] | None, bool]:
    """Return `(healthy_indices_or_none, all_known_excluded)` when `excluded_set` is non-empty."""
    if not excluded_set:
        return None, False
    known: set[int] = set()
    if known_real_indices is not None:
        for raw_i in known_real_indices:
            if isinstance(raw_i, bool):
                continue
            try:
                idx_val = int(raw_i)
            except (TypeError, ValueError):
                continue
            if idx_val >= 0:
                known.add(idx_val)
    for src in (live_node, node):
        if not isinstance(src, Mapping):
            continue
        for g in src.get("gpus") or []:
            if isinstance(g, Mapping) and not g.get("_syntheticExcluded"):
                gi = num_or_null(g.get("index"))
                if gi is not None and int(gi) >= 0:
                    known.add(int(gi))
        pmap = src.get("physicalToSlurmIndex") or src.get("physical_to_slurm_index")
        if isinstance(pmap, Mapping):
            for k in pmap.keys():
                ki = num_or_null(k)
                if ki is not None and int(ki) >= 0:
                    known.add(int(ki))
        raw_cnt = src.get("gpuCount") or src.get("gpu_count")
        if raw_cnt is None and isinstance(src.get("meta"), Mapping):
            raw_cnt = src["meta"].get("gpuCount") or src["meta"].get("gpu_count")
        cnt_val = num_or_null(raw_cnt)
        if cnt_val is not None and int(cnt_val) > 0:
            known.update(range(int(cnt_val)))
    if not known:
        return None, False
    healthy = sorted(i for i in known if i not in excluded_set)
    if not healthy:
        return [], True
    return healthy, False


def _infer_default_dcu_name(
    node: Mapping[str, Any],
    live_node: Mapping[str, Any] | None = None,
    *,
    accel: str = "dcu",
) -> str:
    """Infer a friendly DCU model name from Slurm gpuTypes/features when hy-smi omits Card model."""
    tokens: list[str] = []
    for src in (live_node, node):
        if not isinstance(src, Mapping):
            continue
        gpu_types = src.get("slurmGpuTypes")
        if isinstance(gpu_types, Mapping):
            for k in gpu_types.keys():
                s = str(k or "").strip().lower()
                if s:
                    tokens.append(s)
        feats = src.get("features")
        if isinstance(feats, (list, tuple, set)):
            for f in feats:
                s = str(f or "").strip().lower()
                if s:
                    tokens.append(s)

    for tok in tokens:
        if "gfx936" in tok or "bw1000" in tok or "bw-1000" in tok or "bw_1000" in tok:
            return _ARCH_FRIENDLY_NAMES["gfx936"]
    for tok in tokens:
        if "gfx928" in tok or re.search(r"(?:^|[^a-z0-9])k100(?:$|[^a-z0-9]|[a-z])", tok):
            return _ARCH_FRIENDLY_NAMES["gfx928"]
    for tok in tokens:
        if "gfx926" in tok or re.search(r"(?:^|[^a-z0-9])z100(?:$|[^a-z0-9]|[a-z])", tok):
            return _ARCH_FRIENDLY_NAMES["gfx926"]
    return "Hygon DCU" if accel == "dcu" else "AMD ROCm GPU"


def _synthesize_shielded_dcu(idx: int, excl_reasons: Mapping[str, str], default_name: str) -> dict[str, Any]:
    return {
        "index": idx,
        "uuid": f"excluded-dcu-{idx}",
        "name": f"Excluded {default_name}",
        "util": 0,
        "memUsedMiB": 0,
        "memTotalMiB": 0,
        "tempC": None,
        "powerW": None,
        "powerLimitW": None,
        "fanPct": None,
        "clockGrMHz": None,
        "pstate": None,
        "processes": [],
        "excluded": True,
        "excludedReason": excl_reasons.get(str(idx), "hardware_fault"),
        "_syntheticExcluded": True,
    }


class HygonDcuCollector:
    """Zero-agent CollectorPlugin for Hygon DCU (`BW1000`/`gfx936`) and AMD ROCm GPUs."""

    id = "hygon-dcu"
    name = "Hygon DCU / ROCm SMI Collector"
    version = "0.2.0"
    channel = "gpu"
    description = (
        "通过 SSH 或本机执行 hy-smi / rocm-smi --json 采集海光 DCU (BW1000/gfx936) 与 AMD ROCm "
        "加速卡利用率、显存、温度、功耗与计算进程。"
    )

    def supports(self, node: Mapping[str, Any]) -> bool:
        accel = str(node.get("accelerator") or "").strip().lower()
        return bool(node.get("ssh") and not node.get("noGpu") and accel in SUPPORTED_ACCELERATORS)

    def poll_once(
        self,
        node: Mapping[str, Any],
        ctx: Any,
        *,
        command: str | None = None,
        timeout_s: float = 15.0,
        idle_util: float = 5.0,
        idle_mem: float = 500.0,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        node_id = str(node["id"])
        ssh_target = node["ssh"]
        cfg = ctx.get_plugin_config() if (ctx is not None and hasattr(ctx, "get_plugin_config")) else {}
        binary = (cfg or {}).get("binary")
        now_ms = int(time.time() * 1000)

        live_node = ctx.store.get_node(node_id) if hasattr(ctx.store, "get_node") else None
        excluded = (
            live_node.get("excludedGpus")
            if isinstance(live_node, Mapping) and live_node.get("excludedGpus") is not None
            else node.get("excludedGpus")
        )
        excluded_reasons = (
            live_node.get("excludedGpuReasons")
            if isinstance(live_node, Mapping) and live_node.get("excludedGpuReasons") is not None
            else node.get("excludedGpuReasons")
        )
        excluded_set = (
            {int(i) for i in excluded if not isinstance(i, bool) and int(i) >= 0}
            if excluded
            else set()
        )
        excl_reason_map = dict(excluded_reasons or {})
        accel = str(node.get("accelerator") or "dcu").strip().lower()
        default_name = _infer_default_dcu_name(node, live_node, accel=accel)
        gpu_filter = str(node["gpuFilter"]) if node.get("gpuFilter") else None

        healthy_idxs: list[int] | None = None
        all_excluded = False
        if command is None and excluded_set:
            known_real_indices = (
                ctx.store.get_known_real_gpu_indices(node_id)
                if hasattr(ctx.store, "get_known_real_gpu_indices")
                else None
            )
            healthy_idxs, all_excluded = _resolve_healthy_dcu_indices(
                node,
                live_node,
                excluded_set,
                known_real_indices=known_real_indices,
            )
            if all_excluded:
                live_res = ctx.ssh_runner.exec(ssh_target, "true", timeout_s=min(timeout_s, 10.0))
                if not live_res.get("ok") or live_res.get("returncode") != 0:
                    err_live = (
                        str(live_res.get("stderr") or "").strip()
                        or f"SSH liveness check failed (rc={live_res.get('returncode')})"
                    )
                    ctx.store.set_channel_status(
                        node_id,
                        "gpu",
                        {"state": "error", "error": err_live[:300], "at": now_ms},
                    )
                    return [], []
                shielded = [_synthesize_shielded_dcu(i, excl_reason_map, default_name) for i in sorted(excluded_set)]
                ctx.store.set_channel_status(
                    node_id,
                    "gpu",
                    {"state": "connected", "error": "", "at": now_ms},
                )
                ctx.store.update_gpus(
                    node_id,
                    shielded,
                    idle_util_threshold=idle_util,
                    idle_mem_mib_threshold=idle_mem,
                    now_ms=now_ms,
                )
                ctx.store.update_processes(
                    node_id,
                    [],
                    idle_util_threshold=idle_util,
                    idle_mem_mib_threshold=idle_mem,
                    now_ms=now_ms,
                )
                return shielded, []

        cmd = command or build_hygon_smi_command(binary=binary, device_indices=healthy_idxs)

        res = ctx.ssh_runner.exec(ssh_target, cmd, timeout_s=timeout_s)
        stdout = str(res.get("stdout") or "")
        stderr = str(res.get("stderr") or "").strip()

        try:
            gpus, procs, smi_rc = parse_hygon_smi_output(
                stdout,
                excluded_gpus=excluded,
                excluded_gpu_reasons=excluded_reasons,
                default_name=default_name,
                gpu_filter=gpu_filter,
            )
        except ValueError as exc:
            err_msg = stderr or str(exc) or f"exit code {res.get('returncode')}"
            ctx.store.set_channel_status(
                node_id,
                "gpu",
                {"state": "error", "error": err_msg[:300], "at": now_ms},
            )
            return [], []

        if smi_rc is not None and smi_rc != 0 and not gpus:
            ctx.store.set_channel_status(
                node_id,
                "gpu",
                {"state": "error", "error": (stderr or f"hy-smi exit code {smi_rc}")[:300], "at": now_ms},
            )
            return [], []

        if excluded_set and healthy_idxs is not None:
            present = {int(g["index"]) for g in gpus}
            for ex_idx in sorted(excluded_set):
                if ex_idx not in present:
                    gpus.append(_synthesize_shielded_dcu(ex_idx, excl_reason_map, default_name))
            gpus.sort(key=lambda g: int(g["index"]))

        if not gpus and not node.get("noGpu") and not all_excluded:
            err_empty = stderr or "No DCU/GPU devices parsed from hy-smi/rocm-smi output"
            ctx.store.set_channel_status(
                node_id,
                "gpu",
                {"state": "error", "error": err_empty[:300], "at": now_ms},
            )
            return [], []

        ctx.store.set_channel_status(
            node_id,
            "gpu",
            {"state": "connected", "error": "", "at": now_ms},
        )
        if gpus:
            ctx.store.update_gpus(
                node_id,
                gpus,
                idle_util_threshold=idle_util,
                idle_mem_mib_threshold=idle_mem,
                now_ms=now_ms,
            )
            ctx.store.update_processes(
                node_id,
                procs,
                idle_util_threshold=idle_util,
                idle_mem_mib_threshold=idle_mem,
                now_ms=now_ms,
            )
        return gpus, procs

    def attach(self, node: Mapping[str, Any], ctx: Any) -> _CollectorHandle:
        cfg = ctx.get_plugin_config() if hasattr(ctx, "get_plugin_config") else {}
        cfg = dict(cfg or {})
        interval_s = max(0.5, float(cfg.get("intervalMs", 2000)) / 1000.0)
        timeout_s = max(2.0, float(cfg.get("timeoutMs", 15000)) / 1000.0)
        mon_cfg = (
            ctx.registry.get_plugin_config("modules", "monitor")
            if getattr(ctx, "registry", None) is not None
            else {}
        ) or {}
        idle_util = float(mon_cfg.get("idleUtilThreshold", 5))
        idle_mem = float(mon_cfg.get("idleMemMiBThreshold", 500))

        stop_event = threading.Event()
        node_id = str(node["id"])

        def _loop() -> None:
            while not stop_event.is_set():
                try:
                    self.poll_once(
                        node,
                        ctx,
                        command=None,
                        timeout_s=timeout_s,
                        idle_util=idle_util,
                        idle_mem=idle_mem,
                    )
                except Exception as exc:
                    ctx.store.set_channel_status(
                        node_id,
                        "gpu",
                        {"state": "error", "error": str(exc)[:300], "at": int(time.time() * 1000)},
                    )
                if stop_event.wait(timeout=interval_s):
                    break

        worker = threading.Thread(
            target=_loop,
            name=f"rexp-hygon-dcu-{node_id}",
            daemon=True,
        )
        worker.start()

        def _stop() -> None:
            stop_event.set()
            if worker.is_alive():
                worker.join(timeout=2.0)

        return _CollectorHandle(_stop)
