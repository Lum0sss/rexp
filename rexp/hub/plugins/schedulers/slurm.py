"""Slurm 26.11.1 (`data_parser/v0.0.46`) SchedulerPlugin + in-memory MockSlurmSchedulerPlugin.

Strictly aligned with real Slurm 26.11.1 JSON outputs (`scontrol show node --json`,
`squeue --json`, `sacct --json`) and native single-GPU Drain/Resume:
`scontrol update TresName=gres/gpu NodeName=<node> Index=<idx> Action=Drain|Resume`
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import (
    SubmitJobSpec,
    map_slurm_state,
    ok_envelope,
    validate_gpu_index,
    validate_job_id,
    validate_reason,
    validate_slurm_ident,
)

# Slurm sentinel for unset unsigned 32-bit/64-bit numbers (e.g. sacct time.start = 4294967294)
SLURM_NO_VAL = 4294967294

_GRES_ITEM_RE = re.compile(
    r"gpu(?::([A-Za-z0-9_.-]+))?:(\d+)(?:\(([^)]*)\))?",
    re.IGNORECASE,
)

_MAX_EXPANDED_HOSTS = 1024

_UNAVAILABLE_NODE_STATES = frozenset({
    "DOWN",
    "DRAIN",
    "DRAINING",
    "DRAINED",
    "FAIL",
    "FAILING",
    "NOT_RESPONDING",
})


def _split_top_level_commas(expr: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in expr:
        if ch == "[":
            depth += 1
            buf.append(ch)
        elif ch == "]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            token = "".join(buf).strip()
            if token:
                parts.append(token)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _expand_single_host_pattern(pattern: str, limit: int = _MAX_EXPANDED_HOSTS) -> list[str]:
    lb = pattern.find("[")
    if lb == -1:
        return [pattern]
    rb = pattern.find("]", lb + 1)
    if rb == -1:
        return [pattern]
    prefix = pattern[:lb]
    bracket = pattern[lb + 1 : rb]
    suffix = pattern[rb + 1 :]

    variants: list[str] = []
    for item in bracket.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            if lo_s.isdigit() and hi_s.isdigit():
                lo, hi = int(lo_s), int(hi_s)
                width = len(lo_s) if (len(lo_s) > 1 and lo_s.startswith("0")) else 0
                if lo <= hi:
                    for n in range(lo, min(hi + 1, lo + limit)):
                        variants.append(str(n).zfill(width) if width else str(n))
                    continue
        variants.append(tok)

    out: list[str] = []
    for v in variants:
        for tail in _expand_single_host_pattern(suffix, limit=max(1, limit - len(out))):
            out.append(f"{prefix}{v}{tail}")
            if len(out) >= limit:
                return out
    return out


def expand_slurm_hostlist(expr: str | None) -> list[str]:
    """Expand Slurm compressed hostlist expressions (e.g. `node-[01-02,04],node-a,node-b`)."""
    raw = str(expr or "").strip()
    if not raw or raw.lower() == "none assigned":
        return []
    out: list[str] = []
    seen: set[str] = set()
    for token in _split_top_level_commas(raw):
        for host in _expand_single_host_pattern(token):
            if host and host not in seen:
                seen.add(host)
                out.append(host)
                if len(out) >= _MAX_EXPANDED_HOSTS:
                    return out
    return out


def _parse_job_report_payload(comment: Any, extra: Any) -> dict[str, Any] | None:
    """Extract optional JSON self-reported progress/stage/metrics from Slurm `extra` or `comment`."""
    candidates: list[Any] = [extra]
    if isinstance(comment, Mapping):
        candidates.extend([comment.get("job"), comment.get("administrator"), comment.get("system")])
    else:
        candidates.append(comment)

    for cand in candidates:
        if isinstance(cand, Mapping):
            parsed = dict(cand)
        elif isinstance(cand, str):
            text = cand.strip()
            if not text.startswith("{"):
                continue
            try:
                loaded = json.loads(text)
            except ValueError:
                continue
            if not isinstance(loaded, dict):
                continue
            parsed = loaded
        else:
            continue

        report: dict[str, Any] = {}
        if "progress" in parsed:
            report["progress"] = parsed["progress"]
        if "stage" in parsed:
            report["stage"] = str(parsed["stage"])
        if "message" in parsed:
            report["message"] = str(parsed["message"])
        if isinstance(parsed.get("metrics"), Mapping):
            report["metrics"] = dict(parsed["metrics"])
        if report:
            return report
    return None


def unwrap_slurm_number(val: Any, *, zero_is_none: bool = False) -> int | float | None:
    """Safely unwrap Slurm 26.11 `{set, infinite, number}` objects and `NO_VAL` sentinels."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Mapping):
        if val.get("infinite") is True or val.get("set") is False:
            return None
        num = val.get("number")
    else:
        num = val

    if not isinstance(num, (int, float)) or isinstance(num, bool):
        return None
    if num >= SLURM_NO_VAL:
        return None
    if zero_is_none and num == 0:
        return None
    return num


def parse_idx_spec(raw: str | None) -> list[int]:
    """Parse Slurm GPU index ranges like `'0'`, `'0,2-3'`, `'IDX:0,2'`, `'N/A'` -> sorted ints."""
    if not raw:
        return []
    text = str(raw).strip()
    if text.upper().startswith("IDX:"):
        text = text[4:].strip()
    if not text or text.upper() in ("N/A", "NONE", "-"):
        return []
    out: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            try:
                lo, hi = int(bounds[0]), int(bounds[1])
                if 0 <= lo <= hi <= 128:
                    out.update(range(lo, hi + 1))
            except ValueError:
                continue
        else:
            try:
                idx = int(token)
                if 0 <= idx <= 128:
                    out.add(idx)
            except ValueError:
                continue
    return sorted(out)


def parse_gres_spec(gres_str: str | None) -> dict[str, Any]:
    """Parse Slurm `gres` or `gres_used` strings like `'gpu:rtx4080s:1(S:0)'` or `'gpu:rtx4080s:1(IDX:0)'`."""
    total = 0
    by_type: dict[str, int] = {}
    indices: set[int] = set()
    if not gres_str:
        return {"total": 0, "byType": {}, "indices": []}

    for match in _GRES_ITEM_RE.finditer(str(gres_str)):
        gpu_type = match.group(1) or "generic"
        count = int(match.group(2))
        paren = match.group(3) or ""
        total += count
        by_type[gpu_type] = by_type.get(gpu_type, 0) + count
        if "IDX:" in paren.upper():
            for token in paren.split(";"):
                if "IDX:" in token.upper():
                    indices.update(parse_idx_spec(token))
    return {"total": total, "byType": by_type, "indices": sorted(indices)}


def _parse_gres_indices_by_type(gres_str: str | None) -> dict[str, set[int]]:
    """Extract per-GPU-type index sets from a Slurm `gres_used` string."""
    by_type: dict[str, set[int]] = {}
    if not gres_str:
        return by_type
    for match in _GRES_ITEM_RE.finditer(str(gres_str)):
        gpu_type = match.group(1) or "generic"
        paren = match.group(3) or ""
        slot = by_type.setdefault(gpu_type, set())
        if "IDX:" in paren.upper():
            for token in paren.split(";"):
                if "IDX:" in token.upper():
                    slot.update(parse_idx_spec(token))
    return by_type


def _gpu_type_for_index(gpu_types: Mapping[str, int], gpu_index: int) -> str:
    """Resolve the GPU model for a Slurm GRES index on (possibly heterogeneous) nodes."""
    offset = 0
    for gpu_type, count in gpu_types.items():
        cnt = max(0, int(count))
        if offset <= gpu_index < offset + cnt:
            return gpu_type
        offset += cnt
    return next(iter(gpu_types.keys()), "generic")


def _compute_available_gpu_types(
    gpu_types: Mapping[str, int],
    *,
    gres_used_str: str | None = None,
    allocated_indices: Sequence[int] = (),
    drained_gpus: Sequence[Mapping[str, Any]] = (),
    available_gpus: int | None = None,
) -> dict[str, int]:
    """Compute per-GPU-type available counts (`total - union(allocated, drained)`).

    Handles heterogeneous nodes where typeless jobs emit `generic` indices in `gres_used`
    and conservatively clamps unindexed generic usage so `sum(available.values()) <= available_gpus`.
    """
    if not gpu_types:
        return {}

    used_spec = parse_gres_spec(gres_used_str) if gres_used_str else {"total": 0, "byType": {}, "indices": []}
    raw_used_indices_by_type = _parse_gres_indices_by_type(gres_used_str) if gres_used_str else {}

    mapped_used_indices: dict[str, set[int]] = {k: set() for k in gpu_types}
    for raw_type, idxs in raw_used_indices_by_type.items():
        if raw_type in mapped_used_indices:
            mapped_used_indices[raw_type].update(int(i) for i in idxs)
        else:
            for idx in idxs:
                gtype = _gpu_type_for_index(gpu_types, int(idx))
                if gtype in mapped_used_indices:
                    mapped_used_indices[gtype].add(int(idx))

    already_mapped = set().union(*mapped_used_indices.values()) if mapped_used_indices else set()
    for idx in allocated_indices:
        idx_int = int(idx)
        if idx_int not in already_mapped:
            gtype = _gpu_type_for_index(gpu_types, idx_int)
            if gtype in mapped_used_indices:
                mapped_used_indices[gtype].add(idx_int)
                already_mapped.add(idx_int)

    drained_by_type: dict[str, set[int]] = {k: set() for k in gpu_types}
    for dg in drained_gpus:
        if not isinstance(dg, Mapping):
            continue
        try:
            idx = int(dg.get("index"))
        except (TypeError, ValueError):
            continue
        raw_type = str(dg.get("gpuType") or "").strip()
        if raw_type in gpu_types:
            gtype = raw_type
        else:
            matched = next((t for t, idxs in mapped_used_indices.items() if idx in idxs and t in gpu_types), None)
            gtype = matched or _gpu_type_for_index(gpu_types, idx)
        if gtype in drained_by_type:
            drained_by_type[gtype].add(idx)

    available: dict[str, int] = {}
    for gtype, total_raw in gpu_types.items():
        total_cnt = max(0, int(total_raw))
        alloc_idxs = mapped_used_indices.get(gtype, set())
        drain_idxs = drained_by_type.get(gtype, set())
        used_cnt = int(used_spec["byType"].get(gtype, 0))
        raw_indexed_cnt = len(raw_used_indices_by_type.get(gtype, set()))
        unindexed_for_type = max(0, used_cnt - raw_indexed_cnt)
        unavail = min(total_cnt, len(alloc_idxs | drain_idxs) + unindexed_for_type)
        available[gtype] = max(0, total_cnt - unavail)

    # Account for untyped/unknown `gres_used` counts that had no `IDX:` specification
    unindexed_unknown = 0
    for raw_type, raw_cnt in (used_spec.get("byType") or {}).items():
        if raw_type not in gpu_types:
            unindexed_unknown += max(0, int(raw_cnt) - len(raw_used_indices_by_type.get(raw_type, set())))

    excess = unindexed_unknown
    if available_gpus is not None:
        cap = max(0, int(available_gpus))
        excess = max(excess, sum(available.values()) - cap)

    while excess > 0:
        candidates = [t for t, v in available.items() if v > 0]
        if not candidates:
            break
        pick = max(candidates, key=lambda t: available[t])
        available[pick] -= 1
        excess -= 1

    return available


def _parse_tres_gpu_count(tres_str: str | None) -> tuple[int, str | None]:
    if not tres_str:
        return 0, None
    total = 0
    gpu_type: str | None = None
    for part in str(tres_str).split(","):
        item = part.strip()
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k_clean = k.strip().replace("\\/", "/")
        if k_clean == "gres/gpu":
            try:
                total = max(total, int(v))
            except ValueError:
                pass
        elif k_clean.startswith("gres/gpu:"):
            tname = k_clean.split("gres/gpu:", 1)[1]
            try:
                cnt = int(v)
                if cnt > 0:
                    gpu_type = tname
                    total = max(total, cnt)
            except ValueError:
                pass
    return total, gpu_type


def parse_scontrol_nodes_json(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse `scontrol show node --json` (Slurm 26.11.1 `data_parser/v0.0.46`)."""
    nodes_out: list[dict[str, Any]] = []
    for raw in payload.get("nodes") or []:
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue

        gres_total = parse_gres_spec(raw.get("gres"))
        gres_used = parse_gres_spec(raw.get("gres_used"))

        drained_gpus: list[dict[str, Any]] = []
        drained_indices: set[int] = set()
        for dt in raw.get("drained_tres") or []:
            if not isinstance(dt, Mapping):
                continue
            tres_name = str(dt.get("tres_name") or "").replace("\\/", "/")
            if not tres_name.startswith("gres/gpu"):
                continue
            gpu_type = tres_name.split("gres/gpu:", 1)[1] if "gres/gpu:" in tres_name else ""
            idx_list = parse_idx_spec(str(dt.get("index") or ""))
            reason = str(dt.get("reason") or "")
            uuid = str(dt.get("uuid") or "")
            for idx in idx_list:
                drained_indices.add(idx)
                drained_gpus.append(
                    {
                        "index": idx,
                        "tresName": tres_name,
                        "gpuType": gpu_type,
                        "reason": reason,
                        "uuid": uuid,
                    }
                )

        states = [str(s).upper() for s in (raw.get("state") or []) if str(s).strip()]
        node_unavailable = any(s.rstrip("*+~#") in _UNAVAILABLE_NODE_STATES for s in states)

        alloc_indices = set(gres_used["indices"])
        unindexed_alloc = max(0, int(gres_used["total"]) - len(alloc_indices))
        unavailable_count = min(
            gres_total["total"],
            len(alloc_indices | drained_indices) + unindexed_alloc,
        )
        if node_unavailable:
            available_gpus = 0
            available_gpu_types = {k: 0 for k in gres_total["byType"]}
        else:
            available_gpus = max(0, gres_total["total"] - unavailable_count)
            available_gpu_types = _compute_available_gpu_types(
                gres_total["byType"],
                gres_used_str=raw.get("gres_used"),
                allocated_indices=sorted(alloc_indices),
                drained_gpus=drained_gpus,
                available_gpus=available_gpus,
            )

        features = [str(f) for f in (raw.get("features") or []) if str(f).strip()]
        active_features = [str(f) for f in (raw.get("active_features") or []) if str(f).strip()]
        partitions = [str(p) for p in (raw.get("partitions") or []) if str(p).strip()]

        nodes_out.append(
            {
                "name": name,
                "hostname": str(raw.get("hostname") or name),
                "state": states,
                "partitions": partitions,
                "features": features,
                "activeFeatures": active_features,
                "cpus": int(raw.get("cpus") or 0),
                "allocCpus": int(raw.get("alloc_cpus") or 0),
                "idleCpus": int(raw.get("alloc_idle_cpus") or 0),
                "realMemoryMb": int(raw.get("real_memory") or 0),
                "allocMemoryMb": int(raw.get("alloc_memory") or 0),
                "freeMemoryMb": unwrap_slurm_number(raw.get("free_mem")),
                "cpuLoad": raw.get("cpu_load"),
                "gres": str(raw.get("gres") or ""),
                "gresUsed": str(raw.get("gres_used") or ""),
                "gpusTotal": gres_total["total"],
                "gpusAllocated": gres_used["total"],
                "gpuTypes": gres_total["byType"],
                "availableGpuTypes": available_gpu_types,
                "allocatedGpuIndices": sorted(alloc_indices),
                "drainedGpus": drained_gpus,
                "availableGpus": available_gpus,
                "reason": str(raw.get("reason") or ""),
                "version": str(raw.get("version") or ""),
                "bootTime": unwrap_slurm_number(raw.get("boot_time"), zero_is_none=True),
                "lastBusy": unwrap_slurm_number(raw.get("last_busy"), zero_is_none=True),
            }
        )
    return nodes_out


def parse_squeue_json(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse `squeue --json` or `scontrol show job --json` (Slurm 26.11.1 `data_parser/v0.0.46`)."""
    jobs_out: list[dict[str, Any]] = []
    for raw in payload.get("jobs") or []:
        if not isinstance(raw, Mapping):
            continue
        job_id = raw.get("job_id")
        if job_id is None:
            continue
        raw_states = [str(s).upper() for s in (raw.get("job_state") or []) if str(s).strip()]
        canonical_state = map_slurm_state(raw_states)

        req_gpus, req_gpu_type = _parse_tres_gpu_count(raw.get("tres_req_str"))
        alloc_gpus, alloc_gpu_type = _parse_tres_gpu_count(raw.get("tres_alloc_str"))
        if req_gpus == 0 and raw.get("tres_per_node"):
            parsed_tpn = parse_gres_spec(str(raw.get("tres_per_node")).replace("\\/", "/"))
            req_gpus = parsed_tpn["total"]
            if parsed_tpn["byType"]:
                req_gpu_type = next(iter(parsed_tpn["byType"].keys()))

        nodes_raw = str(raw.get("nodes") or "")
        node_list = expand_slurm_hostlist(nodes_raw)
        raw_gres_detail = [str(gd) for gd in (raw.get("gres_detail") or [])]

        alloc_by_node: dict[str, list[int]] = {}
        alloc_gpu_indices: list[int] = []
        if node_list and raw_gres_detail:
            if len(node_list) == 1:
                merged_idxs: set[int] = set()
                for gd in raw_gres_detail:
                    merged_idxs.update(parse_gres_spec(gd)["indices"])
                alloc_by_node[node_list[0]] = sorted(merged_idxs)
                alloc_gpu_indices = sorted(merged_idxs)
            else:
                for nname, gd in zip(node_list, raw_gres_detail):
                    idxs = sorted(set(parse_gres_spec(gd)["indices"]))
                    alloc_by_node[nname] = idxs
                    alloc_gpu_indices.extend(idxs)
                alloc_gpu_indices = sorted(set(alloc_gpu_indices))
        else:
            for gd in raw_gres_detail:
                alloc_gpu_indices.extend(parse_gres_spec(gd)["indices"])
            alloc_gpu_indices = sorted(set(alloc_gpu_indices))

        exit_rc = None
        exit_obj = raw.get("exit_code")
        if isinstance(exit_obj, Mapping):
            exit_rc = unwrap_slurm_number(exit_obj.get("return_code"))

        features_str = str(raw.get("features") or "").strip()
        features_list = [tok.lstrip("!") for tok in re.split(r"[&|,]", features_str) if tok.strip()] if features_str else []
        comment_str = str(raw.get("comment") or "")
        extra_str = str(raw.get("extra") or "")
        parsed_report = _parse_job_report_payload(comment_str, extra_str)

        jobs_out.append(
            {
                "jobId": str(job_id),
                "name": str(raw.get("name") or ""),
                "user": str(raw.get("user_name") or raw.get("user") or ""),
                "account": str(raw.get("account") or ""),
                "partition": str(raw.get("partition") or ""),
                "qos": str(raw.get("qos") or ""),
                "state": canonical_state,
                "slurmStates": raw_states,
                "stateReason": str(raw.get("state_reason") or ""),
                "stateDescription": str(raw.get("state_description") or ""),
                "nodes": nodes_raw,
                "nodeList": node_list,
                "requiredNodes": str(raw.get("required_nodes") or ""),
                "excludedNodes": str(raw.get("excluded_nodes") or ""),
                "batchHost": str(raw.get("batch_host") or ""),
                "features": features_str,
                "featureList": features_list,
                "cpus": unwrap_slurm_number(raw.get("cpus")) or unwrap_slurm_number(raw.get("cpus_per_task")) or 0,
                "memoryMb": unwrap_slurm_number(raw.get("memory_per_node")),
                "timeLimitMin": unwrap_slurm_number(raw.get("time_limit"), zero_is_none=True),
                "gpuCount": alloc_gpus or req_gpus,
                "gpuType": alloc_gpu_type or req_gpu_type,
                "allocatedGpuIndices": alloc_gpu_indices,
                "allocatedGpuIndicesByNode": alloc_by_node,
                "submitTime": unwrap_slurm_number(raw.get("submit_time"), zero_is_none=True),
                "eligibleTime": unwrap_slurm_number(raw.get("eligible_time"), zero_is_none=True),
                "startTime": unwrap_slurm_number(raw.get("start_time"), zero_is_none=True),
                "endTime": unwrap_slurm_number(raw.get("end_time"), zero_is_none=True),
                "command": str(raw.get("command") or ""),
                "submitLine": str(raw.get("submit_line") or ""),
                "workdir": str(raw.get("current_working_directory") or "").replace("\\/", "/"),
                "stdout": str(raw.get("stdout_expanded") or raw.get("standard_output") or "").replace("\\/", "/"),
                "stderr": str(raw.get("stderr_expanded") or raw.get("standard_error") or "").replace("\\/", "/"),
                "comment": comment_str,
                "extra": extra_str,
                "report": parsed_report,
                "exitCode": exit_rc,
            }
        )
    return jobs_out


def parse_sacct_json(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse `sacct --json` (Slurm 26.11.1 `data_parser/v0.0.46`, handling `NO_VAL=4294967294`)."""
    jobs_out: list[dict[str, Any]] = []
    for raw in payload.get("jobs") or []:
        if not isinstance(raw, Mapping):
            continue
        job_id = raw.get("job_id")
        if job_id is None:
            continue

        state_obj = raw.get("state") if isinstance(raw.get("state"), Mapping) else {}
        raw_states = [str(s).upper() for s in (state_obj.get("current") or []) if str(s).strip()]
        canonical_state = map_slurm_state(raw_states)
        state_reason = str(state_obj.get("reason") or "")
        if state_reason == "None":
            state_reason = ""

        time_obj = raw.get("time") if isinstance(raw.get("time"), Mapping) else {}
        req_obj = raw.get("required") if isinstance(raw.get("required"), Mapping) else {}
        tres_obj = raw.get("tres") if isinstance(raw.get("tres"), Mapping) else {}

        gpu_count = 0
        gpu_type: str | None = None
        for bucket_key in ("allocated", "requested"):
            for item in tres_obj.get(bucket_key) or []:
                if not isinstance(item, Mapping):
                    continue
                if item.get("type") == "gres" and str(item.get("name") or "").startswith("gpu"):
                    cnt = int(item.get("count") or 0)
                    if cnt > gpu_count:
                        gpu_count = cnt
                    name_part = str(item.get("name") or "")
                    if ":" in name_part:
                        gpu_type = name_part.split(":", 1)[1]

        nodes_str = str(raw.get("nodes") or "")
        if nodes_str.strip().lower() == "none assigned":
            nodes_str = ""

        exit_rc = None
        exit_obj = raw.get("exit_code")
        if isinstance(exit_obj, Mapping):
            exit_rc = unwrap_slurm_number(exit_obj.get("return_code"))

        raw_comment = raw.get("comment")
        extra_str = str(raw.get("extra") or "")
        parsed_report = _parse_job_report_payload(raw_comment, extra_str)

        jobs_out.append(
            {
                "jobId": str(job_id),
                "name": str(raw.get("name") or ""),
                "user": str(raw.get("user") or ""),
                "account": str(raw.get("account") or ""),
                "partition": str(raw.get("partition") or ""),
                "qos": str(raw.get("qos") or ""),
                "state": canonical_state,
                "slurmStates": raw_states,
                "stateReason": state_reason,
                "nodes": nodes_str,
                "nodeList": expand_slurm_hostlist(nodes_str),
                "features": str(raw.get("constraints") or ""),
                "cpus": int(req_obj.get("CPUs") or 0),
                "memoryMb": unwrap_slurm_number(req_obj.get("memory_per_node")),
                "timeLimitMin": unwrap_slurm_number(time_obj.get("limit"), zero_is_none=True),
                "gpuCount": gpu_count,
                "gpuType": gpu_type,
                "submitTime": unwrap_slurm_number(time_obj.get("submission"), zero_is_none=True),
                "eligibleTime": unwrap_slurm_number(time_obj.get("eligible"), zero_is_none=True),
                "startTime": unwrap_slurm_number(time_obj.get("start"), zero_is_none=True),
                "endTime": unwrap_slurm_number(time_obj.get("end"), zero_is_none=True),
                "elapsedSec": int(unwrap_slurm_number(time_obj.get("elapsed")) or 0),
                "submitLine": str(raw.get("submit_line") or ""),
                "workdir": str(raw.get("working_directory") or "").replace("\\/", "/"),
                "comment": raw_comment if isinstance(raw_comment, dict) else str(raw_comment or ""),
                "extra": extra_str,
                "report": parsed_report,
                "exitCode": exit_rc,
            }
        )
    return jobs_out


def build_constraint_expr(
    features: Sequence[str],
    exclude_features: Sequence[str],
    *,
    enforce_nvlink: bool = False,
) -> str:
    """Build a Slurm `--constraint` expression like `bf16&fp8&nvlink&!v100&!rtx2080ti`."""
    pos = list(features)
    if enforce_nvlink and "nvlink" not in pos:
        pos.append("nvlink")
    neg = [f"!{f}" for f in exclude_features]
    parts = [*pos, *neg]
    return "&".join(parts)


def _time_limit_to_sleep_seconds(time_limit: str | None) -> int:
    if not time_limit:
        return 4 * 3600
    text = str(time_limit).strip()
    if text.isdigit():
        return max(60, int(text) * 60)
    days = 0
    if "-" in text:
        d_part, text = text.split("-", 1)
        days = int(d_part)
    parts = [int(p) for p in text.split(":")]
    if len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    elif len(parts) == 3:
        h, m, s = parts
    else:
        return 4 * 3600
    return max(60, days * 86400 + h * 3600 + m * 60 + s)


def build_sbatch_argv(spec: SubmitJobSpec) -> list[str]:
    """Build a strict, injection-safe `sbatch` argv list (`shell=False`)."""
    spec.validate()
    argv = ["sbatch", "--parsable", f"--job-name={spec.name}"]
    if spec.partition:
        argv.append(f"--partition={spec.partition}")
    if spec.nodelist:
        argv.append(f"--nodelist={','.join(spec.nodelist)}")
    if spec.exclude_nodes:
        argv.append(f"--exclude={','.join(spec.exclude_nodes)}")
    if spec.gpu_count > 0:
        if spec.gpu_type:
            argv.append(f"--gres=gpu:{spec.gpu_type}:{spec.gpu_count}")
        else:
            argv.append(f"--gres=gpu:{spec.gpu_count}")
    constraint = build_constraint_expr(
        spec.features,
        spec.exclude_features,
        enforce_nvlink=spec.enforce_nvlink,
    )
    if constraint:
        argv.append(f"--constraint={constraint}")
    argv.append(f"--cpus-per-task={spec.cpus}")
    argv.append(f"--mem={spec.mem_mb}M")
    if spec.time_limit:
        argv.append(f"--time={spec.time_limit}")
    if spec.workdir:
        argv.append(f"--chdir={spec.workdir}")
    if spec.signal_before_end:
        argv.append(f"--signal={spec.signal_before_end}")
    if spec.extra_env:
        exports = ",".join(f"{k}={v}" for k, v in spec.extra_env.items())
        argv.append(f"--export=ALL,{exports}")
    argv.append(f"--comment=rexp:{spec.job_kind}")

    if spec.job_kind == "interactive":
        sleep_sec = _time_limit_to_sleep_seconds(spec.time_limit)
        wrap_cmd = spec.command or f"sleep {sleep_sec}"
    else:
        wrap_cmd = spec.command
    argv.append(f"--wrap={wrap_cmd}")
    return argv


def build_drain_gpu_argv(node: str, gpu_index: int, reason: str) -> list[str]:
    """Build Slurm 26.11 single-GPU Drain command argv (`shell=False`)."""
    clean_node = validate_slurm_ident(node, label="node")
    clean_idx = validate_gpu_index(gpu_index)
    clean_reason = validate_reason(reason)
    return [
        "scontrol",
        "update",
        "TresName=gres/gpu",
        f"NodeName={clean_node}",
        f"Index={clean_idx}",
        "Action=Drain",
        f"Reason={clean_reason}",
    ]


def build_resume_gpu_argv(node: str, gpu_index: int) -> list[str]:
    """Build Slurm 26.11 single-GPU Resume command argv (`shell=False`)."""
    clean_node = validate_slurm_ident(node, label="node")
    clean_idx = validate_gpu_index(gpu_index)
    return [
        "scontrol",
        "update",
        "TresName=gres/gpu",
        f"NodeName={clean_node}",
        f"Index={clean_idx}",
        "Action=Resume",
    ]


def build_interactive_session_info(
    job_id: str,
    *,
    node: str | None = None,
    workdir: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    target_node = node or "<allocated-node>"
    target_dir = workdir or "/home"
    ssh_target = f"{user}@{target_node}" if user else target_node
    return {
        "jobId": str(job_id),
        "node": node,
        "workdir": target_dir,
        "sshCommand": f"ssh {ssh_target}",
        "srunAttachCommand": f"srun --jobid={job_id} --pty bash -l",
        "vscodeUri": f"vscode://vscode-remote/ssh-remote+{ssh_target}{target_dir}",
    }


class SlurmSchedulerPlugin:
    """Real Slurm 26.11.1 (`data_parser/v0.0.46`) scheduler plugin."""

    id = "slurm"
    name = "Slurm 26.11 Scheduler"
    version = "0.2.0"
    description = "对接 Slurm 26.11.1（支持机器/卡型/精度能力筛选、节点排除、单卡 Drain/Resume 与交互开卡）。"

    def __init__(self, *, timeout_s: float = 15.0, runner: Any = None) -> None:
        self.timeout_s = max(1.0, float(timeout_s))
        self._runner = runner
        self.last_history_warning: str | None = None

    def _run(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        if callable(self._runner):
            return self._runner(argv)
        return subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_s,
            shell=False,
        )

    def is_available(self) -> bool:
        if callable(self._runner):
            return True
        return bool(shutil.which("scontrol") and shutil.which("squeue"))

    def status(self) -> dict[str, Any]:
        if not self.is_available():
            return {
                "available": False,
                "backend": self.id,
                "reason": "Slurm CLI (scontrol/squeue) is not installed on this host",
            }
        try:
            res = self._run(["scontrol", "show", "node", "--json"])
            if res.returncode != 0:
                return {
                    "available": False,
                    "backend": self.id,
                    "reason": (res.stderr or res.stdout or f"scontrol exited {res.returncode}").strip(),
                }
            data = json.loads(res.stdout or "{}")
            meta = data.get("meta") if isinstance(data.get("meta"), Mapping) else {}
            slurm_meta = meta.get("slurm") if isinstance(meta.get("slurm"), Mapping) else {}
            plugin_meta = meta.get("plugin") if isinstance(meta.get("plugin"), Mapping) else {}
            return {
                "available": True,
                "backend": self.id,
                "release": slurm_meta.get("release", ""),
                "cluster": slurm_meta.get("cluster", ""),
                "dataParser": plugin_meta.get("data_parser", ""),
                "nodeCount": len(data.get("nodes") or []),
            }
        except Exception as exc:
            return {"available": False, "backend": self.id, "reason": str(exc)}

    def list_nodes(self) -> list[dict[str, Any]]:
        if not self.is_available():
            return []
        res = self._run(["scontrol", "show", "node", "--json"])
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scontrol exited {res.returncode}").strip())
        return parse_scontrol_nodes_json(json.loads(res.stdout or "{}"))

    def list_jobs(self) -> list[dict[str, Any]]:
        if not self.is_available():
            return []
        res = self._run(["squeue", "--json"])
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"squeue exited {res.returncode}").strip())
        return parse_squeue_json(json.loads(res.stdout or "{}"))

    def job_history(self, limit: int = 50) -> list[dict[str, Any]]:
        self.last_history_warning = None
        if not self.is_available():
            self.last_history_warning = "Slurm CLI is not available"
            return []
        if not callable(self._runner) and not shutil.which("sacct"):
            self.last_history_warning = "sacct command is not installed"
            return []
        try:
            res = self._run(["sacct", "--json"])
            if res.returncode != 0:
                self.last_history_warning = (res.stderr or res.stdout or f"sacct exited {res.returncode}").strip()
                return []
            jobs = parse_sacct_json(json.loads(res.stdout or "{}"))
        except Exception as exc:
            self.last_history_warning = str(exc)
            return []
        jobs.sort(key=lambda j: j.get("submitTime") or 0, reverse=True)
        return jobs[: max(1, int(limit))]

    def submit_job(self, spec: SubmitJobSpec) -> dict[str, Any]:
        argv = build_sbatch_argv(spec)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (sbatch) is not available on this host")
        res = self._run(argv)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"sbatch exited {res.returncode}").strip())
        raw_out = (res.stdout or "").strip().splitlines()[-1] if (res.stdout or "").strip() else ""
        job_id = raw_out.split(";")[0].strip()
        validate_job_id(job_id)
        details: dict[str, Any] = {
            "argv": argv,
            "spec": spec.to_dict(),
        }
        if spec.job_kind == "interactive":
            details["interactive"] = build_interactive_session_info(
                job_id,
                node=spec.nodelist[0] if len(spec.nodelist) == 1 else None,
                workdir=spec.workdir,
                user=spec.user,
            )
        return ok_envelope(
            job_id=job_id,
            state="queued",
            message=f"Submitted Slurm {spec.job_kind} job {job_id}",
            next_action=f"GET /api/plugins/jobs/list",
            details=details,
        )

    def create_interactive(self, spec: SubmitJobSpec) -> dict[str, Any]:
        spec.job_kind = "interactive"
        return self.submit_job(spec)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        clean_id = validate_job_id(job_id)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (scancel) is not available on this host")
        argv = ["scancel", clean_id]
        res = self._run(argv)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scancel exited {res.returncode}").strip())
        return ok_envelope(
            job_id=clean_id,
            state="cancelling",
            message=f"Cancelled Slurm job {clean_id}",
            details={"argv": argv},
        )

    def drain_gpu(self, node: str, gpu_index: int, reason: str) -> dict[str, Any]:
        argv = build_drain_gpu_argv(node, gpu_index, reason)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (scontrol) is not available on this host")
        res = self._run(argv)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scontrol drain exited {res.returncode}").strip())
        return ok_envelope(
            message=f"Drained GPU {gpu_index} on {node}",
            details={"node": node, "gpuIndex": gpu_index, "reason": reason, "argv": argv},
        )

    def resume_gpu(self, node: str, gpu_index: int) -> dict[str, Any]:
        argv = build_resume_gpu_argv(node, gpu_index)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (scontrol) is not available on this host")
        res = self._run(argv)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scontrol resume exited {res.returncode}").strip())
        return ok_envelope(
            message=f"Resumed GPU {gpu_index} on {node}",
            details={"node": node, "gpuIndex": gpu_index, "argv": argv},
        )


class MockSlurmSchedulerPlugin:
    """In-memory Slurm 26.11 simulator for CI, offline UI development, and testing."""

    id = "slurm"
    name = "Mock Slurm 26.11 Scheduler"
    version = "0.2.0"
    description = "内存级 Slurm 26.11 模拟器（支持选卡、精度约束、单卡 Drain/Resume、历史作业与交互开卡）。"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._next_job_id = 105
        self.last_history_warning: str | None = None
        now = int(time.time())
        self._nodes: dict[str, dict[str, Any]] = {
            "node-flagship": {
                "name": "node-flagship",
                "hostname": "flagship-a",
                "state": ["MIXED"],
                "partitions": ["zone-a"],
                "features": ["fp16", "bf16", "fp8", "fp4", "vram32g", "rtx5090", "rtx4090", "zone-a"],
                "activeFeatures": ["fp16", "bf16", "fp8", "fp4", "vram32g", "rtx5090", "rtx4090", "zone-a"],
                "cpus": 64,
                "allocCpus": 16,
                "idleCpus": 48,
                "realMemoryMb": 512000,
                "allocMemoryMb": 96000,
                "freeMemoryMb": 410000,
                "cpuLoad": 240,
                "gres": "gpu:rtx4090:2(S:0),gpu:rtx5090:2(S:1)",
                "gresUsed": "gpu:rtx4090:1(IDX:0),gpu:rtx5090:1(IDX:2)",
                "gpusTotal": 4,
                "gpusAllocated": 2,
                "gpuTypes": {"rtx4090": 2, "rtx5090": 2},
                "availableGpuTypes": {"rtx4090": 1, "rtx5090": 1},
                "allocatedGpuIndices": [0, 2],
                "drainedGpus": [],
                "availableGpus": 2,
                "reason": "",
                "version": "26.11.1",
            },
            "node-main": {
                "name": "node-main",
                "hostname": "main-3090x8",
                "state": ["MIXED", "DEGRADED"],
                "partitions": ["zone-a"],
                "features": ["fp16", "bf16", "nvlink", "vram24g", "rtx3090", "zone-a"],
                "activeFeatures": ["fp16", "bf16", "nvlink", "vram24g", "rtx3090", "zone-a"],
                "cpus": 128,
                "allocCpus": 32,
                "idleCpus": 96,
                "realMemoryMb": 512000,
                "allocMemoryMb": 128000,
                "freeMemoryMb": 380000,
                "cpuLoad": 410,
                "gres": "gpu:rtx3090:8(S:0-1)",
                "gresUsed": "gpu:rtx3090:4(IDX:0-3)",
                "gpusTotal": 8,
                "gpusAllocated": 4,
                "gpuTypes": {"rtx3090": 8},
                "availableGpuTypes": {"rtx3090": 3},
                "allocatedGpuIndices": [0, 1, 2, 3],
                "drainedGpus": [
                    {
                        "index": 5,
                        "tresName": "gres/gpu:rtx3090",
                        "gpuType": "rtx3090",
                        "reason": "external_process:alice_pid18204",
                        "uuid": "",
                    }
                ],
                "availableGpus": 3,
                "reason": "",
                "version": "26.11.1",
            },
            "node-kss": {
                "name": "node-kss",
                "hostname": "kss-4080s",
                "state": ["IDLE", "DEGRADED"],
                "partitions": ["zone-a"],
                "features": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
                "activeFeatures": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
                "cpus": 32,
                "allocCpus": 0,
                "idleCpus": 32,
                "realMemoryMb": 480000,
                "allocMemoryMb": 0,
                "freeMemoryMb": 201084,
                "cpuLoad": 138,
                "gres": "gpu:rtx4080s:1(S:0)",
                "gresUsed": "gpu:rtx4080s:0(IDX:N/A)",
                "gpusTotal": 1,
                "gpusAllocated": 0,
                "gpuTypes": {"rtx4080s": 1},
                "availableGpuTypes": {"rtx4080s": 0},
                "allocatedGpuIndices": [],
                "drainedGpus": [
                    {
                        "index": 0,
                        "tresName": "gres/gpu:rtx4080s",
                        "gpuType": "rtx4080s",
                        "reason": "external_process:researcher_pid13138",
                        "uuid": "",
                    }
                ],
                "availableGpus": 0,
                "reason": "",
                "version": "26.11.1",
            },
            "node-win-b": {
                "name": "node-win-b",
                "hostname": "win11-ws",
                "state": ["IDLE"],
                "partitions": ["zone-b"],
                "features": ["fp16", "bf16", "vram24g", "rtx3090", "zone-b"],
                "activeFeatures": ["fp16", "bf16", "vram24g", "rtx3090", "zone-b"],
                "cpus": 24,
                "allocCpus": 0,
                "idleCpus": 24,
                "realMemoryMb": 65536,
                "allocMemoryMb": 0,
                "freeMemoryMb": 49152,
                "cpuLoad": 18,
                "gres": "gpu:rtx3090:1(S:0)",
                "gresUsed": "gpu:rtx3090:0(IDX:N/A)",
                "gpusTotal": 1,
                "gpusAllocated": 0,
                "gpuTypes": {"rtx3090": 1},
                "availableGpuTypes": {"rtx3090": 1},
                "allocatedGpuIndices": [],
                "drainedGpus": [],
                "availableGpus": 1,
                "reason": "",
                "version": "26.11.1",
            },
        }
        self._jobs: dict[str, dict[str, Any]] = {
            "101": {
                "jobId": "101",
                "name": "qwen3-sft-bf16",
                "user": "alice",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "running",
                "slurmStates": ["RUNNING"],
                "stateReason": "",
                "stateDescription": "",
                "nodes": "node-main",
                "requiredNodes": "node-main",
                "excludedNodes": "",
                "batchHost": "node-main",
                "features": "bf16&nvlink",
                "featureList": ["bf16", "nvlink"],
                "cpus": 16,
                "memoryMb": 65536,
                "timeLimitMin": 720,
                "gpuCount": 4,
                "gpuType": "rtx3090",
                "allocatedGpuIndices": [0, 1, 2, 3],
                "submitTime": now - 3600,
                "eligibleTime": now - 3600,
                "startTime": now - 3590,
                "endTime": None,
                "command": "torchrun --nproc_per_node=4 train.py",
                "submitLine": "sbatch --partition=zone-a --gres=gpu:rtx3090:4 --constraint=bf16&nvlink",
                "workdir": "/srv/rexp/projects/qwen3",
                "stdout": "/srv/rexp/runs/qwen3/slurm-101.out",
                "stderr": "",
                "exitCode": None,
            },
            "102": {
                "jobId": "102",
                "name": "fp8-eval-5090",
                "user": "bob",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "running",
                "slurmStates": ["RUNNING"],
                "stateReason": "",
                "stateDescription": "",
                "nodes": "node-flagship",
                "requiredNodes": "",
                "excludedNodes": "",
                "batchHost": "node-flagship",
                "features": "bf16&fp8",
                "featureList": ["bf16", "fp8"],
                "cpus": 8,
                "memoryMb": 32768,
                "timeLimitMin": 180,
                "gpuCount": 1,
                "gpuType": "rtx5090",
                "allocatedGpuIndices": [2],
                "submitTime": now - 2400,
                "eligibleTime": now - 2400,
                "startTime": now - 2395,
                "endTime": None,
                "command": "python eval_fp8.py",
                "submitLine": "sbatch --partition=zone-a --gres=gpu:rtx5090:1 --constraint=bf16&fp8",
                "workdir": "/srv/rexp/projects/fp8-eval",
                "stdout": "/srv/rexp/runs/fp8/slurm-102.out",
                "stderr": "",
                "exitCode": None,
            },
            "104": {
                "jobId": "104",
                "name": "sft-eval-4090",
                "user": "bob",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "running",
                "slurmStates": ["RUNNING"],
                "stateReason": "",
                "stateDescription": "",
                "nodes": "node-flagship",
                "requiredNodes": "",
                "excludedNodes": "",
                "batchHost": "node-flagship",
                "features": "bf16&fp8",
                "featureList": ["bf16", "fp8"],
                "cpus": 8,
                "memoryMb": 32768,
                "timeLimitMin": 180,
                "gpuCount": 1,
                "gpuType": "rtx4090",
                "allocatedGpuIndices": [0],
                "submitTime": now - 2400,
                "eligibleTime": now - 2400,
                "startTime": now - 2395,
                "endTime": None,
                "command": "python eval_4090.py",
                "submitLine": "sbatch --partition=zone-a --gres=gpu:rtx4090:1 --constraint=bf16&fp8",
                "workdir": "/srv/rexp/projects/sft-eval",
                "stdout": "/srv/rexp/runs/sft/slurm-104.out",
                "stderr": "",
                "exitCode": None,
            },
            "103": {
                "jobId": "103",
                "name": "waiting-4080s",
                "user": "carol",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "queued",
                "slurmStates": ["PENDING"],
                "stateReason": "Resources",
                "stateDescription": "Waiting for GPU on node-kss (currently drained)",
                "nodes": "",
                "requiredNodes": "node-kss",
                "excludedNodes": "",
                "batchHost": "",
                "features": "bf16",
                "featureList": ["bf16"],
                "cpus": 4,
                "memoryMb": 8192,
                "timeLimitMin": 60,
                "gpuCount": 1,
                "gpuType": "rtx4080s",
                "allocatedGpuIndices": [],
                "submitTime": now - 300,
                "eligibleTime": now - 300,
                "startTime": None,
                "endTime": None,
                "command": "python bench.py",
                "submitLine": "sbatch --partition=zone-a --nodelist=node-kss --gres=gpu:rtx4080s:1 --constraint=bf16",
                "workdir": "/srv/rexp/projects/bench",
                "stdout": "",
                "stderr": "",
                "exitCode": None,
            },
        }
        self._history: list[dict[str, Any]] = [
            {
                "jobId": "100",
                "name": "smoke-bf16",
                "user": "alice",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "completed",
                "slurmStates": ["COMPLETED"],
                "stateReason": "",
                "nodes": "node-kss",
                "features": "bf16",
                "cpus": 2,
                "memoryMb": 512,
                "timeLimitMin": 10,
                "gpuCount": 0,
                "gpuType": None,
                "submitTime": now - 7200,
                "eligibleTime": now - 7200,
                "startTime": now - 7198,
                "endTime": now - 7190,
                "elapsedSec": 8,
                "submitLine": "srun --partition=zone-a --constraint=bf16 --cpus-per-task=2 --mem=512M",
                "workdir": "/srv/rexp/projects/smoke",
                "exitCode": 0,
            }
        ]

    def is_available(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": True,
                "backend": "slurm-mock",
                "release": "26.11.1-mock",
                "cluster": "rexp-lab-mock",
                "dataParser": "data_parser/v0.0.46",
                "nodeCount": len(self._nodes),
                "activeJobs": len(self._jobs),
            }

    def list_nodes(self) -> list[dict[str, Any]]:
        with self._lock:
            return [json.loads(json.dumps(n)) for n in self._nodes.values()]

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [json.loads(json.dumps(j)) for j in self._jobs.values()]

    def job_history(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [json.loads(json.dumps(j)) for j in self._history[: max(1, int(limit))]]

    def _match_candidate_node(self, spec: SubmitJobSpec) -> str | None:
        required_features = set(spec.features)
        if spec.enforce_nvlink:
            required_features.add("nvlink")
        excluded_features = set(spec.exclude_features)

        for name, node in self._nodes.items():
            if spec.partition and spec.partition not in node["partitions"]:
                continue
            if spec.nodelist and name not in spec.nodelist:
                continue
            if name in spec.exclude_nodes:
                continue
            n_feats = set(node["features"])
            if not required_features.issubset(n_feats):
                continue
            if excluded_features & n_feats:
                continue
            if spec.gpu_count > 0:
                if spec.gpu_type:
                    if spec.gpu_type not in node["gpuTypes"]:
                        continue
                    avail_for_type = int((node.get("availableGpuTypes") or {}).get(spec.gpu_type, 0))
                    if avail_for_type < spec.gpu_count:
                        continue
                elif node["availableGpus"] < spec.gpu_count:
                    continue
            return name
        return None

    def submit_job(self, spec: SubmitJobSpec) -> dict[str, Any]:
        argv = build_sbatch_argv(spec)
        with self._lock:
            job_id = str(self._next_job_id)
            self._next_job_id += 1
            now = int(time.time())
            matched_node = self._match_candidate_node(spec)
            state = "running" if matched_node else "queued"
            slurm_states = ["RUNNING"] if matched_node else ["PENDING"]
            constraint = build_constraint_expr(
                spec.features,
                spec.exclude_features,
                enforce_nvlink=spec.enforce_nvlink,
            )
            record = {
                "jobId": job_id,
                "name": spec.name,
                "user": spec.user or "local-admin",
                "account": "lab",
                "partition": spec.partition or "zone-a",
                "qos": "normal",
                "state": state,
                "slurmStates": slurm_states,
                "stateReason": "" if matched_node else "Resources",
                "stateDescription": "",
                "nodes": matched_node or "",
                "requiredNodes": ",".join(spec.nodelist),
                "excludedNodes": ",".join(spec.exclude_nodes),
                "batchHost": matched_node or "",
                "features": constraint,
                "featureList": list(spec.features),
                "cpus": spec.cpus,
                "memoryMb": spec.mem_mb,
                "timeLimitMin": _time_limit_to_sleep_seconds(spec.time_limit) // 60 if spec.time_limit else 240,
                "gpuCount": spec.gpu_count,
                "gpuType": spec.gpu_type,
                "allocatedGpuIndices": [],
                "submitTime": now,
                "eligibleTime": now,
                "startTime": now if matched_node else None,
                "endTime": None,
                "command": spec.command or "sleep 14400",
                "submitLine": " ".join(argv),
                "workdir": spec.workdir or "/home",
                "stdout": "",
                "stderr": "",
                "exitCode": None,
            }
            self._jobs[job_id] = record
            details: dict[str, Any] = {"argv": argv, "spec": spec.to_dict(), "assignedNode": matched_node}
            if spec.job_kind == "interactive":
                details["interactive"] = build_interactive_session_info(
                    job_id,
                    node=matched_node or (spec.nodelist[0] if spec.nodelist else None),
                    workdir=spec.workdir,
                    user=spec.user,
                )
            return ok_envelope(
                job_id=job_id,
                state=state,
                message=f"Submitted mock Slurm {spec.job_kind} job {job_id}",
                next_action="GET /api/plugins/jobs/list",
                details=details,
            )

    def create_interactive(self, spec: SubmitJobSpec) -> dict[str, Any]:
        spec.job_kind = "interactive"
        return self.submit_job(spec)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        clean_id = validate_job_id(job_id)
        with self._lock:
            job = self._jobs.pop(clean_id, None)
            if job is None:
                raise KeyError(f"Job not found: {clean_id}")
            job["state"] = "cancelled"
            job["slurmStates"] = ["CANCELLED"]
            job["endTime"] = int(time.time())
            self._history.insert(0, job)
            return ok_envelope(
                job_id=clean_id,
                state="cancelled",
                message=f"Cancelled mock Slurm job {clean_id}",
            )

    def drain_gpu(self, node: str, gpu_index: int, reason: str) -> dict[str, Any]:
        argv = build_drain_gpu_argv(node, gpu_index, reason)
        with self._lock:
            n = self._nodes.get(node)
            if n is None:
                raise KeyError(f"Slurm node not found: {node}")
            gpus_total = int(n.get("gpusTotal") or 0)
            if not (0 <= gpu_index < gpus_total):
                raise ValueError(f"GPU index {gpu_index} out of range for {node} (gpusTotal={gpus_total})")
            drained = [d for d in n["drainedGpus"] if int(d["index"]) != gpu_index]
            gpu_type = _gpu_type_for_index(n["gpuTypes"], gpu_index)
            drained.append(
                {
                    "index": gpu_index,
                    "tresName": f"gres/gpu:{gpu_type}",
                    "gpuType": gpu_type,
                    "reason": reason,
                    "uuid": "",
                }
            )
            n["drainedGpus"] = drained
            if "DEGRADED" not in n["state"]:
                n["state"].append("DEGRADED")
            unavail = len(set(n["allocatedGpuIndices"]) | {int(d["index"]) for d in drained})
            n["availableGpus"] = max(0, n["gpusTotal"] - unavail)
            n["availableGpuTypes"] = _compute_available_gpu_types(
                n["gpuTypes"],
                gres_used_str=n.get("gresUsed"),
                allocated_indices=n.get("allocatedGpuIndices") or [],
                drained_gpus=drained,
                available_gpus=n["availableGpus"],
            )
            return ok_envelope(
                message=f"Drained GPU {gpu_index} on {node}",
                details={"node": node, "gpuIndex": gpu_index, "reason": reason, "argv": argv},
            )

    def resume_gpu(self, node: str, gpu_index: int) -> dict[str, Any]:
        argv = build_resume_gpu_argv(node, gpu_index)
        with self._lock:
            n = self._nodes.get(node)
            if n is None:
                raise KeyError(f"Slurm node not found: {node}")
            gpus_total = int(n.get("gpusTotal") or 0)
            if not (0 <= gpu_index < gpus_total):
                raise ValueError(f"GPU index {gpu_index} out of range for {node} (gpusTotal={gpus_total})")
            n["drainedGpus"] = [d for d in n["drainedGpus"] if int(d["index"]) != gpu_index]
            if not n["drainedGpus"] and "DEGRADED" in n["state"]:
                n["state"].remove("DEGRADED")
            unavail = len(set(n["allocatedGpuIndices"]) | {int(d["index"]) for d in n["drainedGpus"]})
            n["availableGpus"] = max(0, n["gpusTotal"] - unavail)
            n["availableGpuTypes"] = _compute_available_gpu_types(
                n["gpuTypes"],
                gres_used_str=n.get("gresUsed"),
                allocated_indices=n.get("allocatedGpuIndices") or [],
                drained_gpus=n["drainedGpus"],
                available_gpus=n["availableGpus"],
            )
            return ok_envelope(
                message=f"Resumed GPU {gpu_index} on {node}",
                details={"node": node, "gpuIndex": gpu_index, "argv": argv},
            )
