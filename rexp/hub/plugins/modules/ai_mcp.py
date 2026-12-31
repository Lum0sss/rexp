"""Module 6: Native Streamable HTTP MCP (`2025-03-26` / `2025-06-18`), Dynamic `SKILL.md`, and AI Client Config.

Implements:
- `POST /mcp`, `GET /mcp` (405), `DELETE /mcp` (204) using pure Python stdlib JSON-RPC 2.0
  (and shared `execute_mcp_tool` helper reused by the FastAPI + official `FastMCP` ASGI server)
- 32 unified in-process MCP tools (including `slurm_stage_files`, `slurm_job_logs`, `slurm_wait_jobs`, `slurm_update_job`, `slurm_reserve_node`, `preemption_*`, `zone_storage_*`, `scnet_*`, and `cloud_slurm_*`) with strict
  viewer/writer/admin role boundaries, MCP tool annotations, own-PENDING direct cancellation, and mandatory `confirm=true` on destructive cancellations and cloud detachment
- `GET /api/ai/skill` dynamically rendered from live `slurm_capabilities` and `zone_storage` (zero private IPs)
- `GET /api/ai/config` with hardened Host / X-Forwarded-Proto validation & shell-quoted snippets
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import inspect
import ipaddress
import json
import math
import re
import shlex
import threading
import time
from typing import Any, Mapping, Optional, Union
from urllib.parse import quote
import uuid

try:
    from pydantic import StrictBool, StrictFloat, StrictInt, StrictStr
except ImportError:  # pragma: no cover - defensive fallback when pydantic is unavailable
    StrictBool = bool  # type: ignore[misc, assignment]
    StrictInt = int  # type: ignore[misc, assignment]
    StrictFloat = float  # type: ignore[misc, assignment]
    StrictStr = str  # type: ignore[misc, assignment]

_StrictNumber = Union[StrictInt, StrictFloat]

from rexp.hub.kernel.contracts import err_envelope, validate_gpu_index, validate_job_id, validate_slurm_ident
from rexp.hub.kernel.host import HttpResponse, RouteError
from rexp.version import __version__

MCP_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_MCP_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
MCP_SERVER_NAME = "rexp-lab-hub"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

_MAX_SESSIONS = 1024
_SESSION_TTL_S = 3600.0
_MAX_BATCH_SIZE = 64
_ALLOWED_CLOUD_PROVIDERS = ("autodl", "scnet", "mornai", "colab")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _reject_non_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON number not allowed: {token}")
    return val


def _contains_non_finite_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_contains_non_finite_float(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_non_finite_float(v) for v in obj)
    return False


_SAFE_NODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_IPV6_HOST_RE = re.compile(r"^\[([0-9A-Fa-f:]+)\](?::(\d{1,5}))?$")
_HOSTNAME_HOST_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?|[A-Za-z0-9])(?::(\d{1,5}))?$")
_RFC1918_IP_RE = re.compile(
    r"(?<![0-9.])(?:"
    r"10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}|"
    r"192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r")(?![0-9.])"
)


MCP_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    # ---- Read-only tools (viewer+) ----
    {
        "name": "monitor_snapshot",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "获取全网 GPU/CPU/Slurm 实时快照（支持按实时可用显存过滤，含僵尸卡、轻占用卡、单卡 Drain 与故障屏蔽卡）。",
        "description": (
            "Return the unified real-time GPU/CPU/Slurm fleet snapshot, including "
            "per-GPU utilization/VRAM/free VRAM, light-occupied GPUs, stalled zombie GPUs, drained GPUs, "
            "and statically excluded faulty GPUs. Optional `min_free_vram_gb` filters to online nodes "
            "with live GPU telemetry having at least one usable GPU meeting the free-VRAM threshold."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "min_free_vram_gb": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1024,
                    "description": (
                        "Optional minimum real-time free VRAM in GiB (0-1024). "
                        "When > 0, conservatively excludes offline/standby/no-telemetry nodes and keeps only "
                        "nodes with at least one usable GPU having free VRAM >= min_free_vram_gb."
                    ),
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "node_health_check",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "对指定节点执行只读 GPU 硬件体检（NVML、PCIe P8 节能感知、ECC）。",
        "description": (
            "Run a zero-load read-only GPU health inspection on a target node "
            "(NVML status, PCIe link speed with P8 idle power-saving awareness, ECC, row remapper)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 128,
                    "description": "Target node ID (e.g. node-mixed-a).",
                },
            },
            "required": ["node_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_capabilities",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "查询 Slurm 分区、节点、卡型总量、可用数、实时可用显存、项目预留、可选软件环境与精度/互联特征。",
        "description": (
            "List available Slurm partitions, nodes, GPU models (total and per-type availableGpuTypes), "
            "real-time free VRAM telemetry per node, project reservation metadata (`reservedProject` / `reservation`), "
            "and hardware features (fp16/bf16/fp8/fp4/nvlink/p2p/vram) for job scheduling. "
            "Optional `min_free_vram_gb` filters to live-telemetry nodes meeting the free-VRAM threshold and lists "
            "excluded nodes in `excludedByFreeVram`. Optional `include_env=true` adds per-node cached software "
            "environment profiles (`envProfile`)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "min_free_vram_gb": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1024,
                    "description": (
                        "Optional minimum real-time free VRAM in GiB (0-1024). "
                        "When > 0, filters to live-telemetry nodes having at least one schedulable GPU "
                        "meeting the threshold and conservatively excludes standby/no-telemetry nodes."
                    ),
                },
                "include_env": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "When true, include per-node cached software environment profiles (`envProfile`: "
                        "`recommendedPython`, `pythonCandidates`, `venvs`, `modelDirs`, `models`, `notes`, `source`) "
                        "alongside reservation info."
                    ),
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_jobs",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "列出当前活动 Slurm 作业及自报进度/指标。",
        "description": (
            "List active Slurm jobs mapped onto canonical JOB_STATES alongside raw Slurm states "
            "and merged lightweight self-reported progress/metrics."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_history",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "查询近期已结束的 Slurm 历史作业记录（sacct）。",
        "description": "Query recent finished Slurm accounting history (sacct).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 50,
                    "description": "Maximum number of finished jobs to return (1-200).",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_job_logs",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "查看指定 Slurm 作业（运行中或已结束）的 stdout/stderr 尾部日志。",
        "description": (
            "Tail stdout or stderr logs for an active or recently finished Slurm job "
            "(resolves log path from live squeue/scontrol, persisted job metadata, or sacct)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "minLength": 1, "maxLength": 32, "description": "Slurm job ID."},
                "lines": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000,
                    "default": 200,
                    "description": "Maximum number of trailing lines to return (1-2000).",
                },
                "stream": {
                    "type": "string",
                    "enum": ["stdout", "stderr"],
                    "default": "stdout",
                    "description": "Log stream to read ('stdout' or 'stderr').",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_container_images",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "查看集群 Enroot+Pyxis 容器支持节点、本地缓存 .sqsh 镜像目录与官方预置镜像列表。",
        "description": (
            "Inspect Enroot+Pyxis container runtime availability across Slurm nodes (supportedNodes vs unsupportedNodes), "
            "configured image directories, cached local .sqsh images, and curated OCI image presets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh": {
                    "type": "boolean",
                    "default": False,
                    "description": "When true, run live SSH probe across nodes to refresh Enroot/Pyxis and .sqsh cache.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_wait_jobs",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "阻塞等待一组 Slurm 作业中的任意一个或全部进入终态（替代轮询）。",
        "description": (
            "Block server-side until any (mode='any') or all (mode='all') specified Slurm job IDs reach a "
            "terminal state (completed/failed/cancelled/timeout), or until timeout_seconds elapses (1-300s)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 50,
                    "description": "List of Slurm job IDs to watch (1-50).",
                },
                "timeout_seconds": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 300,
                    "default": 60.0,
                    "description": "Maximum seconds to wait before returning timedOut=true (1-300, default 60).",
                },
                "poll_interval_seconds": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 10,
                    "default": 2.0,
                    "description": "Server-side poll interval in seconds (0.5-10, default 2).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["any", "all"],
                    "default": "any",
                    "description": "Wait condition: 'any' returns when the first job finishes; 'all' waits for every job.",
                },
            },
            "required": ["job_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cloud_instances",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "summary": "只读列出已配置的云算力实例（AutoDL / SCNet / MornAI / Colab）。",
        "description": (
            "List read-only cloud compute instances across configured AutoDL, SCNet, MornAI, and Colab providers. "
            "Destructive cloud power/release actions are intentionally NOT exposed to MCP."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "cloud_wallet",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "summary": "只读查询指定云算力提供商账户余额。",
        "description": "Query read-only balance and billing currency for a configured cloud provider (autodl | scnet | mornai | colab).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "enum": ["autodl", "scnet", "mornai", "colab"],
                    "description": "Cloud provider identifier.",
                },
            },
            "required": ["provider"],
            "additionalProperties": False,
        },
    },
    {
        "name": "preemption_status",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "查询事件触发无感借卡状态（各节点 GPU 借还状态、活动/冻结借卡任务与近期回收事件）。",
        "description": (
            "Query cluster-wide event-driven transparent GPU borrowing status, including per-GPU "
            "states (IDLE_FREE/OWNER_ACTIVE/BORROWED_FROM_FREE/BORROWED_FROM_OWNER/RECLAIMING/DISABLED), "
            "borrowable jobs, and recent event-driven reclaim history."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "zone_storage_info",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "查看各 Zone 自动挂载共享目录路径、挂载健康状态、容量统计与多级只读目录列表。",
        "description": (
            "Inspect configured and discovered Zone shared storage mount paths (default /mnt/zone-shared), "
            "live mount health (mountpoint / ismount), disk usage stats, multi-level read-only listing of "
            "models, datasets, checkpoints, and shared data inside each Zone, and offline loading hints (HF_HUB_OFFLINE=1)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "zone": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional zone identifier (e.g. 'zone-a'). Omit to inspect all zones.",
                },
                "refresh": {
                    "type": "boolean",
                    "default": False,
                    "description": "Bypass TTL cache and re-probe live mount health and directory listing.",
                },
                "subpath": {
                    "type": "string",
                    "maxLength": 1024,
                    "default": "",
                    "description": "Optional relative POSIX subpath inside the zone mountPath (e.g. 'models/dlm'; requires 'zone').",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "scnet_hpc_queues",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "summary": "只读查询国家超算互联网 SCNet HPC/Slurm 区域集群与可用队列。",
        "description": (
            "Query read-only SCNet HPC/Slurm clusters and queues (freeNodes, totalNodes, maxCpus, maxDcu, maxWallTime). "
            "Auto-discovers authorized regions and jobManagerId when omitted."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "clusterId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional SCNet region clusterId (auto-discovered if omitted).",
                },
                "jobManagerId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional SCNet HPC jobManagerId (auto-resolved from first cluster if omitted).",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "scnet_hpc_jobs",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "summary": "只读查询国家超算互联网 SCNet HPC/Slurm 作业列表。",
        "description": (
            "List read-only SCNet HPC/Slurm jobs with state, queue, nodes, ppn, dcu, and workDir. "
            "Defaults to the first authorized cluster when clusterId/jobManagerId are omitted."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "clusterId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional SCNet region clusterId (defaults to first authorized cluster).",
                },
                "jobManagerId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional SCNet HPC jobManagerId (auto-resolved if omitted).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 50,
                    "description": "Maximum number of jobs to return (1-200).",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "scnet_efile_ls",
        "access": "read",
        "requiredRole": "viewer",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "summary": "只读浏览国家超算互联网 SCNet HPC 远端共享存储目录（efile）。",
        "description": (
            "List read-only entries in a remote SCNet HPC efile shared storage directory "
            "(defaults to the region home directory when path is omitted)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "clusterId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "SCNet region clusterId.",
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 1024,
                    "description": "Optional absolute POSIX path on SCNet efile storage.",
                },
            },
            "required": ["clusterId"],
            "additionalProperties": False,
        },
    },
    # ---- Write tools (non-viewer) ----
    {
        "name": "slurm_submit_job",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "summary": "提交 Slurm 命令/交互/实验作业（支持按机器、候选节点池、项目标签、卡型、精度/互联约束与排除）。",
        "description": (
            "Submit a Slurm command, interactive, or experiment job with optional machine selection, "
            "candidate node pool (`candidate_nodes`), project tag (`project`), GPU model/count, "
            "precision/interconnect features (fp16/bf16/fp8/fp4/nvlink), and node/feature exclusions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Job name."},
                "command": {
                    "type": "string",
                    "description": "Command to run (required for command/experiment; optional for interactive).",
                },
                "job_kind": {
                    "type": "string",
                    "enum": ["command", "interactive", "experiment"],
                    "default": "command",
                    "description": "Submission mode.",
                },
                "partition": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Target Slurm partition."},
                "nodelist": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict scheduling to specific Slurm node(s).",
                },
                "candidate_nodes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional candidate Slurm node pool; schedules onto whichever node becomes idle first "
                        "via partition --exclude of non-candidate nodes."
                    ),
                },
                "exclude_nodes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exclude specific Slurm node(s).",
                },
                "gpu_type": {"type": "string", "minLength": 1, "maxLength": 48, "description": "Requested GPU model."},
                "gpu_count": {"type": "integer", "minimum": 0, "maximum": 64, "default": 0},
                "features": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Required Slurm features (e.g. fp16, bf16, fp8, nvlink, vram32g).",
                },
                "exclude_features": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Excluded Slurm features (e.g. v100).",
                },
                "cpus": {"type": "integer", "minimum": 1, "maximum": 1024, "default": 2},
                "mem_mb": {"type": "integer", "minimum": 64, "maximum": 8388608, "default": 4096},
                "time_limit": {"type": "string", "minLength": 1, "maxLength": 32, "description": "Wall time limit (e.g. 02:00:00)."},
                "enforce_nvlink": {"type": "boolean", "default": False},
                "workdir": {"type": "string", "minLength": 1, "maxLength": 256, "description": "Clean absolute POSIX working directory."},
                "signal_before_end": {"type": "string", "minLength": 1, "maxLength": 32, "description": "Optional Slurm --signal spec."},
                "extra_env": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Optional non-privileged environment variables for the job.",
                },
                "stage_id": {
                    "type": "string",
                    "minLength": 64,
                    "maxLength": 64,
                    "description": "Optional content-addressed SHA-256 stage_id from slurm_stage_files.",
                },
                "stage_target_dir": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 512,
                    "description": "Optional absolute POSIX extraction directory on the compute node.",
                },
                "inline_files": {
                    "type": "array",
                    "items": {"type": "object"},
                    "minItems": 1,
                    "description": "Optional inline files [{path, content?, contentBase64?, mode?}] to stage automatically before submit.",
                },
                "project": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional project tag for multi-project tracking and matching node reservations.",
                },
                "container_image": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 512,
                    "description": "Optional Enroot/Pyxis container image (OCI URI like nvcr.io/nvidia/pytorch:25.01-py3 or absolute .sqsh path).",
                },
                "container_mounts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional Enroot/Pyxis bind mounts (['host_src:ctr_dst' or 'host_src:ctr_dst:ro|rw']).",
                },
                "container_workdir": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 512,
                    "description": "Optional absolute POSIX working directory inside the container.",
                },
                "container_writable": {
                    "type": "boolean",
                    "default": False,
                    "description": "When true, passes --container-writable to Pyxis srun.",
                },
                "container_remap_root": {
                    "type": "boolean",
                    "default": False,
                    "description": "When true, passes --container-remap-root (unprivileged userns root inside container).",
                },
                "container_name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional persistent Enroot container name.",
                },
                "container_save": {
                    "type": "string",
                    "minLength": 6,
                    "maxLength": 512,
                    "description": "Optional absolute .sqsh output path inside an allowed image directory or job workdir.",
                },
                "container_mount_home": {
                    "type": "boolean",
                    "description": "Set false to pass --no-container-mount-home to Pyxis srun.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_import_container_image",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "summary": "提交轻量 CPU 作业在支持 Enroot+Pyxis 的节点上将 OCI 镜像原子导入为本地 .sqsh 文件。",
        "description": (
            "Submit a lightweight CPU-only Slurm job on an Enroot+Pyxis-capable node to atomically import an OCI "
            "container image into a local .sqsh file inside a configured image directory."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 512,
                    "description": "OCI container image URI to import (e.g. nvcr.io/nvidia/pytorch:25.01-py3).",
                },
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 128,
                    "description": "Optional output .sqsh filename (validated against safe filename pattern).",
                },
                "target_dir": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 512,
                    "description": "Optional target directory inside configured imageDirs.",
                },
                "node": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional specific container-capable Slurm node to run enroot import on.",
                },
                "partition": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional Slurm partition.",
                },
            },
            "required": ["image"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_stage_files",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "暂存脚本/配置文件到 Hub 内容寻址缓存并返回可复用的 SHA-256 stageId。",
        "description": (
            "Stage one or more inline script/config files into the Hub content-addressed staging cache "
            "and return a deduplicated SHA-256 stageId that can be passed to `slurm_submit_job(stage_id=...)` "
            "for automatic pull & verification on local or cloud compute nodes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "files": {
                    "type": "array",
                    "items": {"type": "object"},
                    "minItems": 1,
                    "description": "Non-empty list of inline files ({path, content? or contentBase64?, mode?}).",
                },
                "label": {
                    "type": "string",
                    "maxLength": 128,
                    "description": "Optional human-readable label for the staged bundle.",
                },
                "ttlSeconds": {
                    "type": "integer",
                    "minimum": 60,
                    "maximum": 2592000,
                    "description": "Optional retention TTL in seconds (60..2592000).",
                },
            },
            "required": ["files"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_cancel_job",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "summary": "取消指定活动 Slurm 作业（自己的 PENDING 排队作业可直接取消；RUNNING 或他人作业强制要求 confirm=true 二次确认）。",
        "description": (
            "Cancel an active Slurm job by job_id. "
            "Your own PENDING (queued) jobs cancel directly without confirm=true; "
            "SAFETY GUARD: cancelling any RUNNING job or another user's job strictly requires confirm=true after explicit user confirmation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "minLength": 1, "maxLength": 32, "description": "Active Slurm job ID to cancel."},
                "confirm": {
                    "type": "boolean",
                    "default": False,
                    "description": "Must be explicitly set to true after user confirmation when cancelling RUNNING or other users' jobs (optional for your own PENDING jobs).",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_update_job",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "原地修改排队中（PENDING）Slurm 作业的节点池、排除节点、分区、时间限制或备注（scontrol update job）。",
        "description": (
            "Modify a PENDING Slurm job in place via scontrol update job (nodelist, candidate_nodes, "
            "exclude_nodes, partition, time_limit, or comment) without losing queue priority."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 32,
                    "description": "Pending Slurm job ID to update.",
                },
                "nodelist": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional replacement required Slurm node(s).",
                },
                "candidate_nodes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional replacement candidate Slurm node pool (translated to partition exclude list).",
                },
                "exclude_nodes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional Slurm node(s) to exclude.",
                },
                "partition": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional replacement target Slurm partition.",
                },
                "time_limit": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 32,
                    "description": "Optional replacement wall-time limit (e.g. 04:00:00).",
                },
                "comment": {
                    "type": "string",
                    "maxLength": 200,
                    "description": "Optional user note/comment to attach or clear on the job (preserves internal REXP tags).",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_reserve_node",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "为多项目协同声明或释放节点软预留标记（防不同研究项目误抢节点）。",
        "description": (
            "Claim or release a soft project reservation on a Slurm compute node so concurrent AI agents "
            "and researchers coordinate multi-project GPU usage. Pass a non-empty 'project' (with release=false) "
            "to claim, or pass release=true (without project or note) to release."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Slurm compute node name to reserve or release.",
                },
                "project": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Project name claiming the node (required when release=false; must be omitted when release=true).",
                },
                "note": {
                    "type": "string",
                    "maxLength": 200,
                    "description": "Optional short reservation note (e.g. experiment phase or owner contact; must be omitted when release=true).",
                },
                "release": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set to true (without project or note) to explicitly release the soft reservation on this node.",
                },
            },
            "required": ["node"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_report_job",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "为运行中 Slurm 作业上报轻量进度、阶段与标量指标。",
        "description": "Report lightweight progress (0-100), stage, message, or scalar metrics for a Slurm job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "minLength": 1, "maxLength": 32, "description": "Slurm job ID."},
                "progress": {"type": "number", "minimum": 0, "maximum": 100},
                "stage": {"type": "string", "maxLength": 80},
                "message": {"type": "string", "maxLength": 300},
                "metrics": {"type": "object", "additionalProperties": True},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "preemption_submit_borrow",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "summary": "提交单卡可冻结借卡任务（无感借用空闲或空载 GPU，Owner 用卡时事件触发自动冻结归还）。",
        "description": (
            "Submit a single-GPU transparent borrowable job that runs on idle/lent GPUs and is "
            "automatically frozen into host RAM (cuda-checkpoint) upon Owner CUDA activity."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Borrow job name."},
                "command": {"type": "string", "minLength": 1, "description": "Single-GPU command to run."},
                "node": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Optional target node ID."},
                "gpu_index": {"type": "integer", "minimum": 0, "maximum": 128, "description": "Optional pinned GPU index."},
                "workdir": {"type": "string", "minLength": 1, "maxLength": 256, "description": "Optional absolute POSIX working directory."},
                "auto_requeue": {"type": "boolean", "default": True, "description": "Auto-requeue if host RAM freeze falls back to eviction."},
                "env": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Optional non-privileged environment variables.",
                },
            },
            "required": ["name", "command"],
            "additionalProperties": False,
        },
    },
    {
        "name": "preemption_cancel_borrow",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "summary": "安全取消指定借卡任务（强制 suspend-before-kill，且须 confirm=true 二次确认）。",
        "description": (
            "Safely cancel a borrowable job by borrow_id (enforcing NVIDIA #53 suspend-before-kill). "
            "SAFETY GUARD: MUST pass confirm=true after explicit user confirmation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "borrow_id": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Borrow job ID to cancel."},
                "node": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Optional node ID hint."},
                "confirm": {
                    "type": "boolean",
                    "default": False,
                    "description": "Must be explicitly set to true after user confirmation.",
                },
            },
            "required": ["borrow_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "scnet_hpc_submit",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "summary": "提交国家超算互联网 SCNet HPC/Slurm BW1000/DCU 作业（默认强制 ppn >= 15 防 OOM）。",
        "description": (
            "Submit an SCNet HPC/Slurm BW1000/DCU job via OpenAPI v2. "
            "SAFETY GUARD: enforces ppn >= 15 by default for BW1000/DCU targets to prevent 4-core cgroup OOM "
            "(pass allowLowPpn=true only to override explicitly)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "clusterId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "SCNet region clusterId.",
                },
                "queue": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Target SCNet HPC/Slurm queue name (e.g. 'kshdnormal').",
                },
                "cmd": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 4096,
                    "description": "Command or job script path to execute.",
                },
                "workDir": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 1024,
                    "description": "Absolute POSIX working directory on SCNet efile storage.",
                },
                "jobName": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "default": "rexp-hpc-job",
                    "description": "Optional HPC job name.",
                },
                "jobManagerId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional SCNet HPC jobManagerId (auto-resolved from clusterId if omitted).",
                },
                "nnodes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 256,
                    "default": 1,
                    "description": "Number of compute nodes.",
                },
                "ppn": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 256,
                    "description": "CPU cores per node (BW1000/DCU defaults to and enforces >= 15 unless allowLowPpn=true).",
                },
                "dcu": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 16,
                    "default": 1,
                    "description": "Number of DCU/GPU accelerators per node.",
                },
                "wallTime": {
                    "type": "string",
                    "minLength": 4,
                    "maxLength": 32,
                    "default": "02:00:00",
                    "description": "Wall time limit (HH:MM:SS or D-HH:MM:SS).",
                },
                "acceleratorType": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional accelerator type hint (e.g. 'BW1000' or 'cpu').",
                },
                "allowLowPpn": {
                    "type": "boolean",
                    "default": False,
                    "description": "Explicitly override BW1000 ppn >= 15 OOM guard.",
                },
            },
            "required": ["clusterId", "queue", "cmd", "workDir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "scnet_hpc_cancel",
        "access": "write",
        "requiredRole": "writer",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
        "summary": "取消指定国家超算互联网 SCNet HPC/Slurm 作业（强制要求 confirm=true 二次确认）。",
        "description": (
            "Cancel an active SCNet HPC/Slurm job by jobId on clusterId. "
            "SAFETY GUARD: MUST pass confirm=true after explicit user confirmation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "clusterId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "SCNet region clusterId.",
                },
                "jobId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "SCNet HPC job ID to cancel.",
                },
                "confirm": {
                    "type": "boolean",
                    "default": False,
                    "description": "Must be explicitly set to true after user confirmation.",
                },
                "jobManagerId": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional SCNet HPC jobManagerId (auto-resolved if omitted).",
                },
            },
            "required": ["clusterId", "jobId"],
            "additionalProperties": False,
        },
    },
    # ---- Admin tools (admin only) ----
    {
        "name": "slurm_drain_gpu",
        "access": "admin",
        "requiredRole": "admin",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "summary": "管理员：单卡 Drain（手动排除或标记硬件故障，受保护不自动恢复）。",
        "description": (
            "Admin-only: exclude a single GPU from Slurm scheduling (manual_exclude or hardware_fault; "
            "protected from Drain Guard auto-resume)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Slurm node name."},
                "gpu_index": {"type": "integer", "minimum": 0, "maximum": 128, "description": "GPU index."},
                "reason": {"type": "string", "maxLength": 120, "default": "operator_excluded", "description": "Drain reason."},
                "kind": {
                    "type": "string",
                    "enum": ["manual", "hardware_fault"],
                    "default": "manual",
                },
                "index_space": {
                    "type": "string",
                    "enum": ["physical", "slurm"],
                    "default": "physical",
                },
            },
            "required": ["node", "gpu_index"],
            "additionalProperties": False,
        },
    },
    {
        "name": "slurm_resume_gpu",
        "access": "admin",
        "requiredRole": "admin",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "管理员：恢复被 Drain 的单张 GPU 参与 Slurm 调度（故障卡需 force=true）。",
        "description": (
            "Admin-only: return a drained single GPU to Slurm scheduling. "
            "GPUs marked hardware_fault refuse resume unless force=true."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node": {"type": "string", "minLength": 1, "maxLength": 64, "description": "Slurm node name."},
                "gpu_index": {"type": "integer", "minimum": 0, "maximum": 128, "description": "GPU index."},
                "force": {"type": "boolean", "default": False, "description": "Required to override hardware_fault."},
                "index_space": {
                    "type": "string",
                    "enum": ["physical", "slurm"],
                    "default": "physical",
                },
            },
            "required": ["node", "gpu_index"],
            "additionalProperties": False,
        },
    },
    {
        "name": "zone_storage_update",
        "access": "admin",
        "requiredRole": "admin",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "summary": "管理员：新增或修改指定 Zone 的共享存储挂载路径、探测节点与备注配置。",
        "description": (
            "Admin-only: update and persist a Zone's shared storage configuration (mount_path, optional "
            "probe_node, optional note), clear its cache, immediately re-probe, and record an audit log entry."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "zone": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 32,
                    "description": "Zone identifier (lowercase alphanumeric with _ or -, e.g. 'zone-a').",
                },
                "mount_path": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 512,
                    "description": "Absolute POSIX mount path (rejects '/' and system roots like /etc, /proc, /sys, /dev, /boot, /root).",
                },
                "probe_node": {
                    "type": "string",
                    "maxLength": 80,
                    "description": "Optional Hub node ID used to probe this Zone; omit or null for auto-selection.",
                },
                "note": {
                    "type": "string",
                    "maxLength": 200,
                    "description": "Optional printable note (0..200 chars, no control or bidi characters).",
                },
            },
            "required": ["zone", "mount_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "zone_storage_reset",
        "access": "admin",
        "requiredRole": "admin",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "summary": "管理员：移除指定 Zone 的自定义共享存储配置覆盖并恢复默认（须 confirm=true）。",
        "description": (
            "Admin-only: remove the custom shared storage override for a Zone, persist to plugins.yaml, "
            "clear cache, and record an audit log entry. SAFETY GUARD: MUST pass confirm=true after explicit confirmation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "zone": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Zone identifier whose custom storage override should be removed.",
                },
                "confirm": {
                    "type": "boolean",
                    "default": False,
                    "description": "MUST be true after explicit admin confirmation.",
                },
            },
            "required": ["zone"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cloud_slurm_attach",
        "access": "admin",
        "requiredRole": "admin",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "summary": "管理员：将运行中的云算力实例一键接入 Slurm（默认 zone-cloud）并注册仪表盘遥测。",
        "description": (
            "Admin-only: attach a running cloud compute instance (AutoDL / SCNet / MornAI / Colab) to Slurm "
            "(default partition zone-cloud) via a bidirectional SSH tunnel, sync container Slurm 26.11 "
            "configs and execution accounts, and register live dashboard telemetry."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "enum": ["autodl", "scnet", "mornai", "colab"],
                    "description": "Cloud provider identifier.",
                },
                "instance_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 128,
                    "description": "Cloud instance identifier.",
                },
                "node_name": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 48,
                    "description": "Optional Slurm node name override (^[a-z0-9][a-z0-9-]{1,47}$).",
                },
                "partition": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional target Slurm partition (defaults to zone-cloud).",
                },
                "gpu_type": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 32,
                    "description": "Optional Slurm GRES GPU type override (^[a-z0-9_]{1,32}$).",
                },
                "gpu_count": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 64,
                    "description": "Optional GPU count override.",
                },
                "jump_host": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 255,
                    "description": "Optional SSH ProxyJump fallback host.",
                },
                "ssh_key": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 512,
                    "description": "Optional SSH IdentityFile path on Hub.",
                },
                "host": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 255,
                    "description": "Optional SSH hostname override.",
                },
                "port": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 65535,
                    "description": "Optional SSH port override.",
                },
                "user": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "Optional SSH login username override.",
                },
            },
            "required": ["provider", "instance_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cloud_slurm_detach",
        "access": "admin",
        "requiredRole": "admin",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
        "summary": "管理员：将云算力实例从 Slurm 与仪表盘安全卸载并清理隧道与配置（须 confirm=true）。",
        "description": (
            "Admin-only: detach an attached cloud compute instance from Slurm, stop its SSH tunnel, "
            "remove Hub slurm.conf/gres.conf/SSH/static-ssh/binding entries, and reload slurmctld. "
            "SAFETY GUARD: MUST pass confirm=true after explicit admin confirmation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "enum": ["autodl", "scnet", "mornai", "colab"],
                    "description": "Cloud provider identifier.",
                },
                "instance_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 128,
                    "description": "Cloud instance identifier to detach.",
                },
                "confirm": {
                    "type": "boolean",
                    "default": False,
                    "description": "MUST be explicitly set to true after admin confirmation.",
                },
            },
            "required": ["provider", "instance_id"],
            "additionalProperties": False,
        },
    },
)

_TOOLS_BY_NAME: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in MCP_TOOL_SPECS}


def get_mcp_tool_annotations_dict(tool_name: str) -> dict[str, Any]:
    """Return MCP tool annotation hints dict from `MCP_TOOL_SPECS` (stdlib-only single source of truth)."""
    spec = _TOOLS_BY_NAME.get(str(tool_name or ""))
    raw = spec.get("annotations") if isinstance(spec, Mapping) else None
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
        if key in raw and raw[key] is not None:
            out[key] = bool(raw[key])
    return out


def get_mcp_tool_description(tool_name: str) -> str:
    """Return canonical MCP tool description from `MCP_TOOL_SPECS` (stdlib-only single source of truth)."""
    spec = _TOOLS_BY_NAME.get(str(tool_name or ""))
    if not isinstance(spec, Mapping):
        return ""
    return str(spec.get("description") or "")


def get_mcp_tool_input_schema(tool_name: str) -> dict[str, Any]:
    """Return a deep copy of canonical single-casing MCP tool `inputSchema` from `MCP_TOOL_SPECS`.

    Advertises ONLY canonical properties matching `required` 1:1 (valid under strict Draft 2020-12 /
    Ajv / Claude Desktop / Codex CLI validators) while `normalize_mcp_tool_arguments()` provides
    transparent server-side wire compatibility for both camelCase and snake_case inputs.
    """
    spec = _TOOLS_BY_NAME.get(str(tool_name or ""))
    if not isinstance(spec, Mapping):
        return {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    return copy.deepcopy(spec["inputSchema"])


def _schema_prop_to_strict_type(prop_schema: Mapping[str, Any]) -> Any:
    """Map a JSON-Schema property definition to a strict Pydantic type (never coercing bool->int or str->int)."""
    expected = prop_schema.get("type")
    if expected == "string":
        return StrictStr
    if expected == "integer":
        return StrictInt
    if expected == "number":
        return _StrictNumber
    if expected == "boolean":
        return StrictBool
    if expected == "array":
        item_schema = prop_schema.get("items") if isinstance(prop_schema.get("items"), Mapping) else {}
        item_type = item_schema.get("type")
        if item_type == "string":
            return list[StrictStr]
        if item_type == "integer":
            return list[StrictInt]
        if item_type == "number":
            return list[_StrictNumber]
        if item_type == "boolean":
            return list[StrictBool]
        if item_type == "object":
            return list[dict[str, Any]]
        return list[Any]
    if expected == "object":
        ap = prop_schema.get("additionalProperties")
        if isinstance(ap, Mapping) and ap.get("type") == "string":
            return dict[str, StrictStr]
        return dict[str, Any]
    return Any


def build_strict_signature_for_mcp_tool(
    tool_name: str,
    return_annotation: Any,
    *,
    keyword_only: bool = True,
) -> tuple[inspect.Signature, dict[str, Any]]:
    """Build a strict Python signature & annotations directly from `MCP_TOOL_SPECS`."""
    spec = _TOOLS_BY_NAME.get(str(tool_name or "")) or {}
    schema = spec.get("inputSchema") if isinstance(spec.get("inputSchema"), Mapping) else {}
    props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    required_set = set(schema.get("required") or ())
    param_kind = (
        inspect.Parameter.KEYWORD_ONLY
        if keyword_only
        else inspect.Parameter.POSITIONAL_OR_KEYWORD
    )

    params: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {"return": return_annotation}
    ordered_keys = [k for k in props if k in required_set] + [k for k in props if k not in required_set]
    for key in ordered_keys:
        prop_schema = props[key] if isinstance(props[key], Mapping) else {}
        py_type = _schema_prop_to_strict_type(prop_schema)
        if key in required_set:
            annotations[key] = py_type
            params.append(
                inspect.Parameter(
                    key,
                    param_kind,
                    annotation=py_type,
                )
            )
        else:
            default_val = prop_schema.get("default", None)
            opt_type = Optional[py_type]
            annotations[key] = opt_type
            params.append(
                inspect.Parameter(
                    key,
                    param_kind,
                    default=default_val,
                    annotation=opt_type,
                )
            )
    return inspect.Signature(params, return_annotation=return_annotation), annotations


def _to_snake_case(name: str) -> str:
    s1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower()


def _to_camel_case(name: str) -> str:
    if "_" not in name:
        return name
    parts = [p for p in name.split("_") if p]
    if not parts:
        return name
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def _build_property_alias_map(props: Mapping[str, Any]) -> dict[str, str]:
    """Build deterministic bidirectional camelCase <-> snake_case alias table for a tool's schema properties."""
    canonical_keys = [str(k) for k in props.keys()]
    canonical_set = set(canonical_keys)
    alias_map: dict[str, str] = {k: k for k in canonical_keys}
    candidates: dict[str, set[str]] = {}
    for k in canonical_keys:
        for alt in (_to_camel_case(k), _to_snake_case(k)):
            if alt and alt != k and alt not in canonical_set:
                candidates.setdefault(alt, set()).add(k)
    for alt, targets in candidates.items():
        if len(targets) == 1:
            alias_map[alt] = next(iter(targets))
    return alias_map


def _values_conflict(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is not type(b) or a != b
    return a != b


def normalize_tool_arguments(
    spec: Mapping[str, Any],
    arguments: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Normalize camelCase <-> snake_case parameter aliases to canonical schema keys before validation.

    - Maps any unambiguous camelCase or snake_case alias of a declared property to its canonical key.
    - Rejects conflicting duplicate parameters when both canonical key and alias are supplied with different values.
    - Preserves genuinely unknown parameters untouched so `_validate_tool_arguments` still rejects them with -32602.
    """
    if not isinstance(arguments, Mapping):
        return {}, None
    schema = spec.get("inputSchema") if isinstance(spec.get("inputSchema"), Mapping) else {}
    props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    alias_map = _build_property_alias_map(props)
    tool_name = str(spec.get("name") or "tool")

    normalized: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for raw_key, raw_val in arguments.items():
        key_str = str(raw_key)
        canonical = alias_map.get(key_str, key_str)
        val = raw_val
        # Normalize nested inline file dicts (`content_base64` <-> `contentBase64`) BEFORE duplicate checks
        if canonical in ("files", "inline_files") and isinstance(raw_val, list):
            clean_files: list[Any] = []
            for idx, item in enumerate(raw_val):
                if isinstance(item, Mapping) and "content_base64" in item:
                    if "contentBase64" in item and _values_conflict(item["contentBase64"], item["content_base64"]):
                        return (
                            normalized,
                            f"Conflicting duplicate parameters for {tool_name}: '{canonical}[{idx}].contentBase64' "
                            f"and '{canonical}[{idx}].content_base64'",
                        )
                    copied = dict(item)
                    b64_val = copied.pop("content_base64")
                    copied.setdefault("contentBase64", b64_val)
                    clean_files.append(copied)
                else:
                    clean_files.append(item)
            val = clean_files
        if canonical in normalized:
            prev_val = normalized[canonical]
            if _values_conflict(prev_val, val):
                prev_key = sources[canonical]
                return (
                    normalized,
                    f"Conflicting duplicate parameters for {tool_name}: '{prev_key}' and '{key_str}' "
                    f"both map to '{canonical}'",
                )
            continue
        normalized[canonical] = val
        sources[canonical] = key_str
    return normalized, None


def normalize_mcp_tool_arguments(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Normalize `arguments` for a named MCP tool from `MCP_TOOL_SPECS`."""
    spec = _TOOLS_BY_NAME.get(str(tool_name or ""))
    if not isinstance(spec, Mapping):
        return (dict(arguments) if isinstance(arguments, Mapping) else {}), None
    return normalize_tool_arguments(spec, arguments)


def validate_mcp_tool_arguments(
    tool_name: str,
    raw_arguments: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Canonical strict MCP argument normalizer + JSON-Schema validator shared by all 3 transports.

    Runs in order:
    (a) `normalize_mcp_tool_arguments` (bidirectional camelCase <-> snake_case + conflict detection)
    (b) unknown key check (`additionalProperties: False`)
    (c) `required` property check
    (d) strict JSON-Schema type/bounds/enum/length/items check (bool NEVER accepted for int/number;
        str NEVER coerced to int/number/bool).

    Returns `(normalized_args, None)` on success or `(None, error_message)` on failure.
    """
    spec = _TOOLS_BY_NAME.get(str(tool_name or ""))
    if not isinstance(spec, dict):
        return None, f"Unknown tool: {tool_name}"
    if raw_arguments is None:
        raw_map: Mapping[str, Any] = {}
    elif isinstance(raw_arguments, Mapping):
        raw_map = raw_arguments
    else:
        return None, "'arguments' must be an object"
    normalized, norm_err = normalize_tool_arguments(spec, raw_map)
    if norm_err is not None:
        return None, norm_err
    val_err = _validate_tool_arguments(spec, normalized)
    if val_err is not None:
        return None, val_err
    return normalized, None


def validate_slurm_reserve_args(project: Any, note: Any, release: Any) -> str | None:
    """Enforce safe explicit reserve/release semantics for `slurm_reserve_node` across all transports."""
    if release is not None and not isinstance(release, bool):
        return "Parameter 'release' must be a boolean"
    is_release = release is True
    clean_project = str(project).strip() if isinstance(project, str) else ""
    clean_note = str(note).strip() if isinstance(note, str) else ""
    if is_release:
        if clean_project or clean_note:
            return "Cannot specify 'project' or 'note' when release=true"
        return None
    if not clean_project:
        return "Specify a non-empty 'project' to reserve a node, or pass release=true to release an existing reservation"
    return None


def _jsonrpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str, *, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": bool(is_error),
    }


def _sanitize_skill_text(text: str) -> str:
    return _RFC1918_IP_RE.sub("<REDACTED_PRIVATE_IP>", text)


def _escape_md_table_code(raw: Any) -> str:
    """Safely render untrusted text inside a Markdown table cell code span."""
    text = str(raw or "")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = text.replace("|", "\\|").replace("`", "\\`")
    return f"`{text}`"


def validate_http_host(raw_host: str | None) -> str | None:
    """Strictly validate an HTTP `Host` header against Host-header/shell injection."""
    if not raw_host:
        return None
    candidate = str(raw_host).strip()
    if not candidate or len(candidate) > 255:
        return None
    if any(ch in candidate for ch in (" ", "\t", "\r", "\n", "@", "/", "\\", "?", "#", "'", '"', "`", "$", ";", "|", "&", "<", ">")):
        return None

    m6 = _IPV6_HOST_RE.fullmatch(candidate)
    if m6:
        addr_str, port_str = m6.group(1), m6.group(2)
        try:
            ipaddress.IPv6Address(addr_str)
        except ValueError:
            return None
        if port_str is not None:
            port = int(port_str)
            if not (1 <= port <= 65535):
                return None
            return f"[{addr_str}]:{port}"
        return f"[{addr_str}]"

    mh = _HOSTNAME_HOST_RE.fullmatch(candidate)
    if not mh:
        return None
    host_part, port_str = mh.group(1), mh.group(2)
    labels = host_part.split(".")
    for lbl in labels:
        if not lbl or len(lbl) > 63 or lbl.startswith("-") or lbl.endswith("-"):
            return None
    if port_str is not None:
        port = int(port_str)
        if not (1 <= port <= 65535):
            return None
        return f"{host_part}:{port}"
    return host_part


def resolve_public_base_url(headers: Mapping[str, str], meta: Mapping[str, Any] | None = None) -> str:
    """Safely derive `<scheme>://<host>` using server-verified `meta.scheme` and validated `Host`."""
    meta = meta or {}
    meta_scheme = str(meta.get("scheme") or "").strip().lower()
    if meta_scheme in ("http", "https"):
        scheme = meta_scheme
    else:
        raw_proto = str(headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
        scheme = raw_proto if raw_proto in ("http", "https") else "http"

    safe_host = validate_http_host(headers.get("host"))
    if safe_host is None:
        port = meta.get("port")
        if isinstance(port, int) and 1 <= port <= 65535:
            safe_host = f"127.0.0.1:{port}"
        else:
            safe_host = "127.0.0.1:8800"
    return f"{scheme}://{safe_host}"


def _validate_tool_arguments(spec: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    """Validate required fields, primitive types, enums, bounds, and minLength/maxLength."""
    schema = spec["inputSchema"]
    props: dict[str, Any] = schema.get("properties") or {}
    required: list[str] = list(schema.get("required") or [])

    if schema.get("additionalProperties") is False:
        unknown = sorted(k for k in arguments if k not in props)
        if unknown:
            return f"Unknown parameter(s) for {spec['name']}: {', '.join(unknown)}"

    for req_key in required:
        if req_key not in arguments or arguments[req_key] is None:
            return f"Missing required parameter '{req_key}' for {spec['name']}"

    for key, val in arguments.items():
        if val is None:
            continue
        p_schema = props.get(key)
        if not p_schema:
            continue
        expected = p_schema.get("type")
        if expected == "string":
            if not isinstance(val, str):
                return f"Parameter '{key}' must be a string"
            if "minLength" in p_schema and len(val.strip()) < int(p_schema["minLength"]):
                return f"Parameter '{key}' must have length >= {p_schema['minLength']}"
            if "maxLength" in p_schema and len(val) > int(p_schema["maxLength"]):
                return f"Parameter '{key}' must have length <= {p_schema['maxLength']}"
            if "enum" in p_schema and val not in p_schema["enum"]:
                return f"Parameter '{key}' must be one of {p_schema['enum']}"
        elif expected == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                return f"Parameter '{key}' must be an integer"
            if "minimum" in p_schema and val < p_schema["minimum"]:
                return f"Parameter '{key}' must be >= {p_schema['minimum']}"
            if "maximum" in p_schema and val > p_schema["maximum"]:
                return f"Parameter '{key}' must be <= {p_schema['maximum']}"
        elif expected == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return f"Parameter '{key}' must be a finite number"
            if "minimum" in p_schema and val < p_schema["minimum"]:
                return f"Parameter '{key}' must be >= {p_schema['minimum']}"
            if "maximum" in p_schema and val > p_schema["maximum"]:
                return f"Parameter '{key}' must be <= {p_schema['maximum']}"
        elif expected == "boolean":
            if not isinstance(val, bool):
                return f"Parameter '{key}' must be a boolean"
        elif expected == "array":
            if not isinstance(val, list):
                return f"Parameter '{key}' must be an array"
            if "minItems" in p_schema and len(val) < int(p_schema["minItems"]):
                return f"Parameter '{key}' must contain at least {p_schema['minItems']} item(s)"
            if "maxItems" in p_schema and len(val) > int(p_schema["maxItems"]):
                return f"Parameter '{key}' must contain at most {p_schema['maxItems']} item(s)"
            item_schema = p_schema.get("items") if isinstance(p_schema.get("items"), Mapping) else {}
            item_type = item_schema.get("type", "string")
            if item_type == "object":
                if not all(isinstance(item, dict) for item in val):
                    return f"Parameter '{key}' must be an array of objects"
            elif item_type == "string":
                if not all(isinstance(item, str) for item in val):
                    return f"Parameter '{key}' must be an array of strings"
                if "minLength" in item_schema:
                    min_item_len = int(item_schema["minLength"])
                    if any(len(item.strip()) < min_item_len for item in val):
                        return f"Each item in '{key}' must have length >= {min_item_len}"
                if "maxLength" in item_schema:
                    max_item_len = int(item_schema["maxLength"])
                    if any(len(item) > max_item_len for item in val):
                        return f"Each item in '{key}' must have length <= {max_item_len}"
                if "enum" in item_schema:
                    allowed_items = item_schema["enum"]
                    if any(item not in allowed_items for item in val):
                        return f"Each item in '{key}' must be one of {allowed_items}"
            elif item_type == "integer":
                if not all(not isinstance(item, bool) and isinstance(item, int) for item in val):
                    return f"Parameter '{key}' must be an array of integers"
            elif item_type == "number":
                if not all(
                    not isinstance(item, bool)
                    and isinstance(item, (int, float))
                    and math.isfinite(float(item))
                    for item in val
                ):
                    return f"Parameter '{key}' must be an array of finite numbers"
            elif item_type == "boolean":
                if not all(isinstance(item, bool) for item in val):
                    return f"Parameter '{key}' must be an array of booleans"
        elif expected == "object":
            if not isinstance(val, dict):
                return f"Parameter '{key}' must be a JSON object"
            ap = p_schema.get("additionalProperties")
            if isinstance(ap, dict) and ap.get("type") == "string":
                if not all(isinstance(v, str) for v in val.values()):
                    return f"Parameter '{key}' values must all be strings"
    return None


def _render_dynamic_skill_markdown(
    caps: Mapping[str, Any],
    *,
    generated_at: str,
    zone_storage: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Render a sanitized `rexp-cluster` SKILL.md reflecting live cluster capabilities & Zone shared storage."""
    partitions = list(caps.get("partitions") or [])
    gpu_types = list(caps.get("gpuTypes") or [])
    features_obj = caps.get("features") if isinstance(caps.get("features"), Mapping) else {}
    precision = list(features_obj.get("precision") or [])
    interconnect = list(features_obj.get("interconnect") or [])
    vram_feats = list(features_obj.get("vram") or [])
    zones = list(features_obj.get("zones") or [])
    nodes = list(caps.get("nodes") or [])
    zone_storage_list = list((zone_storage or {}).get("zones") or [])
    default_zone_mount = str((zone_storage or {}).get("defaultMountPath") or "/mnt/zone-shared")

    agg_avail_types: dict[str, int] = {}
    total_gpus = 0
    avail_gpus = 0
    for n in nodes:
        total_gpus += int(n.get("gpusTotal") or 0)
        avail_gpus += int(n.get("availableGpus") or 0)
        for gtype, cnt in (n.get("availableGpuTypes") or {}).items():
            agg_avail_types[gtype] = agg_avail_types.get(gtype, 0) + int(cnt)

    gpu_summary_parts: list[str] = []
    for gt in gpu_types:
        gname = str(gt.get("name") or "")
        gtot = int(gt.get("total") or 0)
        gavail = gt.get("available", agg_avail_types.get(gname, 0))
        gpu_summary_parts.append(f"`{gname}` ({gavail}/{gtot} available)")

    lines: list[str] = [
        "---",
        "name: rexp-cluster",
        "description: Operate this REXP unified GPU cluster over Streamable HTTP MCP (`/mcp`) and Slurm 26.11 — inspect real-time GPU/health telemetry, pick GPUs by model/precision/interconnect, submit/monitor/tail job logs, and enforce hardware-fault and confirmation guardrails.",
        "---",
        "",
        "# REXP Cluster Skill (Live Dynamic Capabilities)",
        "",
        f"- **Hub Server**: `{MCP_SERVER_NAME}` v`{__version__}` (MCP Streamable HTTP `{MCP_PROTOCOL_VERSION}`)",
        f"- **Generated At (UTC)**: `{generated_at}`",
        f"- **Scheduler Available**: `{bool(caps.get('available'))}`",
        f"- **Partitions**: {', '.join(f'`{p}`' for p in partitions) if partitions else '_none detected_'}",
        f"- **GPU Models (Available / Total)**: {', '.join(gpu_summary_parts) if gpu_summary_parts else '_none detected_'}",
        f"- **Precision Features**: {', '.join(f'`{f}`' for f in precision) if precision else '_none_'}",
        f"- **Interconnect Features**: {', '.join(f'`{f}`' for f in interconnect) if interconnect else '_none_'}",
        f"- **VRAM / Zone Features**: {', '.join(f'`{f}`' for f in [*vram_feats, *zones]) if (vram_feats or zones) else '_none_'}",
        "",
        "## Live Node Inventory (Sanitized)",
        "",
    ]

    if nodes:
        lines.extend([
            "| Node | Partition(s) | State | GPU Models (Avail / Total) | Features | Drained |",
            "|---|---|---|---|---|---|",
        ])
        for n in nodes:
            n_name = str(n.get("name") or "")
            n_parts = ", ".join(str(p) for p in (n.get("partitions") or [])) or "-"
            n_state = ", ".join(str(s) for s in (n.get("state") or [])) or "-"
            n_types = n.get("gpuTypes") or {}
            n_avail_types = n.get("availableGpuTypes") or {}
            if n_types:
                type_str = ", ".join(
                    f"`{k}` {n_avail_types.get(k, 0)}/{v}" for k, v in n_types.items()
                )
            else:
                type_str = "CPU-only"
            n_feats = ", ".join(str(f) for f in (n.get("features") or [])) or "-"
            n_drained = len(n.get("drainedGpus") or [])
            lines.append(f"| `{n_name}` | {n_parts} | {n_state} | {type_str} | {n_feats} | {n_drained} |")
    else:
        lines.append("_No active Slurm nodes reported right now._")

    lines.extend([
        "",
        "## GPU Selection & Scheduling Conventions",
        "",
        "1. Always call `slurm_capabilities` and `monitor_snapshot` before submitting GPU jobs to check per-model `availableGpuTypes`, real-time free VRAM (`min_free_vram_gb`), active drains, `reservedProject` soft reservations, and stalled zombie GPUs.",
        "   - Pass optional `min_free_vram_gb` (0–1024 GiB) to `monitor_snapshot` or `slurm_capabilities` to filter for nodes with real-time usable free VRAM meeting your requirement; standby or no-telemetry nodes are conservatively excluded (`excludedByFreeVram` with `reason: \"no_live_telemetry\"`).",
        "   - Pass `include_env: true` to `slurm_capabilities` to inspect each node's cached software environment profile (`envProfile`: `recommendedPython`, `pythonCandidates`, `venvs`, `modelDirs`, `models`, `notes`, `source`) before selecting a node.",
        "2. Specify hardware constraints declaratively in `slurm_submit_job`:",
        "   - **Model & Count**: `gpu_type` + `gpu_count` (never assume homogeneous cards on mixed nodes; verify `availableGpuTypes[gpu_type] >= gpu_count`).",
        "   - **Candidate Node Pool**: `candidate_nodes` accepts a list of acceptable Slurm nodes and schedules onto whichever becomes idle first via partition `--exclude`.",
        "   - **Multi-Project Coordination**: Tag jobs with `project` and use `slurm_reserve_node(node, project, note?)` to claim a soft node reservation, or `slurm_reserve_node(node, release=true)` (without `project`/`note`) to explicitly release it so concurrent projects avoid contending on the same host.",
        "   - **Precision / Interconnect**: `features` (e.g. `[\"bf16\", \"fp8\"]`, `[\"nvlink\"]`) and `enforce_nvlink: true` for multi-GPU NVLink training.",
        "   - **Exclusions**: `exclude_nodes` or `exclude_features` (e.g. `[\"v100\"]`) to avoid unsuitable hardware.",
        "   - **Modes**: `job_kind` supports `command` (batch script), `interactive` (returns VS Code Remote-SSH URI & `srun --jobid --overlap` attach command), and `experiment`.",
        "   - **Code & File Staging**: Use `slurm_stage_files(files=[{path, content}])` to upload scripts/configs once into Hub's content-addressed cache (returning per-file `md5` verification hashes and a reusable `stage_id`), or pass `inline_files` (and optional `stage_target_dir`) directly to `slurm_submit_job` so local and cloud compute nodes automatically pull and verify files before execution.",
        "   - **Enroot + Pyxis Containers (Bare-Metal Linux Nodes)**: Call `slurm_container_images` to inspect which nodes support Enroot+Pyxis (`supportedNodes` vs `unsupportedNodes`), browse cached local `.sqsh` images and curated presets (`nvcr.io/nvidia/pytorch:25.01-py3`, `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, `vllm/vllm-openai:latest`, `nvidia/cuda:12.4.1-devel-ubuntu22.04`, `python:3.12-slim`), or call `slurm_import_container_image(image=...)` to pre-cache an OCI image as a local `.sqsh` via a lightweight CPU Slurm job. Pass `container_image` (plus optional `container_mounts`, `container_workdir`, `container_writable`, `container_remap_root`, `container_name`, `container_save`, `container_mount_home`) to `slurm_submit_job`. Staging (`stage_id`/`inline_files`) composes seamlessly with `container_image` (host extracts & verifies the stage bundle, then bind-mounts it read-write into the Enroot container). Note: nested cloud containers (`zone-cloud`) and Windows/WSL2 nodes do not support Enroot+Pyxis and fail fast with `CONTAINER_UNSUPPORTED_ON_NODE`.",
        "   - **Parameter Casing**: All MCP tools accept both canonical `snake_case` and `camelCase` parameter names (for example `stageId`/`stage_id`, `stageTargetDir`/`stage_target_dir`, `containerImage`/`container_image`).",
        "3. Monitor, modify, and wait cleanly without wasteful polling loops:",
        "   - Call `slurm_jobs` to inspect active jobs alongside per-job live GPU telemetry (`gpuSmPct`, `gpuPowerW`) and self-reported progress/metrics.",
        "   - Call `slurm_update_job(job_id, ...)` to adjust `nodelist`, `candidate_nodes`, `exclude_nodes`, `partition`, `time_limit`, or `comment` on a `PENDING` job in place without losing queue priority.",
        "   - Call `slurm_wait_jobs(job_ids, timeout_seconds?, poll_interval_seconds?, mode='any'|'all')` to block server-side until a job completes instead of sleeping and polling.",
        "   - Use `slurm_job_logs(job_id, lines=200, stream='stdout')` to inspect live or post-completion output without SSHing manually.",
        "",
        "## Hardware-Fault, Availability Threshold & Single-GPU Drain Protection",
        "",
        "- Statically excluded GPUs (`excluded: true`, `hardware_fault`) are **never** schedulable and must never be counted as free capacity.",
        "- External-process free-VRAM & compute availability threshold (default: free VRAM >= 16 GiB, or >= 75% on GPUs with <= 16 GiB total VRAM, and per-process `nvidia-smi pmon` SM <= 5% / MEM <= 5% — device-level NVML `GPU-Util` and `POWER` are never used): GPUs with a light external process verified by healthy `pmon` telemetry that satisfy this threshold are marked `external_light` (`lightOccupied: true`), are **not** drained by Drain Guard, and remain schedulable by Slurm, while `rexp-preemptd` keeps them `DISABLED` and never borrows them. Occupied GPUs without healthy `pmon` readings fail closed to `external`.",
        "- GPUs drained by `external_process:` protect active non-Slurm workloads whose free VRAM or per-process `pmon` SM/MEM activity violates the availability threshold; do **not** resume them manually.",
        "- GPUs drained with `manual_exclude:` or `hardware_fault:` are protected from automatic recovery; `slurm_resume_gpu` refuses resuming `hardware_fault` unless an admin explicitly passes `force: true`.",
        "- Physical GPU indices may differ from Slurm GRES indices on nodes with excluded GPUs; default `index_space=\"physical\"` translates transparently.",
        "",
        "## Mandatory Safety Redlines",
        "",
        "- **NO unconfirmed destructive cancellation**: `slurm_cancel_job` allows cancelling your own `PENDING` (queued) jobs directly without `confirm: true`, but cancelling any `RUNNING` job or another user's job — as well as `preemption_cancel_borrow`, `scnet_hpc_cancel`, `zone_storage_reset`, and `cloud_slurm_detach` — strictly enforces `confirm: true`; always ask the user for explicit confirmation first.",
        "- **NO destructive cloud instance actions via MCP**: Cloud instance `release` and power control are intentionally excluded from MCP (`cloud_instances`, `cloud_wallet`, `scnet_hpc_queues`, `scnet_hpc_jobs`, and `scnet_efile_ls` are read-only; `scnet_hpc_submit` enforces the BW1000 `ppn >= 15` cgroup OOM guard).",
        "- **Role boundaries**: Under `forward-auth`, `viewer` accounts may only invoke read-only tools; write tools require non-viewer roles; single-GPU Drain/Resume require `admin`.",
        "- **Zero secret / private-IP leakage**: Never write RFC1918 private IPs, SSH keys, or cloud API tokens into code, logs, or prompts.",
        "",
        "## Transparent GPU Borrowing (Event-Driven Preemption)",
        "",
        "- Use `preemption_status()` to inspect preemption-enabled nodes, per-GPU lending state, host `MemAvailable`, and active/frozen borrow jobs.",
        "- Use `preemption_submit_borrow(name, command, ...)` for single-GPU workloads that can transparently pause via `cuda-checkpoint` when a Slurm Owner invokes CUDA (strictly event-driven return, never proactive eviction).",
        "- Use `preemption_cancel_borrow(borrow_id, confirm=True)` to safely terminate a borrow job with NVIDIA `#53` suspend-before-kill protection.",
        "",
        "## Zone Shared Storage & Offline Model Loading (`HF_HUB_OFFLINE=1`)",
        "",
        f"- Each compute Zone auto-mounts a shared storage directory (default {_escape_md_table_code(default_zone_mount)}, holding models, datasets, checkpoints, and general shared data). Before submitting jobs, call `zone_storage_info(zone?)` to check live mount health and top-level contents in your target Zone.",
        "- **Always prefer offline loading inside compute jobs**: pass `extra_env: {\"HF_HUB_OFFLINE\": \"1\", \"TRANSFORMERS_OFFLINE\": \"1\"}` and load weights/datasets directly from the Zone's shared mount path (`REXP_ZONE_SHARED_DIR`) instead of downloading from Hugging Face Hub at runtime.",
        "",
    ])

    if zone_storage_list:
        lines.extend([
            "| Zone | Shared Mount Path | Mount Health | Top-Level Contents (1-level) |",
            "|---|---|---|---|",
        ])
        for zs in zone_storage_list:
            z_id = _escape_md_table_code(zs.get("zone") or "-")
            z_path = _escape_md_table_code(zs.get("mountPath") or default_zone_mount)
            z_health = _escape_md_table_code(zs.get("health") or "unmounted")
            z_entries = list(zs.get("entries") or [])
            if z_entries:
                shown = [
                    _escape_md_table_code(f"{e.get('name', '')}{'/' if e.get('kind') == 'dir' else ''}")
                    for e in z_entries[:15]
                    if e.get("name")
                ]
                extra = int(zs.get("entryCount") or len(z_entries)) - len(shown)
                content_str = ", ".join(shown) + (f" (+{extra} more)" if extra > 0 else "")
            else:
                content_str = "_empty or not mounted_"
            lines.append(f"| {z_id} | {z_path} | {z_health} | {content_str} |")
        lines.append("")
    else:
        lines.extend([
            f"- Default shared mount path: {_escape_md_table_code(default_zone_mount)} (call `zone_storage_info` for live status).",
            "",
        ])

    _tool_skill_notes: dict[str, str] = {
        "slurm_cancel_job": "own `PENDING` direct; `confirm: true` required for `RUNNING` or others' jobs",
        "preemption_cancel_borrow": "`confirm: true` required",
        "scnet_hpc_submit": "BW1000 `ppn >= 15` OOM guard",
        "scnet_hpc_cancel": "`confirm: true` required",
        "zone_storage_reset": "`confirm: true` required",
        "cloud_slurm_detach": "`confirm: true` required",
    }

    def _format_tool_group(access_level: str) -> str:
        items: list[str] = []
        for spec in MCP_TOOL_SPECS:
            if spec.get("access") != access_level:
                continue
            tname = str(spec["name"])
            note = _tool_skill_notes.get(tname)
            items.append(f"`{tname}` ({note})" if note else f"`{tname}`")
        return ", ".join(items) if items else "_none_"

    lines.extend([
        f"## Available MCP Tools ({len(MCP_TOOL_SPECS)})",
        "",
        f"- **Read-Only (`viewer`+)**: {_format_tool_group('read')}",
        f"- **Write (non-`viewer`)**: {_format_tool_group('write')}",
        f"- **Admin (`admin` only)**: {_format_tool_group('admin')}",
        "",
    ])

    markdown = _sanitize_skill_text("\n".join(lines))
    summary = {
        "schedulerAvailable": bool(caps.get("available")),
        "partitions": partitions,
        "gpuTypes": gpu_types,
        "availableGpuTypes": agg_avail_types,
        "features": {
            "all": list(features_obj.get("all") or []),
            "precision": precision,
            "interconnect": interconnect,
            "vram": vram_feats,
            "zones": zones,
        },
        "zoneStorage": [
            {
                "zone": str(zs.get("zone") or ""),
                "mountPath": str(zs.get("mountPath") or default_zone_mount),
                "health": str(zs.get("health") or "unmounted"),
                "mounted": bool(zs.get("mounted")),
                "entryCount": int(zs.get("entryCount") or 0),
                "hfOffline": bool(zs.get("hfOffline", True)),
            }
            for zs in zone_storage_list
        ],
        "nodeCount": len(nodes),
        "totalGpus": total_gpus,
        "availableGpus": avail_gpus,
        "toolsCount": len(MCP_TOOL_SPECS),
    }
    return markdown, summary


def execute_mcp_tool(
    router: Any,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    user: Any,
    *,
    validate_args: bool = False,
    ctx: Any = None,
    meta: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute one unified Open Micro-Kernel MCP tool against `router` with strict RBAC & guardrails."""
    spec = _TOOLS_BY_NAME.get(tool_name)
    if spec is None:
        return _tool_result({"ok": False, "code": "UNKNOWN_TOOL", "error": f"Unknown tool: {tool_name}"}, is_error=True)

    raw_args_dict = dict(arguments) if isinstance(arguments, Mapping) else {}
    if validate_args:
        validated_args, validation_err = validate_mcp_tool_arguments(tool_name, raw_args_dict)
        if validation_err is not None or validated_args is None:
            return _tool_result({"ok": False, "code": "INVALID_PARAMS", "error": validation_err or "Invalid arguments"}, is_error=True)
        args_dict = validated_args
    else:
        args_dict, norm_err = normalize_tool_arguments(spec, raw_args_dict)
        if norm_err is not None:
            return _tool_result({"ok": False, "code": "INVALID_PARAMS", "error": norm_err}, is_error=True)

    if user is None:
        return _tool_result({"ok": False, "code": "UNAUTHORIZED", "error": "Unauthorized"}, is_error=True)

    role = getattr(user, "role", "viewer")
    access = spec["access"]
    if access == "write" and role not in ("writer", "admin"):
        return _tool_result(
            {"ok": False, "code": "FORBIDDEN", "error": f"Write access denied for {role} role on tool '{tool_name}'"},
            is_error=True,
        )
    if access == "admin" and role != "admin":
        return _tool_result(
            {"ok": False, "code": "FORBIDDEN", "error": f"Admin role required for tool '{tool_name}'"},
            is_error=True,
        )

    fwd_meta = dict(meta) if isinstance(meta, Mapping) else None
    fwd_headers = dict(headers) if isinstance(headers, Mapping) else {}

    def _dispatch_internal(
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> Any:
        handled, payload = router.dispatch(
            method,
            path,
            query=query,
            body=dict(body) if body is not None else {},
            headers=fwd_headers,
            user=user,
            meta=fwd_meta,
        )
        if not handled:
            raise RouteError(503, f"Internal module route unavailable: {method} {path}", code="MODULE_UNAVAILABLE")
        return payload

    try:
        if tool_name == "monitor_snapshot":
            query: dict[str, str] | None = None
            if args_dict.get("min_free_vram_gb") is not None:
                query = {"min_free_vram_gb": str(args_dict["min_free_vram_gb"])}
            data = _dispatch_internal("GET", "/api/plugins/monitor/snapshot", query=query)
            return _tool_result(data, is_error=False)

        if tool_name == "node_health_check":
            node_id = str(args_dict["node_id"]).strip()
            if not _SAFE_NODE_ID_RE.fullmatch(node_id):
                return _tool_result(
                    {"ok": False, "code": "INVALID_NODE_ID", "error": f"Invalid node_id: {node_id!r}"},
                    is_error=True,
                )
            data = _dispatch_internal("POST", f"/api/plugins/health/check/{node_id}", body={})
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_capabilities":
            cap_query: dict[str, str] = {}
            if args_dict.get("min_free_vram_gb") is not None:
                cap_query["min_free_vram_gb"] = str(args_dict["min_free_vram_gb"])
            if args_dict.get("include_env") is True:
                cap_query["includeEnv"] = "1"
            data = _dispatch_internal("GET", "/api/plugins/jobs/capabilities", query=cap_query or None)
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_jobs":
            data = _dispatch_internal("GET", "/api/plugins/jobs/list")
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_history":
            raw_limit = args_dict.get("limit")
            limit = int(raw_limit) if raw_limit is not None else 50
            data = _dispatch_internal(
                "GET",
                "/api/plugins/jobs/history",
                query={"limit": str(limit)},
            )
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_job_logs":
            job_id = validate_job_id(args_dict["job_id"])
            raw_lines = args_dict.get("lines")
            lines = int(raw_lines) if raw_lines is not None else 200
            stream = str(args_dict.get("stream") or "stdout").strip().lower()
            data = _dispatch_internal(
                "GET",
                f"/api/plugins/jobs/{job_id}/logs",
                query={"lines": str(lines), "stream": stream},
            )
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_wait_jobs":
            raw_ids = args_dict.get("job_ids")
            if not isinstance(raw_ids, list) or not (1 <= len(raw_ids) <= 50):
                return _tool_result(
                    {"ok": False, "code": "INVALID_PARAMS", "error": "job_ids must contain 1 to 50 Slurm job IDs"},
                    is_error=True,
                )
            clean_ids = [validate_job_id(str(jid)) for jid in raw_ids]
            wait_body: dict[str, Any] = {"jobIds": clean_ids}
            if args_dict.get("timeout_seconds") is not None:
                wait_body["timeoutSeconds"] = float(args_dict["timeout_seconds"])
            if args_dict.get("poll_interval_seconds") is not None:
                wait_body["pollIntervalSeconds"] = float(args_dict["poll_interval_seconds"])
            if args_dict.get("mode") is not None:
                wait_body["mode"] = str(args_dict["mode"]).strip().lower()
            data = _dispatch_internal("POST", "/api/plugins/jobs/wait", body=wait_body)
            return _tool_result(data, is_error=False)

        if tool_name == "cloud_instances":
            data = _dispatch_internal("GET", "/api/plugins/cloud/instances")
            return _tool_result(data, is_error=False)

        if tool_name == "cloud_wallet":
            provider = str(args_dict["provider"]).strip().lower()
            if provider not in _ALLOWED_CLOUD_PROVIDERS:
                return _tool_result(
                    {"ok": False, "code": "INVALID_PROVIDER", "error": f"Unsupported cloud provider: {provider!r}"},
                    is_error=True,
                )
            data = _dispatch_internal("GET", f"/api/plugins/cloud/{provider}/wallet")
            return _tool_result(data, is_error=False)

        if tool_name == "zone_storage_info":
            q: dict[str, str] = {}
            if args_dict.get("zone") is not None and str(args_dict["zone"]).strip() != "":
                q["zone"] = str(args_dict["zone"]).strip()
            if args_dict.get("refresh") is True:
                q["refresh"] = "1"
            if args_dict.get("subpath") is not None and str(args_dict["subpath"]) != "":
                q["subpath"] = str(args_dict["subpath"])
            data = _dispatch_internal("GET", "/api/plugins/zones/storage", query=q or None)
            return _tool_result(data, is_error=False)

        if tool_name == "zone_storage_update":
            zone_id = str(args_dict.get("zone") or "").strip()
            if not zone_id or "/" in zone_id or "\\" in zone_id:
                return _tool_result(
                    {"ok": False, "code": "INVALID_ZONE", "error": f"Invalid zone identifier: {zone_id!r}"},
                    is_error=True,
                )
            body: dict[str, Any] = {
                "mountPath": args_dict["mount_path"],
                "probeNode": args_dict.get("probe_node"),
                "note": args_dict.get("note"),
            }
            data = _dispatch_internal("PUT", f"/api/plugins/zones/storage/{quote(zone_id, safe='')}", body=body)
            return _tool_result(data, is_error=False)

        if tool_name == "zone_storage_reset":
            if args_dict.get("confirm") is not True:
                return _tool_result(
                    {
                        "ok": False,
                        "code": "CONFIRMATION_REQUIRED",
                        "error": "Refusing to reset zone storage override without explicit confirm=true",
                    },
                    is_error=True,
                )
            zone_id = str(args_dict.get("zone") or "").strip()
            if not zone_id or "/" in zone_id or "\\" in zone_id:
                return _tool_result(
                    {"ok": False, "code": "INVALID_ZONE", "error": f"Invalid zone identifier: {zone_id!r}"},
                    is_error=True,
                )
            data = _dispatch_internal("DELETE", f"/api/plugins/zones/storage/{quote(zone_id, safe='')}")
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_container_images":
            ct_query: dict[str, str] = {}
            if args_dict.get("refresh") is True:
                ct_query["refresh"] = "1"
            data = _dispatch_internal("GET", "/api/plugins/jobs/containers", query=ct_query or None)
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_submit_job":
            job_kind = str(args_dict.get("job_kind") or "command").strip()
            path = "/api/plugins/jobs/interactive" if job_kind == "interactive" else "/api/plugins/jobs/submit"
            data = _dispatch_internal("POST", path, body=args_dict)
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_import_container_image":
            imp_body: dict[str, Any] = {"image": args_dict["image"]}
            if args_dict.get("name") is not None:
                imp_body["name"] = args_dict["name"]
            if args_dict.get("target_dir") is not None:
                imp_body["targetDir"] = args_dict["target_dir"]
            if args_dict.get("node") is not None:
                imp_body["node"] = args_dict["node"]
            if args_dict.get("partition") is not None:
                imp_body["partition"] = args_dict["partition"]
            data = _dispatch_internal("POST", "/api/plugins/jobs/containers/import", body=imp_body)
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_stage_files":
            stage_body: dict[str, Any] = {"files": args_dict["files"]}
            if args_dict.get("label") is not None:
                stage_body["label"] = args_dict["label"]
            if args_dict.get("ttlSeconds") is not None:
                stage_body["ttlSeconds"] = int(args_dict["ttlSeconds"])
            data = _dispatch_internal("POST", "/api/plugins/jobs/stage", body=stage_body)
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_cancel_job":
            job_id = validate_job_id(args_dict["job_id"])
            raw_confirm = args_dict.get("confirm")
            if raw_confirm is not None and not isinstance(raw_confirm, bool):
                return _tool_result(
                    {"ok": False, "code": "INVALID_PARAMS", "error": "Parameter 'confirm' must be a boolean"},
                    is_error=True,
                )
            cancel_body: dict[str, Any] = {} if raw_confirm is True else {"onlyIfOwnPending": True}
            try:
                data = _dispatch_internal("POST", f"/api/plugins/jobs/{job_id}/cancel", body=cancel_body)
            except RouteError as exc:
                if exc.status == 409 and exc.code == "CONFIRMATION_REQUIRED":
                    return _tool_result(
                        {
                            "ok": False,
                            "code": "CONFIRMATION_REQUIRED",
                            "error": exc.message,
                        },
                        is_error=True,
                    )
                raise
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_update_job":
            job_id = validate_job_id(args_dict["job_id"])
            patch_body: dict[str, Any] = {}
            if args_dict.get("nodelist") is not None:
                patch_body["nodelist"] = list(args_dict["nodelist"])
            if args_dict.get("candidate_nodes") is not None:
                patch_body["candidateNodes"] = list(args_dict["candidate_nodes"])
            if args_dict.get("exclude_nodes") is not None:
                patch_body["excludeNodes"] = list(args_dict["exclude_nodes"])
            if args_dict.get("partition") is not None:
                patch_body["partition"] = str(args_dict["partition"]).strip()
            if args_dict.get("time_limit") is not None:
                patch_body["timeLimit"] = str(args_dict["time_limit"]).strip()
            if args_dict.get("comment") is not None:
                patch_body["comment"] = str(args_dict["comment"])
            data = _dispatch_internal("PATCH", f"/api/plugins/jobs/{job_id}", body=patch_body)
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_reserve_node":
            node = validate_slurm_ident(args_dict["node"], label="node")
            reserve_err = validate_slurm_reserve_args(
                args_dict.get("project"),
                args_dict.get("note"),
                args_dict.get("release"),
            )
            if reserve_err is not None:
                return _tool_result(
                    {"ok": False, "code": "INVALID_PARAMS", "error": reserve_err},
                    is_error=True,
                )
            release = args_dict.get("release") is True
            if release:
                data = _dispatch_internal("DELETE", f"/api/plugins/jobs/reservations/{quote(node, safe='')}")
            else:
                project = str(args_dict["project"]).strip()
                res_body: dict[str, Any] = {"project": project}
                if args_dict.get("note") is not None:
                    res_body["note"] = str(args_dict["note"])
                data = _dispatch_internal(
                    "PUT",
                    f"/api/plugins/jobs/reservations/{quote(node, safe='')}",
                    body=res_body,
                )
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_report_job":
            job_id = validate_job_id(args_dict["job_id"])
            payload = {k: v for k, v in args_dict.items() if k != "job_id" and v is not None}
            data = _dispatch_internal("POST", f"/api/plugins/jobs/{job_id}/report", body=payload)
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_drain_gpu":
            node = validate_slurm_ident(args_dict["node"], label="node")
            gpu_index = validate_gpu_index(int(args_dict["gpu_index"]))
            body = {
                "reason": args_dict.get("reason") or "operator_excluded",
                "kind": args_dict.get("kind") or "manual",
                "indexSpace": args_dict.get("index_space") or "physical",
            }
            data = _dispatch_internal(
                "POST",
                f"/api/plugins/jobs/nodes/{node}/gpus/{gpu_index}/drain",
                body=body,
            )
            return _tool_result(data, is_error=False)

        if tool_name == "slurm_resume_gpu":
            node = validate_slurm_ident(args_dict["node"], label="node")
            gpu_index = validate_gpu_index(int(args_dict["gpu_index"]))
            body = {
                "force": bool(args_dict.get("force", False)),
                "indexSpace": args_dict.get("index_space") or "physical",
            }
            data = _dispatch_internal(
                "POST",
                f"/api/plugins/jobs/nodes/{node}/gpus/{gpu_index}/resume",
                body=body,
            )
            return _tool_result(data, is_error=False)

        if tool_name == "preemption_status":
            data = _dispatch_internal("GET", "/api/preemption/status")
            return _tool_result(data, is_error=False)

        if tool_name == "preemption_submit_borrow":
            body = {
                "name": args_dict["name"],
                "command": args_dict["command"],
                "node": args_dict.get("node"),
                "gpuIndex": args_dict.get("gpu_index"),
                "workdir": args_dict.get("workdir"),
                "autoRequeue": args_dict.get("auto_requeue", True),
                "env": args_dict.get("env") or {},
            }
            data = _dispatch_internal("POST", "/api/preemption/borrow", body=body)
            return _tool_result(data, is_error=False)

        if tool_name == "preemption_cancel_borrow":
            if args_dict.get("confirm") is not True:
                return _tool_result(
                    {
                        "ok": False,
                        "code": "CONFIRMATION_REQUIRED",
                        "error": "Refusing to cancel borrow job without explicit confirm=true",
                    },
                    is_error=True,
                )
            bid = str(args_dict["borrow_id"]).strip()
            if not bid or "/" in bid or ".." in bid:
                return _tool_result(
                    {"ok": False, "code": "INVALID_BORROW_ID", "error": f"Invalid borrow_id: {bid!r}"},
                    is_error=True,
                )
            body = {"node": args_dict["node"]} if args_dict.get("node") else {}
            data = _dispatch_internal("POST", f"/api/preemption/borrow/{bid}/cancel", body=body)
            return _tool_result(data, is_error=False)

        if tool_name == "scnet_hpc_queues":
            cl_query: dict[str, str] = {}
            if args_dict.get("clusterId"):
                cl_query["clusterId"] = str(args_dict["clusterId"]).strip()
            clusters_res = _dispatch_internal(
                "GET",
                "/api/plugins/cloud/scnet/hpc/clusters",
                query=cl_query or None,
            )
            if not clusters_res.get("configured"):
                merged_unconf = dict(clusters_res)
                merged_unconf.setdefault("queues", [])
                return _tool_result(merged_unconf, is_error=False)
            if not (clusters_res.get("clusters") or []) and not args_dict.get("jobManagerId"):
                merged_empty = dict(clusters_res)
                merged_empty.setdefault("queues", [])
                return _tool_result(merged_empty, is_error=False)
            q_params: dict[str, str] = {}
            if args_dict.get("clusterId"):
                q_params["clusterId"] = str(args_dict["clusterId"]).strip()
            if args_dict.get("jobManagerId"):
                q_params["jobManagerId"] = str(args_dict["jobManagerId"]).strip()
            queues_res = _dispatch_internal(
                "GET",
                "/api/plugins/cloud/scnet/hpc/queues",
                query=q_params or None,
            )
            merged = dict(queues_res)
            merged.setdefault("regions", clusters_res.get("regions") or [])
            merged.setdefault("clusters", clusters_res.get("clusters") or [])
            return _tool_result(merged, is_error=False)

        if tool_name == "scnet_hpc_jobs":
            q_params = {}
            if args_dict.get("clusterId"):
                q_params["clusterId"] = str(args_dict["clusterId"]).strip()
            if args_dict.get("jobManagerId"):
                q_params["jobManagerId"] = str(args_dict["jobManagerId"]).strip()
            if args_dict.get("limit") is not None:
                q_params["limit"] = str(int(args_dict["limit"]))
            data = _dispatch_internal(
                "GET",
                "/api/plugins/cloud/scnet/hpc/jobs",
                query=q_params or None,
            )
            return _tool_result(data, is_error=False)

        if tool_name == "scnet_hpc_submit":
            data = _dispatch_internal("POST", "/api/plugins/cloud/scnet/hpc/jobs/submit", body=args_dict)
            return _tool_result(data, is_error=False)

        if tool_name == "scnet_hpc_cancel":
            if args_dict.get("confirm") is not True:
                return _tool_result(
                    {
                        "ok": False,
                        "code": "CONFIRMATION_REQUIRED",
                        "error": "Refusing to cancel SCNet HPC job without explicit confirm=true",
                    },
                    is_error=True,
                )
            jid = str(args_dict["jobId"]).strip()
            if not jid or "/" in jid or ".." in jid:
                return _tool_result(
                    {"ok": False, "code": "INVALID_PARAMETER", "error": f"Invalid jobId: {jid!r}"},
                    is_error=True,
                )
            cancel_body: dict[str, Any] = {
                "clusterId": args_dict["clusterId"],
                "confirm": True,
            }
            if args_dict.get("jobManagerId"):
                cancel_body["jobManagerId"] = args_dict["jobManagerId"]
            data = _dispatch_internal(
                "POST",
                f"/api/plugins/cloud/scnet/hpc/jobs/{quote(jid, safe='')}/cancel",
                body=cancel_body,
            )
            return _tool_result(data, is_error=False)

        if tool_name == "scnet_efile_ls":
            q_params = {"clusterId": str(args_dict["clusterId"]).strip()}
            if args_dict.get("path"):
                q_params["path"] = str(args_dict["path"]).strip()
            data = _dispatch_internal("GET", "/api/plugins/cloud/scnet/efile/ls", query=q_params)
            return _tool_result(data, is_error=False)

        if tool_name == "cloud_slurm_attach":
            provider = str(args_dict["provider"]).strip().lower()
            if provider not in _ALLOWED_CLOUD_PROVIDERS:
                return _tool_result(
                    {"ok": False, "code": "INVALID_PROVIDER", "error": f"Unsupported cloud provider: {provider!r}"},
                    is_error=True,
                )
            inst_id = str(args_dict["instance_id"]).strip()
            if not inst_id or "/" in inst_id or "\\" in inst_id or ".." in inst_id:
                return _tool_result(
                    {"ok": False, "code": "INVALID_PARAMETER", "error": f"Invalid instance_id: {inst_id!r}"},
                    is_error=True,
                )
            attach_body: dict[str, Any] = {}
            key_map = (
                ("node_name", "nodeName"),
                ("partition", "partition"),
                ("gpu_type", "gpuType"),
                ("gpu_count", "gpuCount"),
                ("jump_host", "jumpHost"),
                ("ssh_key", "sshKey"),
                ("host", "host"),
                ("port", "port"),
                ("user", "user"),
            )
            for src_k, dst_k in key_map:
                if args_dict.get(src_k) is not None:
                    attach_body[dst_k] = args_dict[src_k]
            data = _dispatch_internal(
                "POST",
                f"/api/plugins/cloud/{provider}/instances/{quote(inst_id, safe='')}/slurm-attach",
                body=attach_body,
            )
            return _tool_result(data, is_error=False)

        if tool_name == "cloud_slurm_detach":
            if args_dict.get("confirm") is not True:
                return _tool_result(
                    {
                        "ok": False,
                        "code": "CONFIRMATION_REQUIRED",
                        "error": "Refusing to detach cloud instance from Slurm without explicit confirm=true",
                    },
                    is_error=True,
                )
            provider = str(args_dict["provider"]).strip().lower()
            if provider not in _ALLOWED_CLOUD_PROVIDERS:
                return _tool_result(
                    {"ok": False, "code": "INVALID_PROVIDER", "error": f"Unsupported cloud provider: {provider!r}"},
                    is_error=True,
                )
            inst_id = str(args_dict["instance_id"]).strip()
            if not inst_id or "/" in inst_id or "\\" in inst_id or ".." in inst_id:
                return _tool_result(
                    {"ok": False, "code": "INVALID_PARAMETER", "error": f"Invalid instance_id: {inst_id!r}"},
                    is_error=True,
                )
            data = _dispatch_internal(
                "POST",
                f"/api/plugins/cloud/{provider}/instances/{quote(inst_id, safe='')}/slurm-detach",
                body={"confirm": True},
            )
            return _tool_result(data, is_error=False)

        return _tool_result({"ok": False, "code": "UNKNOWN_TOOL", "error": f"Unknown tool: {tool_name}"}, is_error=True)
    except RouteError as exc:
        return _tool_result(
            {"ok": False, "code": exc.code, "error": exc.message, "status": exc.status},
            is_error=True,
        )
    except (ValueError, KeyError) as exc:
        return _tool_result({"ok": False, "code": "INVALID_ARGUMENT", "error": str(exc)}, is_error=True)
    except Exception as exc:
        return _tool_result({"ok": False, "code": "TOOL_ERROR", "error": str(exc)}, is_error=True)


class AiMcpModulePlugin:
    id = "ai-mcp"
    name = "AI Integration & Streamable HTTP MCP"
    version = "0.2.0"
    description = "原生 Streamable HTTP MCP (2025-03-26/2025-06-18) 服务端、动态集群 SKILL.md 与 AI 客户端接入配置。"

    def __init__(self, *, session_ttl_s: float = _SESSION_TTL_S) -> None:
        self._sessions_lock = threading.Lock()
        self._sessions: dict[str, float] = {}
        self._session_ttl_s = max(1.0, float(session_ttl_s))

    def _purge_expired_sessions_locked(self, now: float) -> None:
        cutoff = now - self._session_ttl_s
        expired = [sid for sid, ts in self._sessions.items() if ts < cutoff]
        for sid in expired:
            self._sessions.pop(sid, None)

    def _create_session(self) -> str:
        sid = uuid.uuid4().hex
        now = time.time()
        with self._sessions_lock:
            self._purge_expired_sessions_locked(now)
            if len(self._sessions) >= _MAX_SESSIONS:
                oldest = min(self._sessions.items(), key=lambda kv: kv[1])[0]
                self._sessions.pop(oldest, None)
            self._sessions[sid] = now
        return sid

    def _touch_session(self, sid: str | None) -> str | None:
        if not sid:
            return None
        clean = str(sid).strip()
        if not clean:
            return None
        now = time.time()
        with self._sessions_lock:
            self._purge_expired_sessions_locked(now)
            if clean in self._sessions:
                self._sessions[clean] = now
                return clean
        return None

    def _delete_session(self, sid: str | None) -> bool:
        if not sid:
            return False
        clean = str(sid).strip()
        if not clean:
            return False
        now = time.time()
        with self._sessions_lock:
            self._purge_expired_sessions_locked(now)
            return self._sessions.pop(clean, None) is not None

    def register_routes(self, router: Any, ctx: Any) -> None:
        def _dispatch_internal(
            method: str,
            path: str,
            *,
            user: Any,
            query: Mapping[str, str] | None = None,
            body: Mapping[str, Any] | None = None,
        ) -> Any:
            handled, payload = router.dispatch(
                method,
                path,
                query=query,
                body=dict(body) if body is not None else {},
                headers={},
                user=user,
            )
            if not handled:
                raise RouteError(503, f"Internal module route unavailable: {method} {path}", code="MODULE_UNAVAILABLE")
            return payload

        def _execute_tool(
            tool_name: str,
            arguments: dict[str, Any],
            user: Any,
            *,
            meta: Mapping[str, Any] | None = None,
            headers: Mapping[str, str] | None = None,
        ) -> dict[str, Any]:
            return execute_mcp_tool(
                router,
                tool_name,
                arguments,
                user,
                validate_args=False,
                ctx=ctx,
                meta=meta,
                headers=headers,
            )

        def _handle_single_rpc(
            msg: Any,
            *,
            user: Any,
            incoming_sid: str | None,
            meta: Mapping[str, Any] | None = None,
            headers: Mapping[str, str] | None = None,
        ) -> tuple[dict[str, Any] | None, str | None, bool]:
            """Process one JSON-RPC 2.0 object.

            Returns `(response_dict_or_None_for_202, new_session_id, is_bad_request)`.
            """
            if not isinstance(msg, dict):
                return _jsonrpc_err(None, JSONRPC_INVALID_REQUEST, "JSON-RPC message must be an object"), None, True

            has_id = "id" in msg
            req_id = msg.get("id")
            if msg.get("jsonrpc") != "2.0":
                return _jsonrpc_err(req_id if has_id else None, JSONRPC_INVALID_REQUEST, "Invalid jsonrpc version; expected '2.0'"), None, True

            # Accept JSON-RPC response objects from clients (result/error without method) with 202
            if "method" not in msg and ("result" in msg or "error" in msg):
                return None, None, False

            # Reject explicit `"id": null` on JSON-RPC requests per MCP spec
            if has_id and (req_id is None or isinstance(req_id, bool) or not isinstance(req_id, (str, int))):
                return _jsonrpc_err(None, JSONRPC_INVALID_REQUEST, "JSON-RPC 'id' must be a non-null string or integer"), None, True

            method = msg.get("method")
            if not isinstance(method, str) or not method.strip():
                return _jsonrpc_err(req_id if has_id else None, JSONRPC_INVALID_REQUEST, "Missing or invalid 'method'"), None, True

            params = msg.get("params")
            if params is not None and not isinstance(params, dict):
                if not has_id:
                    return None, None, False
                return _jsonrpc_err(req_id, JSONRPC_INVALID_PARAMS, "'params' must be an object"), None, False
            params_dict: dict[str, Any] = params or {}

            # Notifications (no "id" member): accept with 202 and empty body
            if not has_id:
                return None, None, False

            if method == "initialize":
                sid = self._create_session()
                client_proto = str(params_dict.get("protocolVersion") or "").strip()
                negotiated = client_proto if client_proto in SUPPORTED_MCP_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION
                return (
                    _jsonrpc_ok(
                        req_id,
                        {
                            "protocolVersion": negotiated,
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {
                                "name": MCP_SERVER_NAME,
                                "version": __version__,
                            },
                        },
                    ),
                    sid,
                    False,
                )

            if method == "ping":
                return _jsonrpc_ok(req_id, {}), None, False

            if method == "tools/list":
                tools_payload = [
                    {
                        "name": spec["name"],
                        "description": spec["description"],
                        "inputSchema": get_mcp_tool_input_schema(spec["name"]),
                        "annotations": dict(spec.get("annotations") or {}),
                    }
                    for spec in MCP_TOOL_SPECS
                ]
                return _jsonrpc_ok(req_id, {"tools": tools_payload}), None, False

            if method == "tools/call":
                tool_name = params_dict.get("name")
                if not isinstance(tool_name, str) or not tool_name.strip():
                    return _jsonrpc_err(req_id, JSONRPC_INVALID_PARAMS, "Missing required param 'name'"), None, False
                raw_args = params_dict.get("arguments")
                if raw_args is not None and not isinstance(raw_args, dict):
                    return _jsonrpc_err(req_id, JSONRPC_INVALID_PARAMS, "'arguments' must be an object"), None, False

                normalized_args, validation_err = validate_mcp_tool_arguments(tool_name, raw_args or {})
                if validation_err is not None or normalized_args is None:
                    return _jsonrpc_err(req_id, JSONRPC_INVALID_PARAMS, validation_err or "Invalid arguments"), None, False

                call_result = _execute_tool(tool_name, normalized_args, user, meta=meta, headers=headers)
                return _jsonrpc_ok(req_id, call_result), None, False

            return _jsonrpc_err(req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}"), None, False

        def mcp_post(req: dict[str, Any]) -> HttpResponse:
            raw_body = req.get("raw_body")
            if raw_body is not None:
                if not raw_body.strip():
                    return HttpResponse(
                        status=400,
                        body=_jsonrpc_err(None, JSONRPC_PARSE_ERROR, "Empty JSON-RPC request body"),
                    )
                try:
                    parsed = json.loads(
                        raw_body.decode("utf-8"),
                        parse_constant=_reject_json_constant,
                        parse_float=_reject_non_finite_float,
                    )
                except (UnicodeDecodeError, ValueError) as exc:
                    return HttpResponse(
                        status=400,
                        body=_jsonrpc_err(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc}"),
                    )
            else:
                parsed = req.get("body")
                if _contains_non_finite_float(parsed):
                    return HttpResponse(
                        status=400,
                        body=_jsonrpc_err(None, JSONRPC_PARSE_ERROR, "Parse error: Non-finite JSON number not allowed"),
                    )

            if isinstance(parsed, list):
                if not parsed:
                    return HttpResponse(
                        status=400,
                        body=_jsonrpc_err(None, JSONRPC_INVALID_REQUEST, "Empty JSON-RPC batch"),
                    )
                if len(parsed) > _MAX_BATCH_SIZE:
                    return HttpResponse(
                        status=400,
                        body=_jsonrpc_err(
                            None,
                            JSONRPC_INVALID_REQUEST,
                            f"JSON-RPC batch size exceeds maximum ({_MAX_BATCH_SIZE})",
                        ),
                    )

            incoming_sid = str(req["headers"].get("mcp-session-id") or "").strip()
            is_initialize = (
                isinstance(parsed, dict) and parsed.get("method") == "initialize"
            ) or (
                isinstance(parsed, list)
                and len(parsed) > 0
                and all(isinstance(item, dict) and item.get("method") == "initialize" for item in parsed)
            )
            active_sid = self._touch_session(incoming_sid)
            if incoming_sid and not is_initialize and active_sid is None:
                return HttpResponse(
                    status=404,
                    body=err_envelope(
                        "SESSION_NOT_FOUND",
                        "Unknown or expired Mcp-Session-Id",
                        status=404,
                    ),
                )
            user = req.get("user")
            req_meta = req.get("meta") if isinstance(req.get("meta"), Mapping) else None
            req_headers = req.get("headers") if isinstance(req.get("headers"), Mapping) else None

            if isinstance(parsed, list):
                responses: list[dict[str, Any]] = []
                issued_sid: str | None = None
                for item in parsed:
                    resp_obj, new_sid, _ = _handle_single_rpc(
                        item,
                        user=user,
                        incoming_sid=active_sid,
                        meta=req_meta,
                        headers=req_headers,
                    )
                    if new_sid:
                        issued_sid = new_sid
                    if resp_obj is not None:
                        responses.append(resp_obj)
                hdrs: dict[str, str] = {}
                eff_sid = issued_sid or active_sid
                if eff_sid:
                    hdrs["Mcp-Session-Id"] = eff_sid
                if not responses:
                    return HttpResponse(status=202, body=b"", content_type="", headers=hdrs)
                return HttpResponse(status=200, body=responses, headers=hdrs)

            resp_obj, new_sid, is_bad_req = _handle_single_rpc(
                parsed,
                user=user,
                incoming_sid=active_sid,
                meta=req_meta,
                headers=req_headers,
            )
            hdrs = {}
            eff_sid = new_sid or active_sid
            if eff_sid:
                hdrs["Mcp-Session-Id"] = eff_sid
            if resp_obj is None:
                return HttpResponse(status=202, body=b"", content_type="", headers=hdrs)
            return HttpResponse(status=400 if is_bad_req else 200, body=resp_obj, headers=hdrs)

        def mcp_method_not_allowed(_req: dict[str, Any]) -> HttpResponse:
            return HttpResponse(
                status=405,
                body=err_envelope(
                    "METHOD_NOT_ALLOWED",
                    "MCP Streamable HTTP endpoint accepts POST (JSON-RPC) and DELETE (close session)",
                    status=405,
                ),
                headers={"Allow": "POST, DELETE"},
            )

        def mcp_delete(req: dict[str, Any]) -> HttpResponse:
            incoming_sid = str(req["headers"].get("mcp-session-id") or "").strip()
            if incoming_sid and not self._delete_session(incoming_sid):
                return HttpResponse(
                    status=404,
                    body=err_envelope(
                        "SESSION_NOT_FOUND",
                        "Unknown or expired Mcp-Session-Id",
                        status=404,
                    ),
                )
            return HttpResponse(status=204, body=b"", content_type="")

        def get_ai_skill(req: dict[str, Any]) -> HttpResponse | dict[str, Any]:
            try:
                caps = _dispatch_internal("GET", "/api/plugins/jobs/capabilities", user=req.get("user"))
            except Exception:
                caps = {
                    "available": False,
                    "partitions": [],
                    "gpuTypes": [],
                    "features": {"all": [], "precision": [], "interconnect": [], "vram": [], "zones": []},
                    "nodes": [],
                }
            try:
                zone_storage = _dispatch_internal("GET", "/api/plugins/zones/storage", user=req.get("user"))
            except Exception:
                zone_storage = None
            generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            markdown, summary = _render_dynamic_skill_markdown(
                caps,
                generated_at=generated_at,
                zone_storage=zone_storage,
            )

            fmt = str(req["query"].get("format") or "").strip().lower()
            accept = str(req["headers"].get("accept") or "").lower()
            want_json = fmt == "json" or (fmt not in ("markdown", "md") and "application/json" in accept and "text/markdown" not in accept)
            if want_json:
                return {
                    "markdown": markdown,
                    "version": __version__,
                    "generatedAt": generated_at,
                    "capabilitiesSummary": summary,
                }
            return HttpResponse(
                status=200,
                body=markdown.encode("utf-8"),
                content_type="text/markdown; charset=utf-8",
            )

        def get_ai_config(req: dict[str, Any]) -> dict[str, Any]:
            base_url = resolve_public_base_url(req["headers"], req.get("meta"))
            mcp_url = f"{base_url}/mcp"
            skill_url = f"{base_url}/api/ai/skill"
            active_auth_id = str(getattr(ctx.host, "active_auth_id", "none") or "none").strip().lower()
            auth_required = active_auth_id != "none"
            if auth_required:
                agy_obj = {
                    "mcpServers": {
                        "rexp": {
                            "url": mcp_url,
                            "headers": {
                                "Authorization": "Bearer <YOUR_REXP_API_KEY>",
                            },
                        }
                    }
                }
                claude_cmd = (
                    f"claude mcp add --transport http rexp {shlex.quote(mcp_url)} "
                    '--header "Authorization: Bearer <YOUR_REXP_API_KEY>"'
                )
                codex_cmd = (
                    "# Export your personal API key (sent as Authorization: Bearer <YOUR_REXP_API_KEY>)\n"
                    "export REXP_API_KEY='<YOUR_REXP_API_KEY>'\n"
                    f"codex mcp add rexp --url {shlex.quote(mcp_url)} --bearer-token-env-var REXP_API_KEY"
                )
                skill_cmd = (
                    "mkdir -p ~/.claude/skills/rexp-cluster && "
                    'curl -fsSL -H "Authorization: Bearer <YOUR_REXP_API_KEY>" '
                    f"{shlex.quote(skill_url)} -o ~/.claude/skills/rexp-cluster/SKILL.md"
                )
            else:
                agy_obj = {"mcpServers": {"rexp": {"url": mcp_url}}}
                claude_cmd = f"claude mcp add --transport http rexp {shlex.quote(mcp_url)}"
                codex_cmd = f"codex mcp add rexp --url {shlex.quote(mcp_url)}"
                skill_cmd = (
                    "mkdir -p ~/.claude/skills/rexp-cluster && "
                    f"curl -fsSL {shlex.quote(skill_url)} -o ~/.claude/skills/rexp-cluster/SKILL.md"
                )
            agy_snippet = json.dumps(
                agy_obj,
                indent=2,
                ensure_ascii=False,
            )
            return {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "supportedProtocolVersions": list(SUPPORTED_MCP_PROTOCOL_VERSIONS),
                "serverName": MCP_SERVER_NAME,
                "serverVersion": __version__,
                "authRequired": auth_required,
                "baseUrl": base_url,
                "mcpUrl": mcp_url,
                "skillUrl": skill_url,
                "toolsCount": len(MCP_TOOL_SPECS),
                "tools": [
                    {
                        "name": spec["name"],
                        "access": spec["access"],
                        "requiredRole": spec["requiredRole"],
                        "description": spec["summary"],
                        "annotations": dict(spec.get("annotations") or {}),
                    }
                    for spec in MCP_TOOL_SPECS
                ],
                "clients": {
                    "claude": claude_cmd,
                    "codex": codex_cmd,
                    "agy": agy_snippet,
                    "skillInstall": skill_cmd,
                },
            }

        router.post("/mcp", mcp_post)
        router.get("/mcp", mcp_method_not_allowed)
        router.put("/mcp", mcp_method_not_allowed)
        router.patch("/mcp", mcp_method_not_allowed)
        router.delete("/mcp", mcp_delete)
        router.get("/api/ai/skill", get_ai_skill)
        router.get("/api/ai/config", get_ai_config)
