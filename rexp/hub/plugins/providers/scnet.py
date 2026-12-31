"""Lightweight Python stdlib SCNet cloud provider (aligned with scnet-rent/references/api.md).

Implements AK/SK HMAC-SHA256 signing (`accessKey`, `timestamp`, `user` compact JSON),
regional token caching with `expireTime` (ms), `/ac/openapi/v2/center` discovery,
and Notebook list/detail/start/stop/release. Never hardcodes or logs AK/SK/tokens!
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
import copy
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import quote, urlencode, urlsplit

from rexp.hub.kernel.contracts import num_or_null
from rexp.hub.plugins.providers._http import (
    DEFAULT_IDEMPOTENT_RETRIES,
    DEFAULT_RETRY_BACKOFF_S,
    http_json_request,
    validate_http_url,
)

SCNET_API = "https://api.scnet.cn"
SCNET_WWW = "https://www.scnet.cn"
_MAX_PAGES = 50
_STATUS_ALIASES = {
    "init": "initializing",
    "initializing": "initializing",
    "image_pulling": "pulling",
    "imagepulling": "pulling",
    "pulling_image": "pulling",
    "pulling": "pulling",
    "wait": "waiting",
    "waiting": "waiting",
    "queued": "waiting",
}


def _int_or_default(value: Any, default: int = 0) -> int:
    num = num_or_null(value)
    return int(num) if num is not None else default


def _first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping:
            val = mapping[key]
            if val is not None and val != "":
                return val
    return None


def _non_neg(raw_val: Any) -> Any:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, str):
        stripped = raw_val.strip()
        if not stripped:
            return None
        val_for_num: Any = stripped
    else:
        val_for_num = raw_val
    try:
        iv = int(val_for_num)
    except (TypeError, ValueError):
        try:
            fv = float(val_for_num)
        except (TypeError, ValueError):
            return val_for_num if isinstance(raw_val, str) else raw_val
        return raw_val if (math.isfinite(fv) and fv >= 0) else None
    return raw_val if iv >= 0 else None


def _first_non_neg(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping:
            candidate = _non_neg(mapping[key])
            if candidate is not None:
                return candidate
    return None


def _normalize_status(raw: Any) -> str:
    low = str(raw or "").strip().lower()
    if not low:
        return "unknown"
    return _STATUS_ALIASES.get(low, low)
BW1000_MIN_PPN = 15
_BW1000_TOKENS = ("bw1000", "bw-1", "bw1", "kshd", "dcu", "gfx936")
_PROTECTED_GAP_KEYS = frozenset(
    {
        "GAP_PPN",
        "GAP_DCU",
        "GAP_NDCU",
        "GAP_NPROC",
        "GAP_SUBMIT_TYPE",
        "GAP_QUEUE",
        "GAP_NNODE",
        "GAP_WORK_DIR",
        "GAP_STD_OUT_FILE",
        "GAP_STD_ERR_FILE",
        "GAP_ENV_FILE",
    }
)
_HPC_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_HPC_WALLTIME_RE = re.compile(r"^(?:\d{1,3}-)?\d{1,3}:\d{2}(?::\d{2})?$")
_SSH_CMD_RE = re.compile(r"ssh\s+(?:-p\s+(\d+)\s+)?(?:([^@\s]+)@)?([^\s:]+)(?::(\d+))?", re.IGNORECASE)


def _validate_hpc_ident(value: Any, label: str = "identifier") -> str:
    clean = str(value or "").strip()
    if not clean or not _HPC_IDENT_RE.fullmatch(clean):
        raise ValueError(f"Invalid SCNet HPC {label}: {value!r}")
    return clean


def _validate_efile_path(path: Any) -> str:
    clean = str(path or "").strip()
    if not clean or not clean.startswith("/"):
        raise ValueError(f"SCNet efile path must be an absolute path starting with '/': {path!r}")
    if any(ch in clean for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"SCNet efile path contains invalid control characters: {path!r}")
    parts = [p for p in clean.split("/") if p]
    if ".." in parts:
        raise ValueError(f"SCNet efile path must not contain '..' traversal segments: {path!r}")
    return "/" + "/".join(parts) if parts else "/"


def _extra_has_positive_gap_dcu(extra_job_info: Mapping[str, Any] | None) -> bool:
    if not extra_job_info:
        return False
    for raw_k, raw_v in extra_job_info.items():
        if str(raw_k).strip().upper() not in ("GAP_DCU", "GAP_NDCU"):
            continue
        if raw_v is None:
            continue
        s = str(raw_v).strip()
        if not s:
            continue
        try:
            if int(s) > 0:
                return True
        except ValueError:
            return True
    return False


def _infer_scnet_gpu_info(row: Mapping[str, Any]) -> tuple[str, str]:
    """Derive canonical `(gpuName, gpuType)` for an SCNet notebook record (never None)."""
    rg = str(row.get("resourceGroupCode") or "").strip()
    mode = str(row.get("acceleratorMode") or "").strip()
    atype = str(row.get("acceleratorType") or "").strip()
    rg_low = rg.lower()
    mode_low = mode.lower()
    atype_low = atype.lower()
    bw_mode_tokens = ("bw1000", "bw-1000", "bw_1000", "bw-1", "bw1", "gfx936")
    is_bw1000 = (
        "bw" in rg_low
        or any(tok in mode_low for tok in bw_mode_tokens)
        or any(tok in atype_low for tok in bw_mode_tokens)
    )
    if is_bw1000:
        return "Hygon BW1000", "bw1000"
    return (mode or atype or "Hygon DCU"), "dcu"


def _is_bw1000_target(
    queue: str,
    accelerator_type: str | None,
    dcu: int,
    extra_job_info: Mapping[str, Any] | None = None,
) -> bool:
    # Check concrete DCU allocation & BW1000 queue tokens BEFORE honoring accelerator_type="cpu"
    if int(dcu) > 0:
        return True
    if _extra_has_positive_gap_dcu(extra_job_info):
        return True
    q_low = str(queue or "").strip().lower()
    if any(tok in q_low for tok in _BW1000_TOKENS):
        return True
    accel_low = str(accelerator_type or "").strip().lower()
    if any(tok in accel_low for tok in _BW1000_TOKENS):
        return True
    if accel_low in ("cpu", "none", "no-dcu"):
        return False
    return False


def _validate_http_url(url: str) -> str:
    return validate_http_url(url, provider_label="SCNet")


def _strip_url_query(url: str) -> str:
    parsed = urlsplit(str(url or ""))
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}" if parsed.scheme else str(url).split("?", 1)[0]


def sign_scnet_request(access_key: str, secret_key: str, user: str, timestamp: str | int) -> str:
    """Compute SCNet AK/SK HMAC-SHA256 hex signature over compact key-ordered JSON."""
    ts_str = str(timestamp)
    msg = json.dumps(
        {"accessKey": str(access_key), "timestamp": ts_str, "user": str(user)},
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hmac.new(str(secret_key).encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


def _jwt_expire_ms(token: str) -> int:
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return 0
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        return int(payload.get("expireTime") or 0)
    except Exception:
        return 0


def _normalize_scnet_ssh(detail: Mapping[str, Any]) -> dict[str, Any]:
    ssh_url = str(detail.get("sshUrl") or "").strip()
    service_ip = str(detail.get("serviceIp") or "").strip()
    node = str(detail.get("node") or "").strip()
    host = ""
    port = 22
    user = str(detail.get("sshUser") or detail.get("user") or "root").strip() or "root"
    cmd_hint = ""

    if ssh_url:
        m = _SSH_CMD_RE.search(ssh_url)
        if m:
            p1, u1, h1, p2 = m.groups()
            host = h1 or ""
            if u1:
                user = u1
            if p1 and p1.isdigit():
                port = int(p1)
            elif p2 and p2.isdigit():
                port = int(p2)
            cmd_hint = ssh_url
        else:
            parsed = urlsplit(ssh_url if "://" in ssh_url else f"ssh://{ssh_url}")
            if parsed.hostname:
                host = parsed.hostname
                if parsed.port:
                    port = parsed.port
                if parsed.username:
                    user = parsed.username
                cmd_hint = f"ssh -p {port} {user}@{host}" if port != 22 else f"ssh {user}@{host}"
            else:
                cmd_hint = ssh_url

    if not host and service_ip:
        if ":" in service_ip and service_ip.count(":") == 1:
            hp, pp = service_ip.split(":", 1)
            host = hp
            if pp.isdigit():
                port = int(pp)
        else:
            host = service_ip
        cmd_hint = f"ssh -p {port} {user}@{host}" if port != 22 else f"ssh {user}@{host}"

    return {
        "host": host or None,
        "port": port if host else None,
        "user": user if host else None,
        "commandHint": cmd_hint,
        "sshUrl": detail.get("sshUrl"),
        "serviceIp": detail.get("serviceIp"),
        "node": node or None,
        "hasPassword": bool(detail.get("sshPassword")),
    }


def _default_http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout_s: float = 10.0,
    get_retries: int = DEFAULT_IDEMPOTENT_RETRIES,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
    idempotent: bool | None = None,
) -> dict[str, Any]:
    eff_method = str(method or "GET").strip().upper()
    eff_idempotent = (eff_method == "GET") if idempotent is None else bool(idempotent)
    return http_json_request(
        url,
        method=eff_method,
        headers=headers,
        body=body,
        timeout_s=timeout_s,
        idempotent=eff_idempotent,
        retries=get_retries,
        retry_backoff_s=retry_backoff_s,
        provider_label="SCNet",
    )


class SCNetProvider:
    id = "scnet"
    name = "SCNet (国家超算互联网 DCU/HPC)"
    version = "0.2.0"
    description = "国家超算互联网 AK/SK 轻量封装（区域 token、Notebook、HPC/Slurm 作业提交与 efile 文件操作；未配凭据自动降级）。"
    capabilities = {
        "listInstances": True,
        "telemetryGpu": False,
        "telemetryCpu": False,
        "healthCheck": False,
        "market": True,
        "billing": False,
        "create": False,
        "power": True,
        "release": True,
        "nonGpu": False,
        "hpc": True,
        "efile": True,
        "slurmAttachable": True,
    }

    def __init__(
        self,
        *,
        user: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        api_base: str | None = None,
        www_base: str | None = None,
        timeout_s: float = 10.0,
        get_retries: int = 1,
        retry_backoff_s: float = 0.35,
        hpc_clusters_cache_ttl_s: float = 60.0,
        hpc_queues_cache_ttl_s: float = 30.0,
        http_client: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self._explicit_user = user
        self._explicit_ak = access_key
        self._explicit_sk = secret_key
        self._api_base = _validate_http_url(api_base).rstrip("/") if api_base else SCNET_API
        self._www_base = _validate_http_url(www_base).rstrip("/") if www_base else SCNET_WWW
        self.timeout_s = timeout_s
        self.get_retries = max(0, int(get_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._hpc_clusters_cache_ttl_s = max(0.0, float(hpc_clusters_cache_ttl_s))
        self._hpc_queues_cache_ttl_s = max(0.0, float(hpc_queues_cache_ttl_s))
        self._custom_http = http_client is not None
        self._http = http_client or _default_http_json
        self._lock = threading.RLock()
        self._token_fetch_lock = threading.Lock()
        self._cfg: dict[str, Any] = {}
        self._tokens_cache: list[dict[str, Any]] = []
        self._centers_cache: dict[str, dict[str, Any]] = {}
        self._hpc_clusters_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._hpc_queues_cache: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}
        self._region_pool: ThreadPoolExecutor | None = None

    def _get_region_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._region_pool is None:
                self._region_pool = ThreadPoolExecutor(
                    max_workers=4,
                    thread_name_prefix="rexp-scnet-region",
                )
            return self._region_pool

    def _creds(self) -> tuple[str, str, str]:
        with self._lock:
            cfg = dict(self._cfg)
        user = self._explicit_user or str(cfg.get("user") or "") or os.environ.get("SCNET_USER", "").strip()
        ak = self._explicit_ak or str(cfg.get("accessKey") or "") or os.environ.get("SCNET_AK", "").strip()
        sk = self._explicit_sk or str(cfg.get("secretKey") or "") or os.environ.get("SCNET_SK", "").strip()
        return user, ak, sk

    def is_configured(self) -> bool:
        user, ak, sk = self._creds()
        return bool(user and ak and sk)

    def provider_status(self) -> dict[str, Any]:
        configured = self.is_configured()
        return {
            "id": self.id,
            "name": self.name,
            "configured": configured,
            "capabilities": dict(self.capabilities),
            "message": "" if configured else "未配置 SCNET_USER / SCNET_AK / SCNET_SK，已静默待机",
        }

    def _call(
        self,
        url: str,
        *,
        method: str = "GET",
        body: Any = None,
        token: str = "",
        headers: Mapping[str, str] | None = None,
        idempotent: bool | None = None,
        timeout_s: float | None = None,
        retries: int | None = None,
    ) -> Any:
        req_headers: dict[str, str] = {}
        if token:
            req_headers["token"] = token
        if headers:
            req_headers.update(headers)
        eff_timeout = float(self.timeout_s) if timeout_s is None else min(float(self.timeout_s), max(0.05, float(timeout_s)))
        eff_retries = self.get_retries if retries is None else max(0, int(retries))
        if self._custom_http:
            res = self._http(url, method=method, headers=req_headers, body=body, timeout_s=eff_timeout)
        else:
            res = _default_http_json(
                url,
                method=method,
                headers=req_headers,
                body=body,
                timeout_s=eff_timeout,
                get_retries=eff_retries,
                retry_backoff_s=self.retry_backoff_s,
                idempotent=idempotent,
            )
        if str(res.get("code")) != "0":
            raise RuntimeError(f"SCNet {_strip_url_query(url)}: {res.get('code')} {res.get('msg')}")
        return res.get("data")

    def _get_tokens(
        self,
        *,
        timeout_s: float | None = None,
        retries: int | None = None,
    ) -> list[dict[str, Any]]:
        now_ms = int(time.time() * 1000)
        with self._lock:
            has_usable_token = any(bool(c.get("token")) for c in self._tokens_cache)
            if has_usable_token and all(
                (not c.get("token")) or (_jwt_expire_ms(str(c["token"])) - now_ms > 600_000)
                for c in self._tokens_cache
            ):
                return list(self._tokens_cache)

        with self._token_fetch_lock:
            now_ms = int(time.time() * 1000)
            with self._lock:
                has_usable_token = any(bool(c.get("token")) for c in self._tokens_cache)
                if has_usable_token and all(
                    (not c.get("token")) or (_jwt_expire_ms(str(c["token"])) - now_ms > 600_000)
                    for c in self._tokens_cache
                ):
                    return list(self._tokens_cache)

            user, ak, sk = self._creds()
            if not (user and ak and sk):
                return []
            ts = str(int(time.time()))
            sig = sign_scnet_request(ak, sk, user, ts)
            data = self._call(
                f"{self._api_base}/api/user/v3/tokens",
                method="POST",
                headers={"user": user, "accessKey": ak, "signature": sig, "timestamp": ts},
                idempotent=True,
                timeout_s=timeout_s,
                retries=retries,
            )
            fresh = [item for item in data if isinstance(item, Mapping)] if isinstance(data, list) else []
            with self._lock:
                # Only cache if at least one non-empty token was returned
                if any(bool(c.get("token")) for c in fresh):
                    self._tokens_cache = fresh
                else:
                    self._tokens_cache = []
                return list(fresh)

    def list_regions(self) -> list[dict[str, Any]]:
        """Return authorized non-0 SCNet regions without exposing tokens."""
        if not self.is_configured():
            return []
        seen: set[str] = set()
        regions: list[dict[str, Any]] = []
        for item in self._get_tokens():
            cid = str(item.get("clusterId") or "").strip()
            if not cid or cid == "0" or not item.get("token") or cid in seen:
                continue
            seen.add(cid)
            cname = str(item.get("clusterName") or item.get("name") or cid).strip() or cid
            regions.append({"clusterId": cid, "clusterName": cname})
        return regions

    def _region_token(
        self,
        cluster_id: str,
        *,
        timeout_s: float | None = None,
        retries: int | None = None,
    ) -> str:
        for item in self._get_tokens(timeout_s=timeout_s, retries=retries):
            if str(item.get("clusterId")) == str(cluster_id) and item.get("token"):
                return str(item["token"])
        raise RuntimeError(f"SCNet region token unavailable for cluster {cluster_id}")

    def _get_center(
        self,
        cluster_id: str,
        *,
        timeout_s: float | None = None,
        token: str | None = None,
        retries: int | None = None,
    ) -> dict[str, Any]:
        cid = str(cluster_id)
        with self._lock:
            cached = self._centers_cache.get(cid)
            if cached and (time.time() - cached.get("_at", 0)) < 3600:
                return dict(cached)
        eff_token = token or self._region_token(cid, timeout_s=timeout_s, retries=retries)
        data = self._call(
            f"{self._www_base}/ac/openapi/v2/center",
            token=eff_token,
            timeout_s=timeout_s,
            retries=retries,
        ) or {}

        def _pick(items: Any) -> str:
            if not isinstance(items, list) or not items:
                return ""
            for u in items:
                if not isinstance(u, Mapping):
                    continue
                if u.get("enable") is False or str(u.get("enable", "")).strip().lower() == "false":
                    continue
                if u.get("url"):
                    return str(u["url"])
            return ""

        center = {
            "_at": time.time(),
            "name": str(data.get("name") or cid),
            "aiUrl": _pick(data.get("aiUrls")),
            "hpcUrl": _pick(data.get("hpcUrls")),
            "efileUrl": _pick(data.get("efileUrls")),
            "user": data.get("clusterUserInfo") or {},
        }
        with self._lock:
            self._centers_cache[cid] = center
        return dict(center)

    def _ai_base(
        self,
        cluster_id: str,
        *,
        timeout_s: float | None = None,
        token: str | None = None,
        retries: int | None = None,
    ) -> str:
        raw = self._get_center(cluster_id, timeout_s=timeout_s, token=token, retries=retries).get("aiUrl", "").rstrip("/")
        if not raw:
            raise RuntimeError(f"SCNet region {cluster_id} does not expose an enabled aiUrl")
        _validate_http_url(raw)
        if raw.endswith("/ai"):
            raw = raw[:-3]
        return f"{raw}/ai/openapi/v2"

    def _hpc_base(self, cluster_id: str) -> str:
        raw = self._get_center(cluster_id).get("hpcUrl", "").rstrip("/")
        if not raw:
            raise RuntimeError(f"SCNet region {cluster_id} does not expose an enabled hpcUrl")
        _validate_http_url(raw)
        if raw.endswith("/hpc/openapi/v2"):
            return raw
        if raw.endswith("/hpc"):
            raw = raw[:-4]
        return f"{raw}/hpc/openapi/v2"

    def _efile_base(self, cluster_id: str) -> str:
        raw = self._get_center(cluster_id).get("efileUrl", "").rstrip("/")
        if not raw:
            raise RuntimeError(f"SCNet region {cluster_id} does not expose an enabled efileUrl")
        _validate_http_url(raw)
        if raw.endswith("/efile/openapi/v2"):
            return raw
        if raw.endswith("/efile"):
            raw = raw[:-6]
        return f"{raw}/efile/openapi/v2"

    def _cluster_username(self, cluster_id: str) -> str:
        center = self._get_center(cluster_id)
        uinfo = center.get("user") if isinstance(center.get("user"), Mapping) else {}
        for key in ("clusterUserName", "userName", "username", "user"):
            val = str(uinfo.get(key) or "").strip()
            if val:
                return val
        return self._creds()[0]

    def default_efile_home(self, cluster_id: str) -> str:
        """Return the default absolute efile home directory for a configured region."""
        cid = _validate_hpc_ident(cluster_id, "cluster_id")
        if not self.is_configured():
            return "/"
        uname = str(self._cluster_username(cid) or "").strip()
        if uname and "/" not in uname and ".." not in uname and "\x00" not in uname:
            return f"/public/home/{uname}"
        return "/"

    def list_instances(self, *, total_budget_s: float | None = None) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "provider": self.id, "instances": [], "message": "SCNet credentials not configured"}
        eff_budget_s = (
            max(0.1, float(total_budget_s))
            if total_budget_s is not None
            else min(25.0, max(5.0, float(self.timeout_s) * 2.5))
        )
        deadline = time.monotonic() + eff_budget_s

        def _budget_retries(rem_s: float) -> int:
            if rem_s < (float(self.timeout_s) + float(self.retry_backoff_s) + 1.0):
                return 0
            return self.get_retries

        tok_rem = max(0.05, deadline - time.monotonic())
        regions = [
            t
            for t in self._get_tokens(
                timeout_s=min(float(self.timeout_s), tok_rem),
                retries=_budget_retries(tok_rem),
            )
            if str(t.get("clusterId")) != "0" and t.get("token")
        ]
        instances: list[dict[str, Any]] = []
        region_errors: dict[str, str] = {}

        def _probe_region(r: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
            cid = str(r["clusterId"])
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return [], f"SCNet list_instances budget exceeded ({eff_budget_s:g}s)"
            r_insts: list[dict[str, Any]] = []
            r_err: str | None = None
            try:
                token = str(r["token"])
                req_timeout = min(float(self.timeout_s), max(0.05, rem))
                base = self._ai_base(cid, timeout_s=req_timeout, token=token, retries=_budget_retries(rem))
                page = 1
                seen: set[str] = set()
                while page <= _MAX_PAGES:
                    page_rem = deadline - time.monotonic()
                    if page_rem <= 0.0:
                        r_err = f"SCNet list_instances budget exceeded ({eff_budget_s:g}s)"
                        break
                    data = (
                        self._call(
                            f"{base}/notebook/list?size=100&page={page}",
                            token=token,
                            timeout_s=min(float(self.timeout_s), max(0.05, page_rem)),
                            retries=_budget_retries(page_rem),
                        )
                        or {}
                    )
                    records = data.get("records") or []
                    total = max(0, _int_or_default(data.get("total"), len(records)))
                    before = len(seen)
                    for row in records:
                        if not isinstance(row, Mapping):
                            continue
                        nid = str(row.get("id") or "").strip()
                        if not nid or nid in seen:
                            continue
                        seen.add(nid)
                        gpu_name, gpu_type = _infer_scnet_gpu_info(row)
                        r_insts.append(
                            {
                                "id": nid,
                                "provider": self.id,
                                "clusterId": cid,
                                "name": str(row.get("notebookName") or nid),
                                "region": str(r.get("clusterName") or cid),
                                "status": _normalize_status(row.get("notebookStatus")),
                                "gpuName": gpu_name,
                                "gpuType": gpu_type,
                                "gpuCount": max(0, _int_or_default(row.get("acceleratorNumber"), 0)),
                                "resourceGroupCode": str(row.get("resourceGroupCode") or ""),
                                "currency": "CNY",
                            }
                        )
                    if len(seen) >= total or len(seen) == before:
                        break
                    page += 1
            except Exception as exc:
                r_err = str(exc)
            return r_insts, r_err

        if len(regions) <= 1:
            for r in regions:
                cid = str(r["clusterId"])
                r_insts, r_err = _probe_region(r)
                instances.extend(r_insts)
                if r_err:
                    region_errors[cid] = r_err
        else:
            pool = self._get_region_pool()
            fut_to_cid = {pool.submit(_probe_region, r): str(r["clusterId"]) for r in regions}
            rem_wait = max(0.0, deadline - time.monotonic())
            done_set, not_done = futures_wait(list(fut_to_cid.keys()), timeout=rem_wait)
            for fut in done_set:
                cid = fut_to_cid[fut]
                try:
                    r_insts, r_err = fut.result()
                    instances.extend(r_insts)
                    if r_err:
                        region_errors[cid] = r_err
                except Exception as exc:
                    region_errors[cid] = str(exc)
            for fut in not_done:
                cid = fut_to_cid[fut]
                fut.cancel()
                region_errors[cid] = f"SCNet list_instances budget exceeded ({eff_budget_s:g}s)"

        result: dict[str, Any] = {"configured": True, "provider": self.id, "instances": instances}
        if region_errors:
            result["regionErrors"] = region_errors
        return result

    def get_ssh_info(self, notebook_id: str, *, cluster_id: str | None = None) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "provider": self.id, "message": "SCNet credentials not configured"}
        targets = [str(cluster_id)] if cluster_id else [
            str(t["clusterId"]) for t in self._get_tokens() if str(t.get("clusterId")) != "0" and t.get("token")
        ]
        region_errors: dict[str, str] = {}
        for cid in targets:
            try:
                base = self._ai_base(cid)
                qs = urlencode({"notebookId": notebook_id})
                detail = self._call(f"{base}/notebook/detail?{qs}", token=self._region_token(cid)) or {}
                if detail:
                    return {
                        "configured": True,
                        "provider": self.id,
                        "instanceId": notebook_id,
                        "clusterId": cid,
                        "ssh": _normalize_scnet_ssh(detail),
                    }
            except Exception as exc:
                region_errors[cid] = str(exc)
                continue
        if targets and len(region_errors) == len(targets):
            summary = "; ".join(f"{cid}: {msg}" for cid, msg in region_errors.items())
            raise RuntimeError(f"SCNet get_ssh_info failed across all regions for {notebook_id}: {summary}")
        raise KeyError(f"SCNet notebook not found: {notebook_id}")

    def power_action(
        self,
        notebook_id: str,
        action: str,
        *,
        cluster_id: str | None = None,
        save_env: bool = False,
    ) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "ok": False, "provider": self.id, "message": "SCNet credentials not configured"}
        if cluster_id is not None and str(cluster_id).strip() != "":
            cid = str(cluster_id).strip()
            if not re.fullmatch(r"\d+", cid):
                raise ValueError(f"Invalid SCNet cluster_id: {cluster_id!r}")
        else:
            listed = self.list_instances()
            matched = next((i for i in listed.get("instances") or [] if i.get("id") == str(notebook_id)), None)
            if matched and matched.get("clusterId"):
                cid = str(matched["clusterId"])
            else:
                regions = [str(t["clusterId"]) for t in self._get_tokens() if str(t.get("clusterId")) != "0" and t.get("token")]
                if len(regions) == 1:
                    cid = regions[0]
                elif not regions:
                    raise RuntimeError("No authorized SCNet region cluster available")
                else:
                    raise ValueError("cluster_id is required when multiple SCNet regions are authorized")
        act = str(action).strip().lower()
        token = self._region_token(cid)
        if act == "on":
            data = self._call(
                f"{self._www_base}/ac/openapi/v2/notebook/actions/start",
                method="POST",
                token=token,
                body={"notebookId": notebook_id},
            )
        elif act == "off":
            base = self._ai_base(cid)
            data = self._call(
                f"{base}/notebook/actions/stop",
                method="POST",
                token=token,
                body={"notebookId": notebook_id, "saveEnv": bool(save_env)},
            )
        elif act == "release":
            base = self._ai_base(cid)
            data = self._call(
                f"{base}/notebook/actions/release",
                method="POST",
                token=token,
                body={"id": notebook_id},
            )
        else:
            raise ValueError(f"Unsupported SCNet power action: {action!r}")
        return {"configured": True, "ok": True, "provider": self.id, "instanceId": notebook_id, "clusterId": cid, "action": act, "data": data}

    # ------------------------------------------------------------------
    # HPC / Slurm OpenAPI v2 & efile extensions
    # ------------------------------------------------------------------

    def list_hpc_clusters(self, cluster_id: str, *, force_refresh: bool = False) -> dict[str, Any]:
        cid = str(cluster_id).strip()
        if not cid:
            raise ValueError("cluster_id is required")
        if not self.is_configured():
            return {
                "configured": False,
                "provider": self.id,
                "clusterId": cid,
                "clusters": [],
                "message": "SCNet credentials not configured",
            }
        if not force_refresh and self._hpc_clusters_cache_ttl_s > 0.0:
            now_m = time.monotonic()
            with self._lock:
                cached = self._hpc_clusters_cache.get(cid)
                if cached is not None and (now_m - cached[0]) < self._hpc_clusters_cache_ttl_s:
                    return copy.deepcopy(cached[1])
        base = self._hpc_base(cid)
        data = self._call(f"{base}/cluster", token=self._region_token(cid))
        raw_items: list[Mapping[str, Any]] = []
        if isinstance(data, list):
            raw_items = [x for x in data if isinstance(x, Mapping)]
        elif isinstance(data, Mapping):
            for key in ("list", "records", "clusters", "data"):
                val = data.get(key)
                if isinstance(val, list):
                    raw_items = [x for x in val if isinstance(x, Mapping)]
                    break
        clusters = [
            {
                "jobManagerId": str(item.get("id") or item.get("ID") or item.get("jobManagerId") or "").strip(),
                "name": str(item.get("text") or item.get("name") or item.get("clusterName") or "").strip(),
                "schedulerType": str(item.get("jobManagerType") or item.get("schedulerType") or "SLURM").strip(),
                "clusterId": cid,
                "raw": dict(item),
            }
            for item in raw_items
        ]
        result = {
            "configured": True,
            "provider": self.id,
            "clusterId": cid,
            "clusters": clusters,
        }
        if self._hpc_clusters_cache_ttl_s > 0.0:
            with self._lock:
                self._hpc_clusters_cache[cid] = (time.monotonic(), copy.deepcopy(result))
        return result

    def list_hpc_queues(
        self,
        cluster_id: str,
        job_manager_id: str,
        *,
        username: str | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        cid = str(cluster_id).strip()
        jm_id = _validate_hpc_ident(job_manager_id, "job_manager_id")
        if not self.is_configured():
            return {
                "configured": False,
                "provider": self.id,
                "clusterId": cid,
                "jobManagerId": jm_id,
                "queues": [],
                "message": "SCNet credentials not configured",
            }
        user = str(username or "").strip() or self._cluster_username(cid)
        cache_key = (cid, jm_id, user)
        if not force_refresh and self._hpc_queues_cache_ttl_s > 0.0:
            now_m = time.monotonic()
            with self._lock:
                cached = self._hpc_queues_cache.get(cache_key)
                if cached is not None and (now_m - cached[0]) < self._hpc_queues_cache_ttl_s:
                    return copy.deepcopy(cached[1])
        base = self._hpc_base(cid)
        qs = urlencode({"strJobManagerID": jm_id})
        url = f"{base}/queuenames/users/{quote(user, safe='')}?{qs}"
        data = self._call(url, token=self._region_token(cid))

        raw_items: list[Any] = []
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, Mapping):
            for key in ("list", "records", "queues", "data"):
                val = data.get(key)
                if isinstance(val, list):
                    raw_items = val
                    break

        queues: list[dict[str, Any]] = []
        for item in raw_items:
            if isinstance(item, str):
                qname = item.strip()
                if qname:
                    queues.append({"name": qname, "raw": qname})
            elif isinstance(item, Mapping):
                qname = str(
                    item.get("queName")
                    or item.get("queueName")
                    or item.get("text")
                    or item.get("name")
                    or ""
                ).strip()
                if not qname:
                    continue
                queues.append(
                    {
                        "name": qname,
                        "freeNodes": _first_non_neg(item, ("queFreeNodes", "freeNodes")),
                        "totalNodes": _first_non_neg(item, ("queNodes", "totalNodes")),
                        "maxCpus": _first_non_neg(item, ("queMaxNcpus", "maxCpus")),
                        "maxDcu": _first_non_neg(
                            item,
                            ("queMaxDcuPN", "queMaxNdcus", "queMaxDcu", "queMaxGpu", "maxDcu"),
                        ),
                        "maxWallTime": _first_non_neg(
                            item,
                            ("queMaxWalltime", "queMaxWallTime", "maxWallTime"),
                        ),
                        "raw": dict(item),
                    }
                )
        result = {
            "configured": True,
            "provider": self.id,
            "clusterId": cid,
            "jobManagerId": jm_id,
            "username": user,
            "queues": queues,
        }
        if self._hpc_queues_cache_ttl_s > 0.0:
            with self._lock:
                self._hpc_queues_cache[cache_key] = (time.monotonic(), copy.deepcopy(result))
        return result

    def list_hpc_jobs(
        self,
        cluster_id: str,
        job_manager_id: str,
        limit: int = 50,
        *,
        start: int = 0,
        job_id: str | None = None,
        state: str | None = None,
    ) -> dict[str, Any]:
        cid = str(cluster_id).strip()
        jm_id = _validate_hpc_ident(job_manager_id, "job_manager_id")
        lim = max(1, min(500, int(limit)))
        st = max(0, int(start))
        if not self.is_configured():
            return {
                "configured": False,
                "provider": self.id,
                "clusterId": cid,
                "jobManagerId": jm_id,
                "total": 0,
                "jobs": [],
                "message": "SCNet credentials not configured",
            }
        params: dict[str, Any] = {
            "strClusterIDList": jm_id,
            "start": st,
            "limit": lim,
        }
        if job_id:
            params["strJobId"] = _validate_hpc_ident(job_id, "job_id")
        if state:
            params["strJobStat"] = str(state).strip()

        base = self._hpc_base(cid)
        data = self._call(f"{base}/jobs?{urlencode(params)}", token=self._region_token(cid)) or {}
        raw_jobs: list[Mapping[str, Any]] = []
        total = 0
        if isinstance(data, list):
            raw_jobs = [x for x in data if isinstance(x, Mapping)]
            total = len(raw_jobs)
        elif isinstance(data, Mapping):
            for key in ("list", "records", "jobs", "data"):
                val = data.get(key)
                if isinstance(val, list):
                    raw_jobs = [x for x in val if isinstance(x, Mapping)]
                    break
            total = max(0, _int_or_default(data.get("total"), len(raw_jobs)))

        jobs = [
            {
                "jobId": str(row.get("jobId") or row.get("jobID") or row.get("id") or "").strip(),
                "name": str(row.get("jobName") or row.get("name") or "").strip(),
                "queue": str(row.get("queue") or row.get("queueName") or "").strip(),
                "state": str(row.get("jobStatus") or row.get("state") or row.get("status") or "").strip(),
                "user": str(row.get("user") or row.get("jobOwner") or "").strip(),
                "nodes": row.get("nodeNum", row.get("nnodes")),
                "ppn": row.get("procNum", row.get("ppn")),
                "dcu": row.get("dcuNum", row.get("gpuNum", row.get("dcu"))),
                "workDir": str(row.get("workDir") or "").strip() or None,
                "submitTime": row.get("jobSubmitTime", row.get("submitTime")),
                "startTime": row.get("jobStartTime", row.get("startTime")),
                "endTime": row.get("jobEndTime", row.get("endTime")),
                "raw": dict(row),
            }
            for row in raw_jobs[:lim]
        ]
        return {
            "configured": True,
            "provider": self.id,
            "clusterId": cid,
            "jobManagerId": jm_id,
            "total": total,
            "jobs": jobs,
        }

    def submit_hpc_job(
        self,
        cluster_id: str,
        job_manager_id: str,
        *,
        queue: str,
        cmd: str,
        work_dir: str,
        job_name: str = "rexp-hpc-job",
        nnodes: int = 1,
        ppn: int | None = None,
        dcu: int = 1,
        wall_time: str = "02:00:00",
        stdout_path: str | None = None,
        stderr_path: str | None = None,
        env_file: str | None = None,
        accelerator_type: str | None = None,
        allow_low_ppn: bool = False,
        extra_job_info: Mapping[str, Any] | None = None,
        template_type: str = "BASIC",
        sub_type: str = "BASE",
    ) -> dict[str, Any]:
        """Submit an HPC/Slurm job via SCNet OpenAPI v2.

        Enforces `ppn >= 15` by default for BW1000 / DCU targets to prevent
        4-core cgroup RAM OOM on 64GB BW1000 accelerators unless
        `allow_low_ppn=True` is passed explicitly.
        """
        cid = str(cluster_id).strip()
        jm_id = _validate_hpc_ident(job_manager_id, "job_manager_id")
        clean_queue = _validate_hpc_ident(queue, "queue")
        clean_name = _validate_hpc_ident(job_name, "job_name")
        clean_work_dir = _validate_efile_path(work_dir)
        clean_cmd = str(cmd or "").strip()
        if not clean_cmd:
            raise ValueError("cmd is required for SCNet HPC job submission")
        if isinstance(nnodes, bool) or int(nnodes) < 1:
            raise ValueError(f"nnodes must be a positive integer (got {nnodes!r})")
        if isinstance(dcu, bool) or int(dcu) < 0:
            raise ValueError(f"dcu must be a non-negative integer (got {dcu!r})")
        nnodes_i = int(nnodes)
        dcu_i = int(dcu)

        clean_wall_time = str(wall_time or "02:00:00").strip()
        if not _HPC_WALLTIME_RE.fullmatch(clean_wall_time):
            raise ValueError(f"Invalid wall_time format: {wall_time!r} (expected HH:MM:SS)")

        is_bw1000 = _is_bw1000_target(clean_queue, accelerator_type, dcu_i, extra_job_info=extra_job_info)

        # Reject case-insensitive protected GAP_* overrides in extra_job_info
        normalized_extra: dict[str, Any] = {}
        if extra_job_info:
            for raw_k, raw_v in extra_job_info.items():
                key_clean = str(raw_k).strip()
                key_upper = key_clean.upper()
                if key_upper in _PROTECTED_GAP_KEYS:
                    raise ValueError(
                        f"Protected SCNet job parameter {raw_k!r} cannot be overridden via extra_job_info; "
                        "pass it through the dedicated submit_hpc_job argument"
                    )
                normalized_extra[key_clean] = raw_v

        raw_ppn = ppn
        if raw_ppn is None:
            effective_ppn = BW1000_MIN_PPN if is_bw1000 else 4
        else:
            if isinstance(raw_ppn, bool) or int(raw_ppn) < 1:
                raise ValueError(f"ppn must be a positive integer (got {raw_ppn!r})")
            effective_ppn = int(raw_ppn)

        if is_bw1000 and effective_ppn < BW1000_MIN_PPN and not allow_low_ppn:
            raise ValueError(
                f"BW1000 HPC jobs require ppn >= {BW1000_MIN_PPN} to prevent 4-core cgroup OOM "
                f"(got ppn={effective_ppn}); pass allow_low_ppn=True to override explicitly"
            )

        if not self.is_configured():
            return {
                "configured": False,
                "ok": False,
                "provider": self.id,
                "clusterId": cid,
                "jobManagerId": jm_id,
                "message": "SCNet credentials not configured",
            }

        clean_tpl = _validate_hpc_ident(template_type, "template_type")
        clean_sub = _validate_hpc_ident(sub_type, "sub_type")
        out_file = _validate_efile_path(stdout_path) if stdout_path else f"{clean_work_dir.rstrip('/')}/{clean_name}.out"
        err_file = _validate_efile_path(stderr_path) if stderr_path else f"{clean_work_dir.rstrip('/')}/{clean_name}.err"

        job_info: dict[str, Any] = {
            "GAP_JOB_NAME": clean_name,
            "GAP_WORK_DIR": clean_work_dir,
            "GAP_QUEUE": clean_queue,
            "GAP_NNODE": str(nnodes_i),
            "GAP_NODE_STRING": "",
            "GAP_NPROC": str(nnodes_i * effective_ppn),
            "GAP_PPN": str(effective_ppn),
            "GAP_WALL_TIME": clean_wall_time,
            "GAP_CMD_FILE": clean_cmd,
            "GAP_SUBMIT_TYPE": "cmd",
            "GAP_STD_OUT_FILE": out_file,
            "GAP_STD_ERR_FILE": err_file,
        }
        if dcu_i > 0:
            job_info["GAP_NDCU"] = str(dcu_i)
        if env_file:
            job_info["GAP_ENV_FILE"] = _validate_efile_path(env_file)
        if normalized_extra:
            job_info.update(normalized_extra)

        # Post-merge invariant validation on final ppn and all file paths
        final_ppn = int(str(job_info["GAP_PPN"]).strip())
        if final_ppn < 1:
            raise ValueError(f"Final GAP_PPN must be >= 1 (got {final_ppn})")
        if is_bw1000 and final_ppn < BW1000_MIN_PPN and not allow_low_ppn:
            raise ValueError(
                f"BW1000 HPC jobs require ppn >= {BW1000_MIN_PPN} to prevent 4-core cgroup OOM "
                f"(got ppn={final_ppn}); pass allow_low_ppn=True to override explicitly"
            )
        for path_key in ("GAP_WORK_DIR", "GAP_STD_OUT_FILE", "GAP_STD_ERR_FILE", "GAP_ENV_FILE"):
            if path_key in job_info:
                job_info[path_key] = _validate_efile_path(job_info[path_key])

        base = self._hpc_base(cid)
        url = f"{base}/apptemplates/{quote(clean_tpl, safe='')}/{quote(clean_sub, safe='')}/job"
        data = self._call(
            url,
            method="POST",
            token=self._region_token(cid),
            body={
                "strJobManagerID": jm_id,
                "mapAppJobInfo": job_info,
            },
        )
        if isinstance(data, Mapping):
            submitted_id = str(data.get("jobId") or data.get("jobID") or data.get("id") or "").strip()
        else:
            submitted_id = str(data or "").strip()

        return {
            "configured": True,
            "ok": True,
            "provider": self.id,
            "clusterId": cid,
            "jobManagerId": jm_id,
            "jobId": submitted_id,
            "jobName": clean_name,
            "queue": clean_queue,
            "nnodes": nnodes_i,
            "ppn": effective_ppn,
            "dcu": dcu_i,
            "ppnGuardApplied": is_bw1000,
            "ppnGuardOverridden": bool(is_bw1000 and effective_ppn < BW1000_MIN_PPN),
            "raw": data,
        }

    def cancel_hpc_job(self, cluster_id: str, job_manager_id: str, job_id: str) -> dict[str, Any]:
        cid = str(cluster_id).strip()
        jm_id = _validate_hpc_ident(job_manager_id, "job_manager_id")
        jid = _validate_hpc_ident(job_id, "job_id")
        if not self.is_configured():
            return {
                "configured": False,
                "ok": False,
                "provider": self.id,
                "clusterId": cid,
                "jobManagerId": jm_id,
                "jobId": jid,
                "message": "SCNet credentials not configured",
            }
        base = self._hpc_base(cid)
        cluster_user = self._cluster_username(cid)
        form_body = urlencode(
            {
                "jobMethod": "5",
                "strJobInfoMap": f"{jm_id},{cluster_user}:{jid}:",
            }
        )
        data = self._call(
            f"{base}/jobs",
            method="DELETE",
            token=self._region_token(cid),
            body=form_body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        return {
            "configured": True,
            "ok": True,
            "provider": self.id,
            "clusterId": cid,
            "jobManagerId": jm_id,
            "jobId": jid,
            "raw": data,
        }

    def efile_ls(
        self,
        cluster_id: str,
        path: str,
        *,
        start: int = 0,
        limit: int = 100,
        order_by: str = "name",
        order: str = "asc",
    ) -> dict[str, Any]:
        cid = str(cluster_id).strip()
        clean_path = _validate_efile_path(path)
        if not self.is_configured():
            return {
                "configured": False,
                "provider": self.id,
                "clusterId": cid,
                "path": clean_path,
                "total": 0,
                "entries": [],
                "message": "SCNet credentials not configured",
            }
        order_by_clean = str(order_by or "name").strip()
        order_clean = str(order or "asc").strip().lower()
        if order_clean not in ("asc", "desc"):
            raise ValueError(f"order must be 'asc' or 'desc' (got {order!r})")
        qs = urlencode(
            {
                "path": clean_path,
                "start": max(0, int(start)),
                "limit": max(1, min(1000, int(limit))),
                "orderBy": order_by_clean,
                "order": order_clean,
            }
        )
        base = self._efile_base(cid)
        data = self._call(f"{base}/file/list?{qs}", token=self._region_token(cid)) or {}

        raw_entries: list[Mapping[str, Any]] = []
        total = 0
        if isinstance(data, list):
            raw_entries = [x for x in data if isinstance(x, Mapping)]
            total = len(raw_entries)
        elif isinstance(data, Mapping):
            for key in ("fileList", "list", "records", "entries", "data"):
                val = data.get(key)
                if isinstance(val, list):
                    raw_entries = [x for x in val if isinstance(x, Mapping)]
                    break
            total = int(data.get("total") or len(raw_entries))

        entries = [
            {
                "name": str(item.get("name") or item.get("fileName") or "").strip(),
                "path": str(
                    item.get("path")
                    or f"{clean_path.rstrip('/')}/{str(item.get('name') or item.get('fileName') or '').lstrip('/')}"
                ),
                "isDir": bool(
                    item.get("isDirectory")
                    if "isDirectory" in item
                    else item.get("isDir", str(item.get("type") or "").lower() in ("d", "dir", "directory"))
                ),
                "size": int(item.get("size") or 0),
                "lastModifiedTime": item.get("lastModifiedTime", item.get("mtime")),
                "permission": str(item.get("permission") or "").strip() or None,
                "owner": str(item.get("owner") or "").strip() or None,
            }
            for item in raw_entries
        ]
        return {
            "configured": True,
            "provider": self.id,
            "clusterId": cid,
            "path": clean_path,
            "total": total,
            "entries": entries,
        }

    def efile_mkdir(
        self,
        cluster_id: str,
        path: str,
        *,
        create_parents: bool = True,
    ) -> dict[str, Any]:
        cid = str(cluster_id).strip()
        clean_path = _validate_efile_path(path)
        if not self.is_configured():
            return {
                "configured": False,
                "ok": False,
                "provider": self.id,
                "clusterId": cid,
                "path": clean_path,
                "message": "SCNet credentials not configured",
            }
        base = self._efile_base(cid)
        qs = urlencode({"path": clean_path, "createParents": "true" if create_parents else "false"})
        data = self._call(
            f"{base}/file/mkdir?{qs}",
            method="POST",
            token=self._region_token(cid),
            body={"path": clean_path, "createParents": bool(create_parents)},
        )
        return {
            "configured": True,
            "ok": True,
            "provider": self.id,
            "clusterId": cid,
            "path": clean_path,
            "createParents": bool(create_parents),
            "raw": data,
        }

    def start(self, ctx: Any) -> None:
        with self._lock:
            self._cfg = ctx.get_plugin_config() or {}
            self._tokens_cache = []
            self._centers_cache = {}
            self._hpc_clusters_cache.clear()
            self._hpc_queues_cache.clear()

    def refresh(self, ctx: Any) -> None:
        with self._lock:
            self._cfg = ctx.get_plugin_config() or {}
            self._tokens_cache = []
            self._centers_cache = {}
            self._hpc_clusters_cache.clear()
            self._hpc_queues_cache.clear()

    def stop(self) -> None:
        with self._lock:
            pool = self._region_pool
            self._region_pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=False)
