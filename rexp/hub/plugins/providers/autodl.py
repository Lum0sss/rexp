"""Lightweight Python stdlib AutoDL cloud provider (aligned with autodl-rent/references/api.md).

Never hardcodes or logs any Token/password. Gracefully reports `configured: False` when
neither `AUTODL_WEB_TOKEN` nor `AUTODL_DEV_TOKEN` (nor plugin config tokens) is provided.
Isolates Standard vs Pro API errors, splits `proxy_host:port`, paginates safely,
normalizes bill currencies, and enforces strict `http(s)://` URL validation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
import copy
import os
from pathlib import Path
import shlex
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlencode

from rexp.hub.kernel.contracts import num_or_null
from rexp.hub.plugins.providers._http import (
    DEFAULT_IDEMPOTENT_RETRIES,
    DEFAULT_RETRY_BACKOFF_S,
    http_json_request,
    validate_http_url,
)

AUTODL_WWW = "https://www.autodl.com"
AUTODL_DEV = "https://api.autodl.com"
_MAX_PAGES = 10
_MAX_TIER_CACHE = 4096
_SSH_FLAGS_WITH_ARG = frozenset({"-b", "-c", "-D", "-E", "-e", "-F", "-I", "-i", "-J", "-L", "-m", "-O", "-o", "-Q", "-R", "-S", "-W", "-w"})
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


def _float_or_default(value: Any, default: float = 0.0) -> float:
    num = num_or_null(value)
    return float(num) if num is not None else default


def _normalize_status(raw: Any) -> str:
    low = str(raw or "").strip().lower()
    if not low:
        return "unknown"
    return _STATUS_ALIASES.get(low, low)


def _validate_http_url(url: str) -> str:
    return validate_http_url(url, provider_label="AutoDL")


def _split_host_port(raw_host: str, fallback_port: Any = 22) -> tuple[str, int]:
    host = str(raw_host or "").strip()
    try:
        port = int(fallback_port) if fallback_port not in (None, "", False) else 22
    except (TypeError, ValueError):
        port = 22
    if host.startswith("[") and "]:" in host:
        h_part, p_part = host.rsplit("]:", 1)
        if p_part.isdigit():
            return h_part[1:], int(p_part)
    elif ":" in host and host.count(":") == 1:
        h_part, p_part = host.split(":", 1)
        if p_part.isdigit():
            return h_part, int(p_part)
    return host, port if (1 <= port <= 65535) else 22


def _parse_pro_ssh_command(
    ssh_command: str,
    *,
    fallback_host: str = "",
    fallback_port: Any = 22,
    fallback_user: str = "root",
    has_password: bool = False,
) -> dict[str, Any]:
    """Parse AutoDL Pro `ssh_command` (e.g. `ssh -p 22000 root@pro.example`) into structured SSH fields."""
    raw_cmd = str(ssh_command or "").strip()
    host = ""
    port: int | None = None
    user = str(fallback_user or "root").strip() or "root"

    if raw_cmd:
        try:
            tokens = shlex.split(raw_cmd)
        except ValueError:
            tokens = raw_cmd.split()
        idx = 1 if (tokens and tokens[0].lower().endswith("ssh")) else 0
        target_found = False
        explicit_port = False

        def _apply_target(raw_target: str) -> None:
            nonlocal host, port, user
            target = raw_target.strip()
            if not target:
                return
            if "@" in target:
                u_part, h_part = target.rsplit("@", 1)
                if u_part.strip():
                    user = u_part.strip()
                parsed_h, parsed_p = _split_host_port(h_part, port if port is not None else 22)
                host = parsed_h
                if not explicit_port:
                    port = parsed_p
            else:
                parsed_h, parsed_p = _split_host_port(target, port if port is not None else 22)
                host = parsed_h
                if not explicit_port:
                    port = parsed_p

        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--":
                idx += 1
                if not target_found and idx < len(tokens):
                    _apply_target(tokens[idx])
                    target_found = True
                break
            if tok == "-p" and idx + 1 < len(tokens):
                p_str = tokens[idx + 1].strip()
                if p_str.isdigit() and 1 <= int(p_str) <= 65535:
                    port = int(p_str)
                    explicit_port = True
                idx += 2
                continue
            if tok.startswith("-p") and len(tok) > 2 and tok[2:].isdigit():
                p_val = int(tok[2:])
                if 1 <= p_val <= 65535:
                    port = p_val
                    explicit_port = True
                idx += 1
                continue
            if tok == "-l" and idx + 1 < len(tokens):
                u_str = tokens[idx + 1].strip()
                if u_str:
                    user = u_str
                idx += 2
                continue
            if tok in _SSH_FLAGS_WITH_ARG:
                idx += 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            if target_found:
                # Subsequent non-option token starts a remote command; stop scanning.
                break
            _apply_target(tok)
            target_found = True
            idx += 1

    if not host and fallback_host:
        fb_h, fb_p = _split_host_port(fallback_host, fallback_port)
        host = fb_h
        if port is None:
            port = fb_p

    eff_port = port if (host and port is not None) else (22 if host else None)
    cmd_hint = raw_cmd or (f"ssh -p {eff_port} {user}@{host}" if (host and eff_port != 22) else (f"ssh {user}@{host}" if host else ""))
    out: dict[str, Any] = {
        "host": host or None,
        "port": eff_port,
        "user": user if host else None,
        "commandHint": cmd_hint,
    }
    if has_password:
        out["hasPassword"] = True
    return out


def _default_http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout_s: float = 12.0,
    idempotent: bool = False,
    retries: int = DEFAULT_IDEMPOTENT_RETRIES,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
) -> dict[str, Any]:
    return http_json_request(
        url,
        method=method,
        headers=headers,
        body=body,
        timeout_s=timeout_s,
        idempotent=idempotent,
        retries=retries,
        retry_backoff_s=retry_backoff_s,
        provider_label="AutoDL",
    )


class AutoDLProvider:
    id = "autodl"
    name = "AutoDL (Pro & Standard)"
    version = "0.2.0"
    description = "AutoDL 云算力轻量封装（实例列表、余额/账单、SSH 信息、开机/无卡开机/关机/释放；未配凭据自动降级）。"
    capabilities = {
        "listInstances": True,
        "telemetryGpu": False,
        "telemetryCpu": False,
        "healthCheck": False,
        "market": True,
        "billing": True,
        "create": False,
        "power": True,
        "release": True,
        "nonGpu": True,
        "slurmAttachable": True,
    }

    def __init__(
        self,
        *,
        web_token: str | None = None,
        dev_token: str | None = None,
        app_version: str = "0.0.0",
        www_base: str | None = None,
        dev_base: str | None = None,
        timeout_s: float = 12.0,
        non_gpu_price: float = 0.1,
        retries: int = DEFAULT_IDEMPOTENT_RETRIES,
        retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
        wallet_cache_ttl_s: float = 30.0,
        http_client: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self._explicit_web_token = web_token
        self._explicit_dev_token = dev_token
        self._www_base = _validate_http_url(www_base).rstrip("/") if www_base else AUTODL_WWW
        self._dev_base = _validate_http_url(dev_base).rstrip("/") if dev_base else AUTODL_DEV
        self.app_version = app_version
        self.timeout_s = timeout_s
        self.default_non_gpu_price = max(0.0, float(non_gpu_price))
        self.retries = max(0, int(retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._wallet_cache_ttl_s = max(0.0, float(wallet_cache_ttl_s))
        self._custom_http = http_client is not None
        self._http = http_client or _default_http_json
        self._cfg: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._tier_by_id: dict[str, str] = {}
        self._wallet_cache: tuple[float, dict[str, Any]] | None = None
        self._tier_pool: ThreadPoolExecutor | None = None

    def _get_tier_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._tier_pool is None:
                self._tier_pool = ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="rexp-autodl-tier",
                )
            return self._tier_pool

    def _set_tier(self, inst_id: str, tier: str) -> None:
        with self._lock:
            if inst_id not in self._tier_by_id and len(self._tier_by_id) >= _MAX_TIER_CACHE:
                self._tier_by_id.pop(next(iter(self._tier_by_id)), None)
            self._tier_by_id[inst_id] = tier

    def _get_tier(self, inst_id: str) -> str | None:
        with self._lock:
            return self._tier_by_id.get(inst_id)

    def _read_token_file(self, path_str: str | None) -> str:
        if not path_str:
            return ""
        p = Path(path_str).expanduser()
        if p.is_file():
            try:
                return p.read_text(encoding="utf-8").strip()
            except OSError:
                return ""
        return ""

    def _web_token(self) -> str:
        return (
            self._explicit_web_token
            or str(self._cfg.get("webToken") or "")
            or self._read_token_file(self._cfg.get("webTokenFile"))
            or os.environ.get("AUTODL_WEB_TOKEN", "").strip()
        )

    def _dev_token(self) -> str:
        return (
            self._explicit_dev_token
            or str(self._cfg.get("devToken") or "")
            or self._read_token_file(self._cfg.get("devTokenFile"))
            or os.environ.get("AUTODL_DEV_TOKEN", "").strip()
        )

    def _non_gpu_price(self) -> float:
        raw = self._cfg.get("nonGpuPrice")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
            return float(raw)
        return self.default_non_gpu_price

    def _app_version(self) -> str:
        return str(self._cfg.get("appVersion") or "").strip() or self.app_version

    def is_configured(self) -> bool:
        return bool(self._web_token() or self._dev_token())

    def provider_status(self) -> dict[str, Any]:
        has_web = bool(self._web_token())
        has_dev = bool(self._dev_token())
        caps = {
            **dict(self.capabilities),
            "hasWebToken": has_web,
            "hasDevToken": has_dev,
            "billing": has_web,
            "nonGpu": has_web,
        }
        return {
            "id": self.id,
            "name": self.name,
            "configured": has_web or has_dev,
            "hasWebToken": has_web,
            "hasDevToken": has_dev,
            "capabilities": caps,
            "message": "" if (has_web or has_dev) else "未配置 AUTODL_WEB_TOKEN / AUTODL_DEV_TOKEN，已静默待机",
        }

    def _call(
        self,
        base: str,
        path: str,
        *,
        method: str = "GET",
        body: Any = None,
        token: str = "",
        extra_headers: Mapping[str, str] | None = None,
        idempotent: bool = False,
        timeout_s: float | None = None,
        retries: int | None = None,
    ) -> Any:
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = token
        if extra_headers:
            headers.update(extra_headers)
        eff_timeout = (
            float(self.timeout_s)
            if timeout_s is None
            else min(float(self.timeout_s), max(0.05, float(timeout_s)))
        )
        eff_retries = self.retries if retries is None else max(0, int(retries))
        if self._custom_http:
            res = self._http(f"{base}{path}", method=method, headers=headers, body=body, timeout_s=eff_timeout)
        else:
            res = _default_http_json(
                f"{base}{path}",
                method=method,
                headers=headers,
                body=body,
                timeout_s=eff_timeout,
                idempotent=idempotent,
                retries=eff_retries,
                retry_backoff_s=self.retry_backoff_s,
            )
        code = res.get("code")
        if code != "Success":
            raise RuntimeError(f"AutoDL {path}: {res.get('msg') or code}")
        return res.get("data")

    def list_instances(
        self,
        *,
        page_index: int = 1,
        page_size: int = 50,
        total_budget_s: float | None = None,
    ) -> dict[str, Any]:
        web_tok = self._web_token()
        dev_tok = self._dev_token()
        if not web_tok and not dev_tok:
            return {"configured": False, "provider": self.id, "instances": [], "message": "AutoDL credentials not configured"}

        eff_budget_s = (
            max(0.1, float(total_budget_s))
            if total_budget_s is not None
            else min(25.0, max(5.0, float(self.timeout_s) * 2.0))
        )
        deadline = time.monotonic() + eff_budget_s
        eff_page_size = max(1, min(100, _int_or_default(page_size, 50)))
        start_page = max(1, _int_or_default(page_index, 1))

        def _budget_retries(rem_s: float) -> int:
            if total_budget_s is not None and rem_s < (float(self.timeout_s) + float(self.retry_backoff_s) + 1.0):
                return 0
            return self.retries

        def _fetch_standard() -> tuple[list[dict[str, Any]], str | None]:
            out: list[dict[str, Any]] = []
            seen: set[str] = set()
            try:
                cur_page = start_page
                for _ in range(_MAX_PAGES):
                    rem_s = deadline - time.monotonic()
                    if rem_s <= 0.0:
                        return out, f"AutoDL list_instances budget exceeded ({eff_budget_s:g}s)"
                    data = self._call(
                        self._www_base,
                        "/api/v1/instance",
                        method="POST",
                        body={"page_index": cur_page, "page_size": eff_page_size},
                        token=web_tok,
                        extra_headers={"AppVersion": self._app_version()},
                        idempotent=True,
                        timeout_s=min(float(self.timeout_s), max(0.05, rem_s)),
                        retries=_budget_retries(rem_s),
                    )
                    rows = data.get("list") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
                    added = 0
                    for r in rows or []:
                        if not isinstance(r, Mapping):
                            continue
                        inst_id = str(r.get("uuid") or r.get("instance_uuid") or "").strip()
                        if not inst_id or inst_id in seen:
                            continue
                        seen.add(inst_id)
                        self._set_tier(inst_id, "standard")
                        added += 1
                        host, port = _split_host_port(
                            str(r.get("proxy_host") or r.get("ssh_host") or ""),
                            r.get("ssh_port") or 22,
                        )
                        price_milli = _float_or_default(r.get("payg_price"), 0.0)
                        start_mode = str(r.get("start_mode") or "").strip()
                        is_non_gpu = start_mode.lower() == "non_gpu"
                        gpu_hourly = round(price_milli / 1000.0, 3)
                        eff_hourly = round(self._non_gpu_price(), 3) if is_non_gpu else gpu_hourly
                        gpu_name = str(
                            r.get("snapshot_gpu_alias_name")
                            or r.get("gpu_name")
                            or r.get("user_define_gpu_name")
                            or ""
                        ).strip()
                        raw_gpu_cnt = r.get("req_gpu_amount")
                        if num_or_null(raw_gpu_cnt) is None:
                            raw_gpu_cnt = r.get("gpu_count")
                        out.append(
                            {
                                "id": inst_id,
                                "provider": self.id,
                                "tier": "standard",
                                "name": str(r.get("machine_alias") or inst_id),
                                "region": str(r.get("region_name") or r.get("region_sign") or ""),
                                "status": _normalize_status(r.get("status")),
                                "gpuName": gpu_name,
                                "gpuCount": max(0, _int_or_default(raw_gpu_cnt, 0)),
                                "hourlyPrice": eff_hourly,
                                "gpuHourlyPrice": gpu_hourly,
                                "nonGpuMode": is_non_gpu,
                                "currency": "CNY",
                                "startMode": start_mode,
                                "machineId": str(r.get("machine_id") or ""),
                                "ssh": {
                                    "host": host,
                                    "port": port,
                                    "user": "root",
                                    "commandHint": f"ssh -p {port} root@{host}" if host else "",
                                    "hasPassword": bool(r.get("root_password")),
                                },
                            }
                        )
                    max_page = max(1, _int_or_default(data.get("max_page"), 1)) if isinstance(data, Mapping) else 1
                    if added == 0 or cur_page >= max_page or len(rows or []) < eff_page_size:
                        break
                    cur_page += 1
            except Exception as exc:
                return out, str(exc)
            return out, None

        def _fetch_pro() -> tuple[list[dict[str, Any]], str | None]:
            out: list[dict[str, Any]] = []
            seen: set[str] = set()
            try:
                cur_page = start_page
                for _ in range(_MAX_PAGES):
                    rem_s = deadline - time.monotonic()
                    if rem_s <= 0.0:
                        return out, f"AutoDL list_instances budget exceeded ({eff_budget_s:g}s)"
                    data = self._call(
                        self._dev_base,
                        "/api/v1/dev/instance/pro/list",
                        method="POST",
                        body={"page_index": cur_page, "page_size": eff_page_size},
                        token=dev_tok,
                        idempotent=True,
                        timeout_s=min(float(self.timeout_s), max(0.05, rem_s)),
                        retries=_budget_retries(rem_s),
                    )
                    rows = data.get("list") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
                    added = 0
                    for r in rows or []:
                        if not isinstance(r, Mapping):
                            continue
                        inst_id = str(r.get("instance_uuid") or r.get("uuid") or "").strip()
                        if not inst_id or inst_id in seen:
                            continue
                        seen.add(inst_id)
                        self._set_tier(inst_id, "pro")
                        added += 1
                        pro_start_mode = str(r.get("start_mode") or "").strip()
                        pro_gpu_name = str(
                            r.get("snapshot_gpu_alias_name")
                            or r.get("gpu_name")
                            or r.get("gpu_type")
                            or ""
                        ).strip()
                        pro_ssh = _parse_pro_ssh_command(
                            str(r.get("ssh_command") or ""),
                            fallback_host=str(r.get("proxy_host") or r.get("ssh_host") or ""),
                            fallback_port=r.get("ssh_port") or 22,
                            fallback_user=str(r.get("ssh_user") or "root"),
                            has_password=bool(r.get("root_password") or r.get("ssh_password")),
                        )
                        out.append(
                            {
                                "id": inst_id,
                                "provider": self.id,
                                "tier": "pro",
                                "name": str(r.get("name") or inst_id),
                                "region": str(r.get("data_center") or ""),
                                "status": _normalize_status(r.get("status")),
                                "gpuName": pro_gpu_name,
                                "gpuCount": max(0, _int_or_default(r.get("gpu_count"), 0)),
                                "startMode": pro_start_mode,
                                "nonGpuMode": pro_start_mode.lower() == "non_gpu",
                                "currency": "CNY",
                                "ssh": pro_ssh,
                            }
                        )
                    max_page = max(1, _int_or_default(data.get("max_page"), 1)) if isinstance(data, Mapping) else 1
                    if added == 0 or cur_page >= max_page or len(rows or []) < eff_page_size:
                        break
                    cur_page += 1
            except Exception as exc:
                return out, str(exc)
            return out, None

        std_insts: list[dict[str, Any]] = []
        pro_insts: list[dict[str, Any]] = []
        tier_errors: dict[str, str] = {}

        if web_tok and dev_tok:
            pool = self._get_tier_pool()
            fut_std = pool.submit(_fetch_standard)
            fut_pro = pool.submit(_fetch_pro)
            rem_wait = max(0.0, deadline - time.monotonic())
            done_set, _not_done = futures_wait([fut_std, fut_pro], timeout=rem_wait)
            for tier_name, fut in (("standard", fut_std), ("pro", fut_pro)):
                if fut in done_set:
                    try:
                        rows_t, err_t = fut.result()
                        if tier_name == "standard":
                            std_insts = rows_t
                        else:
                            pro_insts = rows_t
                        if err_t:
                            tier_errors[tier_name] = err_t
                    except Exception as exc:
                        tier_errors[tier_name] = str(exc)
                else:
                    fut.cancel()
                    tier_errors[tier_name] = f"AutoDL list_instances budget exceeded ({eff_budget_s:g}s)"
        elif web_tok:
            std_insts, std_err = _fetch_standard()
            if std_err:
                tier_errors["standard"] = std_err
        elif dev_tok:
            pro_insts, pro_err = _fetch_pro()
            if pro_err:
                tier_errors["pro"] = pro_err

        instances: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for inst in (*std_insts, *pro_insts):
            iid = str(inst.get("id") or "")
            if not iid or iid in seen_ids:
                continue
            seen_ids.add(iid)
            instances.append(inst)

        result: dict[str, Any] = {"configured": True, "provider": self.id, "instances": instances}
        if tier_errors:
            result["regionErrors"] = tier_errors
            if not instances:
                result["error"] = "; ".join(f"{k}: {v}" for k, v in tier_errors.items())
        return result

    def get_pro_status(self, instance_uuid: str) -> dict[str, Any]:
        dev_tok = self._dev_token()
        if not dev_tok:
            return {"configured": False, "provider": self.id, "message": "AUTODL_DEV_TOKEN not configured"}
        qs = urlencode({"instance_uuid": str(instance_uuid)})
        data = self._call(
            self._dev_base,
            f"/api/v1/dev/instance/pro/status?{qs}",
            method="GET",
            token=dev_tok,
            idempotent=True,
        )
        return {"configured": True, "provider": self.id, "instanceUuid": instance_uuid, "status": data}

    def get_wallet(self, *, force_refresh: bool = False) -> dict[str, Any]:
        web_tok = self._web_token()
        if not web_tok:
            return {"configured": False, "provider": self.id, "balance": None, "currency": "CNY"}
        if not force_refresh and self._wallet_cache_ttl_s > 0.0:
            now_m = time.monotonic()
            with self._lock:
                cached = self._wallet_cache
                if cached is not None and (now_m - cached[0]) < self._wallet_cache_ttl_s:
                    return copy.deepcopy(cached[1])
        data = self._call(
            self._www_base,
            "/api/v1/wallet",
            method="GET",
            token=web_tok,
            extra_headers={"AppVersion": self._app_version()},
            idempotent=True,
        )
        raw_assets = (data or {}).get("assets") if isinstance(data, Mapping) else 0
        assets_milli = _float_or_default(raw_assets, 0.0)
        result = {
            "configured": True,
            "provider": self.id,
            "balance": round(assets_milli / 1000.0, 2),
            "currency": "CNY",
        }
        if self._wallet_cache_ttl_s > 0.0:
            with self._lock:
                self._wallet_cache = (time.monotonic(), copy.deepcopy(result))
        return result

    def list_bills(self, *, date_from: str = "", date_to: str = "", page_index: int = 1, page_size: int = 20) -> dict[str, Any]:
        web_tok = self._web_token()
        if not web_tok:
            return {"configured": False, "provider": self.id, "bills": [], "currency": "CNY"}
        body: dict[str, Any] = {"page_index": int(page_index), "page_size": int(page_size)}
        if date_from:
            body["date_from"] = date_from
        if date_to:
            body["date_to"] = date_to
        data = self._call(
            self._www_base,
            "/api/v1/bill/list",
            method="POST",
            body=body,
            token=web_tok,
            extra_headers={"AppVersion": self._app_version()},
            idempotent=True,
        )
        raw_rows = data.get("list") if isinstance(data, Mapping) else []
        normalized: list[dict[str, Any]] = []
        for row in raw_rows or []:
            if not isinstance(row, Mapping):
                continue
            item = dict(row)
            amt_val = num_or_null(item.get("amount"))
            if amt_val is not None:
                item["amountCny"] = round(amt_val / 1000.0, 3)
            item.setdefault("currency", "CNY")
            normalized.append(item)
        return {"configured": True, "provider": self.id, "bills": normalized, "currency": "CNY"}

    def get_ssh_info(self, instance_uuid: str) -> dict[str, Any]:
        res = self.list_instances()
        if not res.get("configured"):
            return res
        found = next((i for i in res["instances"] if i["id"] == instance_uuid), None)
        if not found:
            raise KeyError(f"AutoDL instance not found: {instance_uuid}")
        return {"configured": True, "provider": self.id, "instanceId": instance_uuid, "ssh": found.get("ssh")}

    def power_action(self, instance_uuid: str, action: str, *, tier: str | None = None) -> dict[str, Any]:
        web_tok = self._web_token()
        dev_tok = self._dev_token()
        if not web_tok and not dev_tok:
            return {"configured": False, "ok": False, "provider": self.id, "message": "AutoDL credentials not configured"}

        act = str(action).strip().lower()
        resolved_tier = str(tier or "").strip().lower()
        if not resolved_tier:
            resolved_tier = self._get_tier(instance_uuid) or ""
        if not resolved_tier and web_tok and dev_tok:
            # Cold-start cache miss with both Standard & Pro tokens configured:
            # populate `_tier_by_id` via `list_instances()` instead of blindly defaulting to standard.
            try:
                self.list_instances()
            except Exception:
                pass
            resolved_tier = self._get_tier(instance_uuid) or ""
        eff_tier = resolved_tier or ("pro" if (dev_tok and not web_tok) else "standard")

        if eff_tier == "pro":
            if not dev_tok:
                raise RuntimeError("AUTODL_DEV_TOKEN is required for AutoDL Pro instances")
            pro_paths = {
                "on": "/api/v1/dev/instance/pro/power_on",
                "off": "/api/v1/dev/instance/pro/power_off",
                "release": "/api/v1/dev/instance/pro/release",
            }
            if act not in pro_paths:
                raise ValueError(f"Unsupported AutoDL Pro power action: {action!r}")
            data = self._call(self._dev_base, pro_paths[act], method="POST", body={"instance_uuid": instance_uuid}, token=dev_tok)
            with self._lock:
                self._wallet_cache = None
            return {"configured": True, "ok": True, "provider": self.id, "tier": "pro", "instanceId": instance_uuid, "action": act, "data": data}

        if not web_tok:
            raise RuntimeError("AUTODL_WEB_TOKEN is required for AutoDL Standard instances")
        hdrs = {"AppVersion": self._app_version()}
        if act == "on":
            data = self._call(self._www_base, "/api/v1/instance/power_on", method="POST", body={"instance_uuid": instance_uuid}, token=web_tok, extra_headers=hdrs)
        elif act == "non_gpu":
            data = self._call(self._www_base, "/api/v1/instance/power_on", method="POST", body={"instance_uuid": instance_uuid, "payload": "non_gpu"}, token=web_tok, extra_headers=hdrs)
        elif act == "off":
            data = self._call(self._www_base, "/api/v1/instance/power_off", method="POST", body={"instance_uuid": instance_uuid}, token=web_tok, extra_headers=hdrs)
        elif act == "release":
            data = self._call(self._www_base, "/api/v1/instance/release", method="POST", body={"instance_uuid": instance_uuid}, token=web_tok, extra_headers=hdrs)
        else:
            raise ValueError(f"Unsupported AutoDL power action: {action!r}")
        with self._lock:
            self._wallet_cache = None
        return {"configured": True, "ok": True, "provider": self.id, "tier": "standard", "instanceId": instance_uuid, "action": act, "data": data}

    def start(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}
        with self._lock:
            self._wallet_cache = None

    def refresh(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}
        with self._lock:
            self._wallet_cache = None

    def stop(self) -> None:
        with self._lock:
            pool = self._tier_pool
            self._tier_pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=False)
