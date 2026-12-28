"""Lightweight Python stdlib AutoDL cloud provider (aligned with autodl-rent/references/api.md).

Never hardcodes or logs any Token/password. Gracefully reports `configured: False` when
neither `AUTODL_WEB_TOKEN` nor `AUTODL_DEV_TOKEN` (nor plugin config tokens) is provided.
Isolates Standard vs Pro API errors, splits `proxy_host:port`, paginates safely,
normalizes bill currencies, and enforces strict `http(s)://` URL validation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

AUTODL_WWW = "https://www.autodl.com"
AUTODL_DEV = "https://api.autodl.com"
_MAX_PAGES = 10
_MAX_TIER_CACHE = 4096


def _validate_http_url(url: str) -> str:
    parsed = urlsplit(str(url or "").strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"AutoDL URL must use http:// or https:// scheme: {url!r}")
    return str(url).strip()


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


def _default_http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    safe_url = _validate_http_url(url)
    req_headers = {"Content-Type": "application/json", **(dict(headers) if headers else {})}
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(safe_url, data=payload, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RuntimeError("AutoDL returned non-object JSON payload")
            return parsed
    except HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"AutoDL HTTP {exc.code}: {err_text}") from exc
    except URLError as exc:
        raise RuntimeError(f"AutoDL network error: {exc.reason}") from exc
    except ValueError as exc:
        raise RuntimeError(f"AutoDL invalid JSON response: {exc}") from exc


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
    }

    def __init__(
        self,
        *,
        web_token: str | None = None,
        dev_token: str | None = None,
        app_version: str = "0.0.0",
        www_base: str | None = None,
        dev_base: str | None = None,
        timeout_s: float = 25.0,
        non_gpu_price: float = 0.1,
        http_client: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self._explicit_web_token = web_token
        self._explicit_dev_token = dev_token
        self._www_base = _validate_http_url(www_base).rstrip("/") if www_base else AUTODL_WWW
        self._dev_base = _validate_http_url(dev_base).rstrip("/") if dev_base else AUTODL_DEV
        self.app_version = app_version
        self.timeout_s = timeout_s
        self.default_non_gpu_price = max(0.0, float(non_gpu_price))
        self._http = http_client or _default_http_json
        self._cfg: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._tier_by_id: dict[str, str] = {}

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

    def _call(self, base: str, path: str, *, method: str = "GET", body: Any = None, token: str = "", extra_headers: Mapping[str, str] | None = None) -> Any:
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = token
        if extra_headers:
            headers.update(extra_headers)
        res = self._http(f"{base}{path}", method=method, headers=headers, body=body, timeout_s=self.timeout_s)
        code = res.get("code")
        if code != "Success":
            raise RuntimeError(f"AutoDL {path}: {res.get('msg') or code}")
        return res.get("data")

    def list_instances(self, *, page_index: int = 1, page_size: int = 50) -> dict[str, Any]:
        web_tok = self._web_token()
        dev_tok = self._dev_token()
        if not web_tok and not dev_tok:
            return {"configured": False, "provider": self.id, "instances": [], "message": "AutoDL credentials not configured"}

        instances: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        tier_errors: dict[str, str] = {}
        eff_page_size = max(1, min(100, int(page_size)))

        if web_tok:
            try:
                cur_page = max(1, int(page_index))
                for _ in range(_MAX_PAGES):
                    data = self._call(
                        self._www_base,
                        "/api/v1/instance",
                        method="POST",
                        body={"page_index": cur_page, "page_size": eff_page_size},
                        token=web_tok,
                        extra_headers={"AppVersion": self._app_version()},
                    )
                    rows = data.get("list") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
                    added = 0
                    for r in rows or []:
                        if not isinstance(r, Mapping):
                            continue
                        inst_id = str(r.get("uuid") or r.get("instance_uuid") or "").strip()
                        if not inst_id or inst_id in seen_ids:
                            continue
                        seen_ids.add(inst_id)
                        self._set_tier(inst_id, "standard")
                        added += 1
                        host, port = _split_host_port(
                            str(r.get("proxy_host") or r.get("ssh_host") or ""),
                            r.get("ssh_port") or 22,
                        )
                        raw_price = r.get("payg_price")
                        price_milli = float(raw_price) if (isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool)) else 0.0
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
                        instances.append(
                            {
                                "id": inst_id,
                                "provider": self.id,
                                "tier": "standard",
                                "name": str(r.get("machine_alias") or inst_id),
                                "region": str(r.get("region_name") or r.get("region_sign") or ""),
                                "status": str(r.get("status") or "unknown"),
                                "gpuName": gpu_name,
                                "gpuCount": int(r.get("req_gpu_amount") or r.get("gpu_count") or 0),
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
                    max_page = int(data.get("max_page") or 1) if isinstance(data, Mapping) else 1
                    if added == 0 or cur_page >= max_page or len(rows or []) < eff_page_size:
                        break
                    cur_page += 1
            except Exception as exc:
                tier_errors["standard"] = str(exc)

        if dev_tok:
            try:
                cur_page = max(1, int(page_index))
                for _ in range(_MAX_PAGES):
                    data = self._call(
                        self._dev_base,
                        "/api/v1/dev/instance/pro/list",
                        method="POST",
                        body={"page_index": cur_page, "page_size": eff_page_size},
                        token=dev_tok,
                    )
                    rows = data.get("list") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
                    added = 0
                    for r in rows or []:
                        if not isinstance(r, Mapping):
                            continue
                        inst_id = str(r.get("instance_uuid") or r.get("uuid") or "").strip()
                        if not inst_id or inst_id in seen_ids:
                            continue
                        seen_ids.add(inst_id)
                        self._set_tier(inst_id, "pro")
                        added += 1
                        pro_start_mode = str(r.get("start_mode") or "").strip()
                        pro_gpu_name = str(
                            r.get("snapshot_gpu_alias_name")
                            or r.get("gpu_name")
                            or r.get("gpu_type")
                            or ""
                        ).strip()
                        instances.append(
                            {
                                "id": inst_id,
                                "provider": self.id,
                                "tier": "pro",
                                "name": str(r.get("name") or inst_id),
                                "region": str(r.get("data_center") or ""),
                                "status": str(r.get("status") or "unknown"),
                                "gpuName": pro_gpu_name,
                                "gpuCount": int(r.get("gpu_count") or 0),
                                "startMode": pro_start_mode,
                                "nonGpuMode": pro_start_mode.lower() == "non_gpu",
                                "currency": "CNY",
                                "ssh": {"commandHint": str(r.get("ssh_command") or "")},
                            }
                        )
                    max_page = int(data.get("max_page") or 1) if isinstance(data, Mapping) else 1
                    if added == 0 or cur_page >= max_page or len(rows or []) < eff_page_size:
                        break
                    cur_page += 1
            except Exception as exc:
                tier_errors["pro"] = str(exc)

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
        data = self._call(self._dev_base, f"/api/v1/dev/instance/pro/status?{qs}", method="GET", token=dev_tok)
        return {"configured": True, "provider": self.id, "instanceUuid": instance_uuid, "status": data}

    def get_wallet(self) -> dict[str, Any]:
        web_tok = self._web_token()
        if not web_tok:
            return {"configured": False, "provider": self.id, "balance": None, "currency": "CNY"}
        data = self._call(
            self._www_base,
            "/api/v1/wallet",
            method="GET",
            token=web_tok,
            extra_headers={"AppVersion": self._app_version()},
        )
        raw_assets = (data or {}).get("assets") if isinstance(data, Mapping) else 0
        assets_milli = float(raw_assets) if (isinstance(raw_assets, (int, float)) and not isinstance(raw_assets, bool)) else 0.0
        return {
            "configured": True,
            "provider": self.id,
            "balance": round(assets_milli / 1000.0, 2),
            "currency": "CNY",
        }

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
        )
        raw_rows = data.get("list") if isinstance(data, Mapping) else []
        normalized: list[dict[str, Any]] = []
        for row in raw_rows or []:
            if not isinstance(row, Mapping):
                continue
            item = dict(row)
            if "amount" in item and not isinstance(item["amount"], bool) and isinstance(item["amount"], (int, float)):
                item["amountCny"] = round(float(item["amount"]) / 1000.0, 3)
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
        eff_tier = str(tier or self._get_tier(instance_uuid) or ("pro" if (dev_tok and not web_tok) else "standard")).strip().lower()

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
        return {"configured": True, "ok": True, "provider": self.id, "tier": "standard", "instanceId": instance_uuid, "action": act, "data": data}

    def start(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def refresh(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def stop(self) -> None:
        pass
