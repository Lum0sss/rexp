"""Lightweight Python stdlib MornAI cloud provider (graceful unconfigured mode)."""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Mapping
from urllib.parse import quote

from rexp.hub.kernel.contracts import num_or_null
from rexp.hub.plugins.providers._http import (
    DEFAULT_IDEMPOTENT_RETRIES,
    DEFAULT_RETRY_BACKOFF_S,
    http_json_request,
    validate_http_url,
)

DEFAULT_MORNAI_BASE = "https://api.mornai.cn"
_MORNAI_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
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
    return validate_http_url(url, provider_label="MornAI")


def _safe_port(raw_port: Any) -> int:
    if isinstance(raw_port, bool) or raw_port in (None, ""):
        return 22
    try:
        val = int(raw_port)
        return val if 1 <= val <= 65535 else 22
    except (TypeError, ValueError):
        return 22


def _default_http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout_s: float = 15.0,
    idempotent: bool | None = None,
    retries: int = DEFAULT_IDEMPOTENT_RETRIES,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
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
        retries=retries,
        retry_backoff_s=retry_backoff_s,
        provider_label="MornAI",
    )


class MornAIProvider:
    id = "mornai"
    name = "MornAI (晨涧云)"
    version = "0.2.0"
    description = "晨涧云轻量封装（支持按时/按天双价格口径、实例只读与开关机；未配凭据自动降级）。"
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
        "slurmAttachable": True,
    }

    def __init__(
        self,
        *,
        token: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 15.0,
        retries: int = DEFAULT_IDEMPOTENT_RETRIES,
        retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
        http_client: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self._explicit_token = token
        self._explicit_base_url = _validate_http_url(base_url).rstrip("/") if base_url else None
        self.timeout_s = timeout_s
        self.retries = max(0, int(retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._custom_http = http_client is not None
        self._http = http_client or _default_http_json
        self._cfg: dict[str, Any] = {}

    def _token(self) -> str:
        return (
            self._explicit_token
            or str(self._cfg.get("token") or "")
            or os.environ.get("MORNAI_TOKEN", "").strip()
        )

    def _base_url(self) -> str:
        raw = (
            self._explicit_base_url
            or str(self._cfg.get("baseUrl") or "")
            or os.environ.get("MORNAI_BASE_URL", "").strip()
            or DEFAULT_MORNAI_BASE
        )
        return _validate_http_url(raw).rstrip("/")

    def is_configured(self) -> bool:
        return bool(self._token())

    def provider_status(self) -> dict[str, Any]:
        configured = self.is_configured()
        return {
            "id": self.id,
            "name": self.name,
            "configured": configured,
            "capabilities": dict(self.capabilities),
            "message": "" if configured else "未配置 MORNAI_TOKEN，已静默待机",
        }

    def _call(
        self,
        path: str,
        *,
        method: str = "GET",
        body: Any = None,
        idempotent: bool | None = None,
    ) -> Any:
        tok = self._token()
        headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        if self._custom_http:
            res = self._http(f"{self._base_url()}{path}", method=method, headers=headers, body=body, timeout_s=self.timeout_s)
        else:
            res = _default_http_json(
                f"{self._base_url()}{path}",
                method=method,
                headers=headers,
                body=body,
                timeout_s=self.timeout_s,
                idempotent=idempotent,
                retries=self.retries,
                retry_backoff_s=self.retry_backoff_s,
            )
        if res.get("ok") is False:
            raise RuntimeError(f"MornAI {path}: {res.get('error') or res.get('message') or res.get('msg') or 'request failed'}")
        if res.get("code") not in (0, "0", 200, "Success", None) and res.get("ok") is not True:
            raise RuntimeError(f"MornAI {path}: {res.get('message') or res.get('msg') or res.get('code')}")
        return res.get("data", res)

    def list_instances(self) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "provider": self.id, "instances": [], "message": "MornAI credentials not configured"}
        data = self._call("/api/v1/instances", method="GET")
        rows = data.get("list") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
        instances: list[dict[str, Any]] = []
        for r in rows or []:
            if not isinstance(r, Mapping):
                continue
            inst_id = str(r.get("id") or r.get("instanceId") or "").strip()
            if not inst_id:
                continue
            price_unit = str(r.get("priceUnit") or r.get("billing_unit") or "hour").lower()
            raw_price_val = num_or_null(r.get("price"))
            if raw_price_val is None:
                raw_price_val = num_or_null(r.get("hourlyPrice"))
            raw_price = raw_price_val if raw_price_val is not None else 0.0
            hourly = round(raw_price / 24.0, 3) if price_unit == "day" else round(raw_price, 3)
            host = str(r.get("sshHost") or r.get("host") or "").strip()
            port = _safe_port(r.get("sshPort") if r.get("sshPort") is not None else r.get("port"))
            ssh_user = str(r.get("sshUser") or "root").strip() or "root"
            instances.append(
                {
                    "id": inst_id,
                    "provider": self.id,
                    "name": str(r.get("name") or inst_id),
                    "region": str(r.get("region") or ""),
                    "status": _normalize_status(r.get("status")),
                    "gpuName": str(r.get("gpuName") or ""),
                    "gpuCount": max(0, _int_or_default(r.get("gpuCount"), 0)),
                    "hourlyPrice": hourly,
                    "priceUnit": price_unit,
                    "currency": "CNY",
                    "ssh": {
                        "host": host,
                        "port": port,
                        "user": ssh_user,
                        "commandHint": f"ssh -p {port} {ssh_user}@{host}" if host else "",
                    },
                }
            )
        return {"configured": True, "provider": self.id, "instances": instances}

    def get_wallet(self) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "provider": self.id, "balance": None, "currency": "CNY"}
        data = self._call("/api/v1/wallet", method="GET") or {}
        bal = _float_or_default(data.get("balance"), 0.0) if isinstance(data, Mapping) else 0.0
        return {"configured": True, "provider": self.id, "balance": round(bal, 2), "currency": "CNY"}

    def get_ssh_info(self, instance_id: str) -> dict[str, Any]:
        res = self.list_instances()
        if not res.get("configured"):
            return res
        found = next((i for i in res["instances"] if i["id"] == instance_id), None)
        if not found:
            raise KeyError(f"MornAI instance not found: {instance_id}")
        return {"configured": True, "provider": self.id, "instanceId": instance_id, "ssh": found.get("ssh")}

    def power_action(self, instance_id: str, action: str) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "ok": False, "provider": self.id, "message": "MornAI credentials not configured"}
        clean_id = str(instance_id or "").strip()
        if not _MORNAI_ID_RE.fullmatch(clean_id):
            raise ValueError(f"Invalid MornAI instance_id: {instance_id!r}")
        act = str(action).strip().lower()
        if act not in ("on", "off", "release"):
            raise ValueError(f"Unsupported MornAI power action: {action!r}")
        encoded_id = quote(clean_id, safe="")
        data = self._call(f"/api/v1/instances/{encoded_id}/{act}", method="POST", body={}, idempotent=False)
        return {"configured": True, "ok": True, "provider": self.id, "instanceId": clean_id, "action": act, "data": data}

    def start(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def refresh(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def stop(self) -> None:
        pass
