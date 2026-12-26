"""Lightweight Python stdlib AutoDL cloud provider (aligned with autodl-rent/references/api.md).

Never hardcodes or logs any Token/password. Gracefully reports `configured: False` when
neither `AUTODL_WEB_TOKEN` nor `AUTODL_DEV_TOKEN` (nor plugin config tokens) is provided.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

AUTODL_WWW = "https://www.autodl.com"
AUTODL_DEV = "https://api.autodl.com"


def _default_http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    req_headers = {"Content-Type": "application/json", **(dict(headers) if headers else {})}
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=payload, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {}
    except HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"AutoDL HTTP {exc.code}: {err_text}") from exc
    except URLError as exc:
        raise RuntimeError(f"AutoDL network error: {exc.reason}") from exc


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
        timeout_s: float = 15.0,
        http_client: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self._explicit_web_token = web_token
        self._explicit_dev_token = dev_token
        self.app_version = app_version
        self.timeout_s = timeout_s
        self._http = http_client or _default_http_json
        self._cfg: dict[str, Any] = {}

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

    def is_configured(self) -> bool:
        return bool(self._web_token() or self._dev_token())

    def provider_status(self) -> dict[str, Any]:
        has_web = bool(self._web_token())
        has_dev = bool(self._dev_token())
        return {
            "id": self.id,
            "name": self.name,
            "configured": has_web or has_dev,
            "hasWebToken": has_web,
            "hasDevToken": has_dev,
            "capabilities": dict(self.capabilities),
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
        if web_tok:
            data = self._call(
                AUTODL_WWW,
                "/api/v1/instance",
                method="POST",
                body={"page_index": int(page_index), "page_size": int(page_size)},
                token=web_tok,
                extra_headers={"AppVersion": self.app_version},
            )
            rows = data.get("list") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
            for r in rows or []:
                if not isinstance(r, Mapping):
                    continue
                inst_id = str(r.get("uuid") or r.get("instance_uuid") or "")
                if not inst_id or inst_id in seen_ids:
                    continue
                seen_ids.add(inst_id)
                host = str(r.get("proxy_host") or r.get("ssh_host") or "")
                port = int(r.get("ssh_port") or 22)
                price_milli = float(r.get("payg_price") or 0)
                instances.append(
                    {
                        "id": inst_id,
                        "provider": self.id,
                        "tier": "standard",
                        "name": str(r.get("machine_alias") or inst_id),
                        "region": str(r.get("region_name") or r.get("region_sign") or ""),
                        "status": str(r.get("status") or "unknown"),
                        "gpuName": str(r.get("gpu_name") or ""),
                        "gpuCount": int(r.get("req_gpu_amount") or r.get("gpu_count") or 0),
                        # AutoDL payg_price is consistently in milli-CNY (yuan * 1000)
                        "hourlyPrice": round(price_milli / 1000.0, 3),
                        "currency": "CNY",
                        "startMode": str(r.get("start_mode") or ""),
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
        if dev_tok:
            data = self._call(
                AUTODL_DEV,
                "/api/v1/dev/instance/pro/list",
                method="POST",
                body={"page_index": int(page_index), "page_size": int(page_size)},
                token=dev_tok,
            )
            rows = data.get("list") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
            for r in rows or []:
                if not isinstance(r, Mapping):
                    continue
                inst_id = str(r.get("instance_uuid") or r.get("uuid") or "")
                if not inst_id or inst_id in seen_ids:
                    continue
                seen_ids.add(inst_id)
                instances.append(
                    {
                        "id": inst_id,
                        "provider": self.id,
                        "tier": "pro",
                        "name": str(r.get("name") or inst_id),
                        "region": str(r.get("data_center") or ""),
                        "status": str(r.get("status") or "unknown"),
                        "gpuName": str(r.get("gpu_name") or ""),
                        "gpuCount": int(r.get("gpu_count") or 0),
                        "currency": "CNY",
                        "ssh": {"commandHint": str(r.get("ssh_command") or "")},
                    }
                )

        return {"configured": True, "provider": self.id, "instances": instances}

    def get_pro_status(self, instance_uuid: str) -> dict[str, Any]:
        dev_tok = self._dev_token()
        if not dev_tok:
            return {"configured": False, "provider": self.id, "message": "AUTODL_DEV_TOKEN not configured"}
        qs = urlencode({"instance_uuid": str(instance_uuid)})
        # Query string is mandatory for AutoDL Pro GET status/snapshot endpoints
        data = self._call(AUTODL_DEV, f"/api/v1/dev/instance/pro/status?{qs}", method="GET", token=dev_tok)
        return {"configured": True, "provider": self.id, "instanceUuid": instance_uuid, "status": data}

    def get_wallet(self) -> dict[str, Any]:
        web_tok = self._web_token()
        if not web_tok:
            return {"configured": False, "provider": self.id, "balance": None, "currency": "CNY"}
        data = self._call(
            AUTODL_WWW,
            "/api/v1/wallet",
            method="GET",
            token=web_tok,
            extra_headers={"AppVersion": self.app_version},
        )
        assets_milli = float((data or {}).get("assets") or 0) if isinstance(data, Mapping) else 0.0
        return {
            "configured": True,
            "provider": self.id,
            "balance": round(assets_milli / 1000.0, 2),
            "currency": "CNY",
        }

    def list_bills(self, *, date_from: str = "", date_to: str = "", page_index: int = 1, page_size: int = 20) -> dict[str, Any]:
        web_tok = self._web_token()
        if not web_tok:
            return {"configured": False, "provider": self.id, "bills": []}
        body: dict[str, Any] = {"page_index": int(page_index), "page_size": int(page_size)}
        if date_from:
            body["date_from"] = date_from
        if date_to:
            body["date_to"] = date_to
        data = self._call(
            AUTODL_WWW,
            "/api/v1/bill/list",
            method="POST",
            body=body,
            token=web_tok,
            extra_headers={"AppVersion": self.app_version},
        )
        rows = data.get("list") if isinstance(data, Mapping) else []
        return {"configured": True, "provider": self.id, "bills": rows or []}

    def get_ssh_info(self, instance_uuid: str) -> dict[str, Any]:
        res = self.list_instances()
        if not res.get("configured"):
            return res
        found = next((i for i in res["instances"] if i["id"] == instance_uuid), None)
        if not found:
            raise KeyError(f"AutoDL instance not found: {instance_uuid}")
        return {"configured": True, "provider": self.id, "instanceId": instance_uuid, "ssh": found.get("ssh")}

    def power_action(self, instance_uuid: str, action: str) -> dict[str, Any]:
        web_tok = self._web_token()
        if not web_tok:
            return {"configured": False, "ok": False, "provider": self.id, "message": "AUTODL_WEB_TOKEN not configured"}
        act = str(action).strip().lower()
        hdrs = {"AppVersion": self.app_version}
        if act == "on":
            data = self._call(AUTODL_WWW, "/api/v1/instance/power_on", method="POST", body={"instance_uuid": instance_uuid}, token=web_tok, extra_headers=hdrs)
        elif act == "non_gpu":
            data = self._call(AUTODL_WWW, "/api/v1/instance/power_on", method="POST", body={"instance_uuid": instance_uuid, "payload": "non_gpu"}, token=web_tok, extra_headers=hdrs)
        elif act == "off":
            data = self._call(AUTODL_WWW, "/api/v1/instance/power_off", method="POST", body={"instance_uuid": instance_uuid}, token=web_tok, extra_headers=hdrs)
        elif act == "release":
            data = self._call(AUTODL_WWW, "/api/v1/instance/release", method="POST", body={"instance_uuid": instance_uuid}, token=web_tok, extra_headers=hdrs)
        else:
            raise ValueError(f"Unsupported AutoDL power action: {action!r}")
        return {"configured": True, "ok": True, "provider": self.id, "instanceId": instance_uuid, "action": act, "data": data}

    def start(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def refresh(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def stop(self) -> None:
        pass
