"""Lightweight Python stdlib SCNet cloud provider (aligned with scnet-rent/references/api.md).

Implements AK/SK HMAC-SHA256 signing (`accessKey`, `timestamp`, `user` compact JSON),
regional token caching with `expireTime` (ms), `/ac/openapi/v2/center` discovery,
and Notebook list/detail/start/stop/release. Never hardcodes or logs AK/SK/tokens!
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import threading
import time
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SCNET_API = "https://api.scnet.cn"
SCNET_WWW = "https://www.scnet.cn"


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


def _default_http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout_s: float = 20.0,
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
        raise RuntimeError(f"SCNet HTTP {exc.code}: {err_text}") from exc
    except URLError as exc:
        raise RuntimeError(f"SCNet network error: {exc.reason}") from exc


class SCNetProvider:
    id = "scnet"
    name = "SCNet (国家超算互联网 DCU/HPC)"
    version = "0.2.0"
    description = "国家超算互联网 AK/SK 轻量封装（区域 token、Notebook 列表/详情/启停释放；未配凭据自动降级）。"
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
    }

    def __init__(
        self,
        *,
        user: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        timeout_s: float = 20.0,
        http_client: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self._explicit_user = user
        self._explicit_ak = access_key
        self._explicit_sk = secret_key
        self.timeout_s = timeout_s
        self._http = http_client or _default_http_json
        self._lock = threading.RLock()
        self._cfg: dict[str, Any] = {}
        self._tokens_cache: list[dict[str, Any]] = []
        self._centers_cache: dict[str, dict[str, Any]] = {}

    def _creds(self) -> tuple[str, str, str]:
        user = self._explicit_user or str(self._cfg.get("user") or "") or os.environ.get("SCNET_USER", "").strip()
        ak = self._explicit_ak or str(self._cfg.get("accessKey") or "") or os.environ.get("SCNET_AK", "").strip()
        sk = self._explicit_sk or str(self._cfg.get("secretKey") or "") or os.environ.get("SCNET_SK", "").strip()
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

    def _call(self, url: str, *, method: str = "GET", body: Any = None, token: str = "", headers: Mapping[str, str] | None = None) -> Any:
        req_headers: dict[str, str] = {}
        if token:
            req_headers["token"] = token
        if headers:
            req_headers.update(headers)
        res = self._http(url, method=method, headers=req_headers, body=body, timeout_s=self.timeout_s)
        if str(res.get("code")) != "0":
            raise RuntimeError(f"SCNet {url}: {res.get('code')} {res.get('msg')}")
        return res.get("data")

    def _get_tokens(self) -> list[dict[str, Any]]:
        now_ms = int(time.time() * 1000)
        with self._lock:
            if self._tokens_cache and all(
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
            f"{SCNET_API}/api/user/v3/tokens",
            method="POST",
            headers={"user": user, "accessKey": ak, "signature": sig, "timestamp": ts},
        )
        fresh = list(data or [])
        with self._lock:
            self._tokens_cache = fresh
            return list(self._tokens_cache)

    def _region_token(self, cluster_id: str) -> str:
        for item in self._get_tokens():
            if str(item.get("clusterId")) == str(cluster_id) and item.get("token"):
                return str(item["token"])
        raise RuntimeError(f"SCNet region token unavailable for cluster {cluster_id}")

    def _get_center(self, cluster_id: str) -> dict[str, Any]:
        cid = str(cluster_id)
        with self._lock:
            cached = self._centers_cache.get(cid)
            if cached and (time.time() - cached.get("_at", 0)) < 3600:
                return dict(cached)
        data = self._call(f"{SCNET_WWW}/ac/openapi/v2/center", token=self._region_token(cid)) or {}

        def _pick(items: Any) -> str:
            if not isinstance(items, list) or not items:
                return ""
            for u in items:
                if isinstance(u, Mapping) and str(u.get("enable")).lower() == "true" and u.get("url"):
                    return str(u["url"])
            first = items[0]
            return str(first.get("url") or "") if isinstance(first, Mapping) else ""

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

    def _ai_base(self, cluster_id: str) -> str:
        raw = self._get_center(cluster_id).get("aiUrl", "").rstrip("/")
        if not raw:
            raise RuntimeError(f"SCNet region {cluster_id} does not expose an aiUrl")
        if raw.endswith("/ai"):
            raw = raw[:-3]
        return f"{raw}/ai/openapi/v2"

    def list_instances(self) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "provider": self.id, "instances": [], "message": "SCNet credentials not configured"}
        regions = [t for t in self._get_tokens() if str(t.get("clusterId")) != "0" and t.get("token")]
        instances: list[dict[str, Any]] = []
        region_errors: dict[str, str] = {}
        for r in regions:
            cid = str(r["clusterId"])
            try:
                base = self._ai_base(cid)
                token = str(r["token"])
                page = 1
                seen: set[str] = set()
                while True:
                    data = self._call(f"{base}/notebook/list?size=100&page={page}", token=token) or {}
                    records = data.get("records") or []
                    total = int(data.get("total") or len(records))
                    before = len(seen)
                    for row in records:
                        nid = str(row.get("id") or "")
                        if not nid or nid in seen:
                            continue
                        seen.add(nid)
                        instances.append(
                            {
                                "id": nid,
                                "provider": self.id,
                                "clusterId": cid,
                                "name": str(row.get("notebookName") or nid),
                                "region": str(r.get("clusterName") or cid),
                                "status": str(row.get("notebookStatus") or "unknown"),
                                "gpuName": str(row.get("acceleratorMode") or row.get("acceleratorType") or "DCU"),
                                "gpuCount": int(row.get("acceleratorNumber") or 0),
                                "resourceGroupCode": str(row.get("resourceGroupCode") or ""),
                                "currency": "CNY",
                            }
                        )
                    if len(seen) >= total or len(seen) == before:
                        break
                    page += 1
            except Exception as exc:
                region_errors[cid] = str(exc)
                continue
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
                        "ssh": {
                            "sshUrl": detail.get("sshUrl"),
                            "serviceIp": detail.get("serviceIp"),
                            "node": detail.get("node"),
                            "hasPassword": bool(detail.get("sshPassword")),
                        },
                    }
            except Exception:
                continue
        raise KeyError(f"SCNet notebook not found: {notebook_id}")

    def power_action(self, notebook_id: str, action: str, *, cluster_id: str | None = None) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "ok": False, "provider": self.id, "message": "SCNet credentials not configured"}
        if cluster_id is not None and str(cluster_id).strip() != "":
            cid = str(cluster_id).strip()
            if not re.fullmatch(r"\d+", cid):
                raise ValueError(f"Invalid SCNet cluster_id: {cluster_id!r}")
        else:
            # Resolve owning region cluster explicitly via notebook listing when cluster_id is omitted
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
                f"{SCNET_WWW}/ac/openapi/v2/notebook/actions/start",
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
                body={"notebookId": notebook_id, "saveEnv": False},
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

    def start(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def refresh(self, ctx: Any) -> None:
        self._cfg = ctx.get_plugin_config() or {}

    def stop(self) -> None:
        pass
