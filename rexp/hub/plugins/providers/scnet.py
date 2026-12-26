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
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

SCNET_API = "https://api.scnet.cn"
SCNET_WWW = "https://www.scnet.cn"
_MAX_PAGES = 50
_SSH_CMD_RE = re.compile(r"ssh\s+(?:-p\s+(\d+)\s+)?(?:([^@\s]+)@)?([^\s:]+)(?::(\d+))?", re.IGNORECASE)


def _validate_http_url(url: str) -> str:
    parsed = urlsplit(str(url or "").strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"SCNet URL must use http:// or https:// scheme: {url!r}")
    return str(url).strip()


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
    timeout_s: float = 20.0,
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
                raise RuntimeError("SCNet returned non-object JSON payload")
            return parsed
    except HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"SCNet HTTP {exc.code}: {err_text}") from exc
    except URLError as exc:
        raise RuntimeError(f"SCNet network error: {exc.reason}") from exc
    except ValueError as exc:
        raise RuntimeError(f"SCNet invalid JSON response: {exc}") from exc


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
        api_base: str | None = None,
        www_base: str | None = None,
        timeout_s: float = 20.0,
        http_client: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self._explicit_user = user
        self._explicit_ak = access_key
        self._explicit_sk = secret_key
        self._api_base = _validate_http_url(api_base).rstrip("/") if api_base else SCNET_API
        self._www_base = _validate_http_url(www_base).rstrip("/") if www_base else SCNET_WWW
        self.timeout_s = timeout_s
        self._http = http_client or _default_http_json
        self._lock = threading.RLock()
        self._token_fetch_lock = threading.Lock()
        self._cfg: dict[str, Any] = {}
        self._tokens_cache: list[dict[str, Any]] = []
        self._centers_cache: dict[str, dict[str, Any]] = {}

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

    def _call(self, url: str, *, method: str = "GET", body: Any = None, token: str = "", headers: Mapping[str, str] | None = None) -> Any:
        req_headers: dict[str, str] = {}
        if token:
            req_headers["token"] = token
        if headers:
            req_headers.update(headers)
        res = self._http(url, method=method, headers=req_headers, body=body, timeout_s=self.timeout_s)
        if str(res.get("code")) != "0":
            raise RuntimeError(f"SCNet {_strip_url_query(url)}: {res.get('code')} {res.get('msg')}")
        return res.get("data")

    def _get_tokens(self) -> list[dict[str, Any]]:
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
            )
            fresh = [item for item in data if isinstance(item, Mapping)] if isinstance(data, list) else []
            with self._lock:
                # Only cache if at least one non-empty token was returned
                if any(bool(c.get("token")) for c in fresh):
                    self._tokens_cache = fresh
                else:
                    self._tokens_cache = []
                return list(fresh)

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
        data = self._call(f"{self._www_base}/ac/openapi/v2/center", token=self._region_token(cid)) or {}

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

    def _ai_base(self, cluster_id: str) -> str:
        raw = self._get_center(cluster_id).get("aiUrl", "").rstrip("/")
        if not raw:
            raise RuntimeError(f"SCNet region {cluster_id} does not expose an enabled aiUrl")
        _validate_http_url(raw)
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
                while page <= _MAX_PAGES:
                    data = self._call(f"{base}/notebook/list?size=100&page={page}", token=token) or {}
                    records = data.get("records") or []
                    total = int(data.get("total") or len(records))
                    before = len(seen)
                    for row in records:
                        nid = str(row.get("id") or "").strip()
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
                        "ssh": _normalize_scnet_ssh(detail),
                    }
            except Exception:
                continue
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

    def start(self, ctx: Any) -> None:
        with self._lock:
            self._cfg = ctx.get_plugin_config() or {}
            self._tokens_cache = []
            self._centers_cache = {}

    def refresh(self, ctx: Any) -> None:
        with self._lock:
            self._cfg = ctx.get_plugin_config() or {}
            self._tokens_cache = []
            self._centers_cache = {}

    def stop(self) -> None:
        pass
