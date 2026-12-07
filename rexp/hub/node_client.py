"""Authenticated HTTP client from Central Hub to Node Agents.

Never follows redirects, never auto-retries write requests, and strictly verifies
the X-REXP-Node instance UUID on every response.
"""
from __future__ import annotations

import json
import ssl
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NodeClientError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise NodeClientError(502, f"Refused unexpected HTTP redirect ({code}) from node")


def _opener(verify_tls: bool = True):
    handlers = [_NoRedirectHandler()]
    if not verify_tls:
        from urllib.request import HTTPSHandler
        ctx = ssl._create_unverified_context()
        handlers.append(HTTPSHandler(context=ctx))
    return build_opener(*handlers)


def request_node(
    *,
    api_url: str,
    token: str,
    method: str,
    path: str,
    expected_instance_id: str | None = None,
    query: dict | None = None,
    body: dict | None = None,
    actor: str = "central-hub",
    timeout: float = 15.0,
    verify_tls: bool = True,
) -> tuple[dict, str]:
    base = api_url.rstrip("/")
    url = f"{base}{path}"
    if query:
        filtered = {k: str(v) for k, v in query.items() if v is not None}
        if filtered:
            url = f"{url}?{urlencode(filtered)}"
    headers = {
        "Authorization": f"Bearer {token}",
        "X-REXP-Actor": actor[:100],
    }
    data = None
    if method.upper() == "POST":
        headers["Content-Type"] = "application/json; charset=utf-8"
        data = json.dumps(body or {}, ensure_ascii=False).encode("utf-8")
    req = Request(url, data=data, headers=headers, method=method.upper())
    opener = _opener(verify_tls=verify_tls)
    try:
        with opener.open(req, timeout=timeout) as resp:
            instance_id = resp.headers.get("X-REXP-Node", "")
            if expected_instance_id and instance_id != expected_instance_id:
                raise NodeClientError(
                    409,
                    f"Node instance identity mismatch (expected {expected_instance_id}, got {instance_id or 'missing'})",
                )
            payload = json.loads(resp.read().decode("utf-8"))
            return payload, instance_id
    except NodeClientError:
        raise
    except HTTPError as exc:
        instance_id = exc.headers.get("X-REXP-Node", "") if exc.headers else ""
        if expected_instance_id and instance_id and instance_id != expected_instance_id:
            raise NodeClientError(
                409,
                f"Node instance identity mismatch (expected {expected_instance_id}, got {instance_id})",
            ) from exc
        message = f"Node returned HTTP {exc.code}"
        try:
            err_body = json.loads(exc.read().decode("utf-8"))
            if isinstance(err_body, dict) and err_body.get("error"):
                message = str(err_body["error"])
        except Exception:
            pass
        raise NodeClientError(exc.code, message) from exc
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        raise NodeClientError(502, f"Node unreachable: {exc}") from exc


def probe_node(api_url: str, token: str, *, timeout: float = 10.0, verify_tls: bool = True) -> dict:
    info, header_id = request_node(
        api_url=api_url,
        token=token,
        method="GET",
        path="/api/v1/info",
        expected_instance_id=None,
        timeout=timeout,
        verify_tls=verify_tls,
    )
    body_id = info.get("node_instance_id")
    if not body_id or (header_id and header_id != body_id):
        raise NodeClientError(502, "Node /api/v1/info did not report a consistent node_instance_id")
    return info
