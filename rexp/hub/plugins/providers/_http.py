"""Shared stdlib resilient HTTP JSON client for REXP cloud providers (SCNet, AutoDL, MornAI).

Design invariants:
- Enforces strict `http://` / `https://` scheme validation (anti-SSRF).
- Normalizes all transport, TLS, timeout, HTTP protocol, and JSON decode failures into
  `RuntimeError` with provider context (never leaks raw `TimeoutError`, `HTTPException`,
  `URLError`, or `ssl.SSLError` up to HTTP route handlers).
- Always reads/closes `HTTPError` response handles cleanly to prevent socket leaks.
- Retries transient transport/5xx errors (502/503/504, timeout, disconnect, connection reset)
  STRICTLY when the caller explicitly declares `idempotent=True`. Non-idempotent writes
  (`idempotent=False`, the default) NEVER retry. Non-transient errors such as `ssl.SSLError`,
  HTTP 4xx, and invalid JSON ALWAYS fail fast without retrying.
"""
from __future__ import annotations

import http.client
import json
import socket
import ssl
import time
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

TRANSIENT_HTTP_STATUS: frozenset[int] = frozenset({502, 503, 504})
DEFAULT_IDEMPOTENT_RETRIES = 1
DEFAULT_RETRY_BACKOFF_S = 0.35


def validate_http_url(url: str, *, provider_label: str = "Cloud") -> str:
    clean = str(url or "").strip()
    parsed = urlsplit(clean)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{provider_label} URL must use http:// or https:// scheme: {url!r}")
    return clean


def _is_non_transient_tls_error(exc: BaseException) -> bool:
    if isinstance(exc, ssl.SSLError):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, ssl.SSLError):
        return True
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if isinstance(cause, ssl.SSLError):
        return True
    return False


def http_json_request(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout_s: float = 20.0,
    idempotent: bool = False,
    retries: int = DEFAULT_IDEMPOTENT_RETRIES,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
    provider_label: str = "Cloud",
) -> dict[str, Any]:
    """Execute an HTTP request expecting a JSON object response with declarative idempotent retry."""
    safe_url = validate_http_url(url, provider_label=provider_label)
    eff_method = str(method or "GET").strip().upper()
    req_headers = {"Content-Type": "application/json", **(dict(headers) if headers else {})}
    if body is None:
        payload: bytes | None = None
    elif isinstance(body, bytes):
        payload = body
    elif isinstance(body, str):
        payload = body.encode("utf-8")
    else:
        payload = json.dumps(body).encode("utf-8")

    max_retries = max(0, int(retries)) if idempotent else 0
    backoff_s = max(0.0, float(retry_backoff_s))

    for attempt in range(max_retries + 1):
        req = Request(safe_url, data=payload, headers=req_headers, method=eff_method)
        try:
            with urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                if not raw.strip():
                    return {}
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise RuntimeError(f"{provider_label} returned non-object JSON payload")
                return parsed
        except HTTPError as exc:
            try:
                err_text = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                err_text = ""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            if exc.code in TRANSIENT_HTTP_STATUS and attempt < max_retries:
                if backoff_s > 0.0:
                    time.sleep(backoff_s * (attempt + 1))
                continue
            raise RuntimeError(f"{provider_label} HTTP {exc.code}: {err_text}") from exc
        except ssl.SSLError as exc:
            # TLS/certificate failures are non-transient: always fail fast with zero retries
            raise RuntimeError(f"{provider_label} TLS/SSL error: {exc}") from exc
        except (TimeoutError, socket.timeout) as exc:
            if attempt < max_retries:
                if backoff_s > 0.0:
                    time.sleep(backoff_s * (attempt + 1))
                continue
            raise RuntimeError(f"{provider_label} timeout error: {exc}") from exc
        except http.client.HTTPException as exc:
            if attempt < max_retries:
                if backoff_s > 0.0:
                    time.sleep(backoff_s * (attempt + 1))
                continue
            raise RuntimeError(f"{provider_label} HTTP protocol error: {exc}") from exc
        except URLError as exc:
            if _is_non_transient_tls_error(exc):
                raise RuntimeError(f"{provider_label} TLS/SSL error: {exc.reason}") from exc
            if attempt < max_retries:
                if backoff_s > 0.0:
                    time.sleep(backoff_s * (attempt + 1))
                continue
            raise RuntimeError(f"{provider_label} network error: {exc.reason}") from exc
        except OSError as exc:
            if _is_non_transient_tls_error(exc):
                raise RuntimeError(f"{provider_label} TLS/SSL error: {exc}") from exc
            if attempt < max_retries:
                if backoff_s > 0.0:
                    time.sleep(backoff_s * (attempt + 1))
                continue
            raise RuntimeError(f"{provider_label} socket error: {exc}") from exc
        except ValueError as exc:
            raise RuntimeError(f"{provider_label} invalid JSON response: {exc}") from exc
    raise RuntimeError(f"{provider_label} request exhausted retries")
