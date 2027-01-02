"""Google Colab provider wrapping the official `google-colab-cli` (`colab`).

Supports configurable CLI binary path, HTTP/SOCKS proxy injection via
`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`, multi-account isolated config
directories (`XDG_CONFIG_HOME` / `COLAB_CONFIG_DIR`), CCU balance & burn-rate
guard (`colab usage`), session lifecycle (`new` / `sessions` / `stop`), and
OpenSSH `ProxyCommand` generation. Gracefully degrades (`configured: False`,
`cliAvailable: False`) when the CLI binary or OAuth token is absent.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from rexp.hub.kernel.contracts import _is_secret_key_name, num_or_null

_LOG = logging.getLogger("rexp.hub.providers.colab")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_RICH_BOX_BORDER_CHARS = frozenset("╭╮╰╯─━═─┤├┬┴┼┌┐└┘│┃║❱ ")
_RICH_FRAME_PREFIX_RE = re.compile(r"^\s*[│┃║❱]")
_HOST_POSIX_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s'\"(\[:=]))"
    r"(?:/(?:mnt|home|usr|opt|var|root|tmp|etc|Users|Library|srv|data)(?:/[^\s'\"\)\],;:]+)+|"
    r"[^\s'\"\(\[,;:]*(?:site-packages|\.venv|venv)[/\\][^\s'\"\)\],;:]+)"
)
_HOST_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\s'\"\)\],;:]+\\)+[^\s'\"\)\],;:]*")
_INLINE_PROXY_CRED_RE = re.compile(r"((?:https?|socks[45][ah]?)://)([^:@/\s]+):([^@/\s]+)@")
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/=-]{8,}")
_GOOGLE_ACCESS_TOKEN_RE = re.compile(r"\bya29\.[A-Za-z0-9._~+/=-]+")
_GOOGLE_REFRESH_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])1//[A-Za-z0-9._~+/=-]+")
_JSON_SECRET_KV_RE = re.compile(
    r"(?i)(['\"]?(?:access_token|refresh_token|client_secret)['\"]?\s*:\s*)"
    r"(?:'[^']*'|\"[^\"]*\"|[^\s,}\]\)]+)"
)
_ASSIGN_SECRET_KV_RE = re.compile(
    r"(?i)\b(access_token|refresh_token|client_secret)(\s*=\s*)"
    r"(?:'[^']*'|\"[^\"]*\"|[^\s&,'\"\)\];]+)"
)
_EXC_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning)\s*:\s*.+")


def _scrub_colab_secrets(text: str) -> str:
    """Redact proxy credentials, Bearer headers, Google OAuth tokens, and secret key-value fields."""
    out = _INLINE_PROXY_CRED_RE.sub(r"\1<redacted>@", text)
    out = _BEARER_TOKEN_RE.sub(r"\1 <redacted>", out)
    out = _JSON_SECRET_KV_RE.sub(r'\1"<redacted>"', out)
    out = _ASSIGN_SECRET_KV_RE.sub(r"\1\2<redacted>", out)
    out = _GOOGLE_ACCESS_TOKEN_RE.sub("<redacted>", out)
    out = _GOOGLE_REFRESH_TOKEN_RE.sub("<redacted>", out)
    return out


def sanitize_colab_error(
    raw_stderr: str,
    raw_stdout: str = "",
    *,
    returncode: int | None = None,
    context: str = "",
) -> str:
    """Extract a safe single-line root error summary without ANSI escapes, Rich tracebacks, secrets, or host paths."""
    combined = (raw_stderr or "").strip() or (raw_stdout or "").strip()
    cleaned = _scrub_colab_secrets(_ANSI_ESCAPE_RE.sub("", combined))
    if cleaned:
        _LOG.warning(
            "Colab CLI error (%s, rc=%s): %s",
            context or "cli",
            returncode,
            cleaned[:2000],
        )

    non_frame_lines: list[str] = []
    fallback_lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if set(line) <= _RICH_BOX_BORDER_CHARS:
            continue
        if _RICH_FRAME_PREFIX_RE.match(line):
            inner = line.strip("│┃║❱╭╮╰╯─━═ ").strip()
            if (
                inner
                and not inner.startswith("Traceback (most recent call last)")
                and not re.match(r"^\d+\s+", inner)
                and not re.match(r"^[^\s]+:\d+\s+in\s+", inner)
                and not set(inner) <= set("^~- ")
            ):
                fallback_lines.append(inner)
            continue
        if (
            line.startswith("Traceback (most recent call last)")
            or line.startswith('File "')
            or line.startswith("During handling of the above exception")
            or line.startswith("The above exception was the direct cause")
            or set(line) <= set("^~- ")
        ):
            continue
        non_frame_lines.append(line)

    def _scrub(text: str) -> str:
        text = text.strip("╭╮╰╯─━═│┃║❱ ")
        text = _HOST_POSIX_PATH_RE.sub("<path>", text)
        text = _HOST_WIN_PATH_RE.sub("<path>", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 240:
            text = text[:237].rstrip() + "..."
        return text

    chosen = ""
    for candidate_list in (non_frame_lines, fallback_lines):
        for line in reversed(candidate_list):
            if _EXC_LINE_RE.match(line):
                chosen = _scrub(line)
                break
        if chosen:
            break
    if not chosen:
        for candidate_list in (non_frame_lines, fallback_lines):
            for line in reversed(candidate_list):
                scrubbed = _scrub(line)
                if scrubbed and scrubbed not in ("<path>", "Error", "Error:"):
                    chosen = scrubbed
                    break
            if chosen:
                break

    if chosen:
        return chosen
    if returncode is not None:
        return f"colab CLI exited with status {returncode}"
    return "colab CLI request failed"
_SAFE_ACCEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_ALLOWED_PROXY_SCHEMES = frozenset({"http", "https", "socks4", "socks4a", "socks5", "socks5h"})
_SECRET_ENV_PREFIXES = ("AUTODL_", "SCNET_", "MORNAI_")
_SECRET_ENV_EXACT = frozenset({"REXP_HUB_TOKEN", "REXP_NODE_TOKEN"})
_TOKEN_CANDIDATE_RELPATHS = (
    "token.json",
    "credentials.json",
    "oauth.json",
    "oauth_token.json",
    "auth.json",
    ".colab-cli-oauth-config.json",
    "colab-cli/token.json",
    "colab-cli/credentials.json",
    "colab-cli/oauth.json",
    "colab-cli/oauth_token.json",
    "colab-cli/auth.json",
)
_UNKNOWN_FLAG_RE = re.compile(
    r"unrecognized|no such option|unknown flag|unknown option|unexpected argument",
    re.IGNORECASE,
)


class ColabCliUnavailableError(RuntimeError):
    """Raised when the `colab` CLI binary is not installed or unreachable."""


class ColabNotConfiguredError(RuntimeError):
    """Raised when no valid Google Colab OAuth configuration/token is found."""


class ColabGuardError(RuntimeError):
    """Raised when CCU balance or burn-rate guard rejects provisioning/submission."""


class ColabConcurrencyError(RuntimeError):
    """Raised when an account exceeds its configured Colab concurrency limit."""


def validate_non_negative_finite(value: Any, label: str = "minCcuBalance") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a non-negative finite number (got bool)")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a non-negative finite number (got {value!r})") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{label} must be a non-negative finite number (got {value!r})")
    return num


def validate_optional_positive_rate(value: Any, label: str = "maxBurnRate") -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive finite number (got bool)")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number (got {value!r})") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{label} must be a positive finite number (got {value!r})")
    return num


def tightest_max_burn_rate(*candidates: Any, label: str = "maxBurnRate") -> float | None:
    """Return the strictest (minimum) positive finite burn-rate ceiling across all limits."""
    valid: list[float] = []
    for raw in candidates:
        rate = validate_optional_positive_rate(raw, label=label)
        if rate is not None:
            valid.append(rate)
    return min(valid) if valid else None


def _now_ms() -> int:
    return int(time.time() * 1000)


def validate_colab_ident(value: Any, label: str = "identifier") -> str:
    clean = str(value or "").strip()
    if not clean or not _SAFE_IDENT_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid Colab {label}: must match {_SAFE_IDENT_RE.pattern} (got {value!r})"
        )
    return clean


def validate_colab_accelerator(value: Any, label: str = "gpu") -> str:
    clean = str(value or "").strip()
    if not clean or not _SAFE_ACCEL_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid Colab {label}: must match {_SAFE_ACCEL_RE.pattern} (got {value!r})"
        )
    return clean


def _safe_proxy_error_label(url: str) -> str:
    """Return a credential-redacted preview of a proxy URL safe for exception messages."""
    redacted = redact_proxy_url(url)
    if redacted and "@" not in redacted and not any(ch in redacted for ch in ("\r", "\n", "\x00")):
        return redacted
    sanitized = re.sub(r"[\r\n\x00]+", " ", str(url or "")).strip()
    sanitized = re.sub(r"://[^/@\s]*@", "://<redacted>@", sanitized)
    if "@" in sanitized:
        return "<redacted>"
    return sanitized or "<empty>"


def validate_proxy_url(url: str) -> str:
    clean = str(url or "").strip()
    if not clean:
        return ""
    if any(ch in clean for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise ValueError(
            f"Colab proxy URL contains invalid whitespace or control characters: {_safe_proxy_error_label(clean)!r}"
        )
    parsed = urlsplit(clean)
    if parsed.scheme.lower() not in _ALLOWED_PROXY_SCHEMES or not parsed.hostname:
        raise ValueError(
            f"Colab proxy URL must use one of {sorted(_ALLOWED_PROXY_SCHEMES)} with a valid host: "
            f"{_safe_proxy_error_label(clean)!r}"
        )
    return clean


def redact_proxy_url(url: str | None) -> str | None:
    clean = str(url or "").strip()
    if not clean:
        return None
    try:
        parsed = urlsplit(clean)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parsed.port}" if parsed.port else host
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        return "<configured>"


def _validate_binary_path(value: str) -> str:
    clean = str(value or "").strip()
    if any(ch in clean for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Colab CLI binary path contains invalid control characters: {value!r}")
    return clean


def _popen_extra_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {"start_new_session": True}


def _extract_json(text: str) -> Any | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in ("{", "["):
            try:
                obj, _ = decoder.raw_decode(raw, idx)
                return obj
            except ValueError:
                continue
    return None


def _parse_bool_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val or "").strip().lower() in ("1", "true", "yes", "on", "high", "high-mem", "high_mem")


def parse_colab_sessions_output(stdout: str, *, account: str) -> list[dict[str, Any]]:
    """Parse `colab sessions` output (JSON array/object or human-readable text table)."""
    parsed = _extract_json(stdout)
    raw_items: list[dict[str, Any]] = []
    if isinstance(parsed, list):
        raw_items = [item for item in parsed if isinstance(item, Mapping)]
    elif isinstance(parsed, Mapping):
        for key in ("sessions", "runtimes", "items", "data"):
            val = parsed.get(key)
            if isinstance(val, list):
                raw_items = [item for item in val if isinstance(item, Mapping)]
                break
        if not raw_items and (parsed.get("name") or parsed.get("session")):
            raw_items = [dict(parsed)]

    if raw_items:
        sessions: list[dict[str, Any]] = []
        for item in raw_items:
            name = str(
                item.get("name")
                or item.get("session")
                or item.get("session_name")
                or item.get("sessionName")
                or item.get("id")
                or ""
            ).strip()
            if not name:
                continue
            gpu = item.get("gpu") or item.get("accelerator") or item.get("accelerator_type")
            tpu = item.get("tpu")
            if isinstance(gpu, str) and gpu.strip().upper() in ("", "NONE", "CPU", "-"):
                gpu = None
            sessions.append(
                {
                    "name": name,
                    "account": account,
                    "status": str(item.get("status") or item.get("state") or "running").strip().lower(),
                    "gpu": str(gpu).strip() if gpu else None,
                    "tpu": str(tpu).strip() if tpu else None,
                    "highMem": _parse_bool_flag(
                        item.get("highMem")
                        if "highMem" in item
                        else item.get("high_mem", item.get("highMemory", False))
                    ),
                    "runtimeId": str(item.get("runtimeId") or item.get("runtime_id") or item.get("endpoint") or "").strip() or None,
                    "createdAt": item.get("createdAt") or item.get("created_at"),
                }
            )
        return sessions

    # Plain-text / table fallback (supports both real `colab-cli` `[name] endpoint | Hardware: X | Shape: Y | Variant: Z`
    # format and legacy tabular outputs)
    sessions = []
    for raw_line in str(stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if (
            low.startswith("no active")
            or low.startswith("no sessions")
            or re.match(r"^\[colab\](?:\s|$)", low)
            or set(line) <= set("-=+|: ")
            or (low.startswith("name") and ("status" in low or "gpu" in low or "runtime" in low))
        ):
            continue
        if "|" in line:
            cols = [c.strip() for c in line.strip("|").split("|")]
        else:
            cols = re.split(r"\s{2,}|\t+", line)
            if len(cols) == 1:
                cols = line.split()
        if not cols:
            continue

        runtime_id: str | None = None
        m_bracket = re.match(r"^\[([^\]]+)\]\s*(.*)$", cols[0])
        if m_bracket:
            raw_name = m_bracket.group(1).strip()
            ep_rest = m_bracket.group(2).strip()
            ep_tok = ep_rest.split()[0] if ep_rest else ""
            if ep_tok:
                runtime_id = ep_tok
            if raw_name == "?":
                name = ep_tok if _SAFE_IDENT_RE.fullmatch(ep_tok) else ""
            else:
                name = raw_name
        else:
            name = cols[0].strip()

        if not _SAFE_IDENT_RE.fullmatch(name):
            continue
        gpu_val: str | None = None
        tpu_val: str | None = None
        hardware_raw: str | None = None
        variant_raw: str | None = None
        status_val = "running"
        high_mem = (
            "high-mem" in low
            or "high_mem" in low
            or "highmem" in low
            or "high-ram" in low
            or "high_ram" in low
            or "highram" in low
        )
        for token in cols[1:]:
            tok = token.strip()
            if not tok:
                continue
            m_kv = re.match(r"^([A-Za-z][A-Za-z0-9 _-]{0,24})\s*:\s*(.+)$", tok)
            if m_kv:
                k_low = m_kv.group(1).strip().lower()
                v_str = m_kv.group(2).strip()
                v_up = v_str.upper()
                v_low = v_str.lower()
                if k_low in ("hardware", "accelerator", "gpu"):
                    if v_up not in ("", "NONE", "CPU", "-", "N/A"):
                        hardware_raw = v_str
                elif k_low == "tpu":
                    if v_up not in ("", "NONE", "-", "N/A"):
                        tpu_val = v_str
                elif k_low == "variant":
                    variant_raw = v_up
                elif k_low == "shape":
                    if v_low in ("high-mem", "high_mem", "highmem", "high-ram", "high_ram", "highram", "hm"):
                        high_mem = True
                elif k_low == "status":
                    if v_low.startswith("busy") or v_low in ("idle", "running", "connected", "active"):
                        status_val = "running"
                    elif v_low in ("stopped", "starting", "stopping"):
                        status_val = v_low
                elif k_low in ("endpoint", "runtime", "runtime_id", "runtimeid") and not runtime_id:
                    runtime_id = v_str
                continue
            t_up = tok.upper()
            t_low = tok.lower()
            if t_low in ("running", "connected", "active", "idle", "stopped", "starting", "stopping"):
                status_val = t_low
            elif re.fullmatch(r"(?:T4|L4|V100|A100|H100|P100|K80|G4)", t_up):
                gpu_val = t_up
            elif re.fullmatch(r"V\d+(?:E\d*|-\d+)", t_up) or "TPU" in t_up:
                tpu_val = tok

        if hardware_raw and not gpu_val and not tpu_val:
            hw_up = hardware_raw.upper()
            if variant_raw == "TPU" or "TPU" in hw_up or re.fullmatch(r"V\d+(?:E\d*|-\d+)", hw_up):
                tpu_val = hardware_raw
            else:
                gpu_val = hardware_raw

        sessions.append(
            {
                "name": name,
                "account": account,
                "status": status_val,
                "gpu": gpu_val,
                "tpu": tpu_val,
                "highMem": high_mem,
                "runtimeId": runtime_id,
                "createdAt": None,
            }
        )
    return sessions


def parse_colab_usage_output(stdout: str, *, account: str) -> dict[str, Any]:
    """Parse `colab usage` output (JSON or human-readable CCU summary)."""
    parsed = _extract_json(stdout)
    balance: float | None = None
    burn_rate: float | None = None
    tier: str | None = None
    raw_out: Any = stdout.strip()

    if isinstance(parsed, Mapping):
        raw_out = dict(parsed)
        for key in (
            "ccuBalance",
            "ccu_balance",
            "computeUnitsBalance",
            "compute_units_balance",
            "balance",
            "remaining",
            "remaining_ccu",
            "ccu",
        ):
            if key in parsed and parsed[key] is not None:
                balance = num_or_null(parsed[key])
                if balance is not None:
                    break
        for key in (
            "burnRatePerHour",
            "burn_rate_per_hour",
            "burnRate",
            "burn_rate",
            "ccuPerHour",
            "ccu_per_hour",
            "rate",
        ):
            if key in parsed and parsed[key] is not None:
                burn_rate = num_or_null(parsed[key])
                if burn_rate is not None:
                    break
        for key in ("tier", "subscriptionTier", "subscription_tier", "plan"):
            if parsed.get(key):
                tier = str(parsed[key]).strip()
                break
    else:
        text = str(stdout or "")
        m_bal = re.search(
            r"(?:compute\s+units?\s+balance|ccu\s+balance|balance|remaining)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            re.IGNORECASE,
        )
        if m_bal:
            balance = num_or_null(m_bal.group(1))
        m_rate = re.search(
            r"(?:burn\s*rate|consumption\s*rate|rate)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            re.IGNORECASE,
        )
        if m_rate:
            burn_rate = num_or_null(m_rate.group(1))
        m_tier = re.search(r"(?:tier|plan|subscription)\s*[:=]\s*([A-Za-z0-9 _+-]+)", text, re.IGNORECASE)
        if m_tier:
            tier = m_tier.group(1).strip()

    est_hours: float | None = None
    if balance is not None and burn_rate is not None and burn_rate > 0:
        est_hours = round(balance / burn_rate, 2)

    return {
        "configured": True,
        "cliAvailable": True,
        "account": account,
        "ccuBalance": balance,
        "burnRatePerHour": burn_rate,
        "estimatedHoursRemaining": est_hours,
        "tier": tier,
        "checkedAt": _now_ms(),
        "raw": raw_out,
    }


def _normalize_accounts_input(
    accounts: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None,
    *,
    default_account: str,
    default_config_dir: str | Path | None,
    default_proxy_url: str | None,
    default_max_concurrency: int,
    default_min_ccu: float,
    default_max_burn: float | None = None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}

    def _add_one(name: str, raw: Mapping[str, Any]) -> None:
        clean_name = validate_colab_ident(name, "account")
        cfg_dir_raw = raw.get("configDir") or raw.get("config_dir")
        oauth_raw = raw.get("oauthConfig") or raw.get("oauth_config")
        proxy_raw = raw.get("proxyUrl") or raw.get("proxy_url") or raw.get("proxy")
        proxy = validate_proxy_url(str(proxy_raw)) if proxy_raw else (default_proxy_url or "")
        max_conc_raw = raw.get("maxConcurrency")
        if max_conc_raw is None:
            max_conc_raw = raw.get("max_concurrency")
        max_conc = max(1, int(max_conc_raw)) if max_conc_raw is not None else max(1, int(default_max_concurrency))
        min_ccu_raw = raw.get("minCcuBalance")
        if min_ccu_raw is None:
            min_ccu_raw = raw.get("min_ccu_balance")
        min_ccu = (
            validate_non_negative_finite(min_ccu_raw, "minCcuBalance")
            if min_ccu_raw is not None
            else validate_non_negative_finite(default_min_ccu, "minCcuBalance")
        )
        max_burn_raw = raw.get("maxBurnRate")
        if max_burn_raw is None:
            max_burn_raw = raw.get("max_burn_rate")
        max_burn = tightest_max_burn_rate(default_max_burn, max_burn_raw)
        out[clean_name] = {
            "name": clean_name,
            "configDir": str(cfg_dir_raw).strip() if cfg_dir_raw else None,
            "oauthConfig": str(oauth_raw).strip() if oauth_raw else None,
            "proxyUrl": proxy or None,
            "maxConcurrency": max_conc,
            "minCcuBalance": min_ccu,
            "maxBurnRate": max_burn,
        }

    if isinstance(accounts, Mapping):
        for k, v in accounts.items():
            if isinstance(v, Mapping):
                _add_one(str(v.get("name") or k), v)
    elif isinstance(accounts, Sequence) and not isinstance(accounts, (str, bytes)):
        for idx, item in enumerate(accounts):
            if isinstance(item, Mapping):
                acct_name = str(item.get("name") or item.get("id") or f"account-{idx + 1}")
                _add_one(acct_name, item)

    if not out:
        cfg_dir = str(default_config_dir).strip() if default_config_dir else None
        out[validate_colab_ident(default_account, "account")] = {
            "name": validate_colab_ident(default_account, "account"),
            "configDir": cfg_dir or None,
            "oauthConfig": None,
            "proxyUrl": default_proxy_url or None,
            "maxConcurrency": max(1, int(default_max_concurrency)),
            "minCcuBalance": validate_non_negative_finite(default_min_ccu, "minCcuBalance"),
            "maxBurnRate": validate_optional_positive_rate(default_max_burn, "maxBurnRate"),
        }
    return out


class ColabProvider:
    """ProviderPlugin wrapping the official `google-colab-cli` (`colab`)."""

    id = "colab"
    name = "Google Colab (google-colab-cli)"
    version = "0.2.0"
    description = (
        "封装官方 google-colab-cli，支持代理透传、多账号隔离配置目录、CCU 余额/消耗率守卫、"
        "会话管理与 SSH ProxyCommand；CLI 或 OAuth 凭据缺失时自动静默降级。"
    )
    capabilities = {
        "listInstances": True,
        "telemetryGpu": False,
        "telemetryCpu": False,
        "healthCheck": False,
        "market": False,
        "billing": True,
        "create": True,
        "power": True,
        "release": True,
        "nonGpu": True,
        "slurmAttachable": True,
    }

    def __init__(
        self,
        *,
        binary: str | None = None,
        proxy_url: str | None = None,
        config_dir: str | Path | None = None,
        accounts: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None = None,
        default_account: str = "default",
        min_ccu_balance: float = 0.0,
        max_burn_rate: float | None = None,
        max_concurrency_per_account: int = 1,
        timeout_s: float = 60.0,
        read_timeout_s: float | None = None,
        sessions_cache_ttl_s: float = 20.0,
        wallet_cache_ttl_s: float = 30.0,
    ) -> None:
        self._explicit_binary = _validate_binary_path(binary) if binary else None
        self._explicit_proxy = validate_proxy_url(proxy_url) if proxy_url else None
        self._explicit_config_dir = str(config_dir) if config_dir else None
        self._explicit_accounts = accounts
        self._explicit_default_account = validate_colab_ident(default_account, "account")
        self._explicit_min_ccu = validate_non_negative_finite(min_ccu_balance, "minCcuBalance")
        self._explicit_max_burn = validate_optional_positive_rate(max_burn_rate, "maxBurnRate")
        self._explicit_max_concurrency = max(1, int(max_concurrency_per_account))
        self.timeout_s = max(1.0, float(timeout_s))
        self._explicit_read_timeout_s = max(1.0, float(read_timeout_s)) if read_timeout_s is not None else None
        self.read_timeout_s = (
            self._explicit_read_timeout_s
            if self._explicit_read_timeout_s is not None
            else max(1.0, min(self.timeout_s, 30.0 if self._explicit_proxy else 20.0))
        )
        self._sessions_cache_ttl_s = max(0.0, float(sessions_cache_ttl_s))
        self._wallet_cache_ttl_s = max(0.0, float(wallet_cache_ttl_s))
        self._lock = threading.RLock()
        self._account_locks: dict[str, threading.Lock] = {}
        self._cfg: dict[str, Any] = {}
        self._sessions_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._wallet_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _invalidate_read_caches(self) -> None:
        with self._lock:
            self._sessions_cache.clear()
            self._wallet_cache.clear()

    def _get_account_lock(self, account: str) -> threading.Lock:
        with self._lock:
            lk = self._account_locks.get(account)
            if lk is None:
                lk = threading.Lock()
                self._account_locks[account] = lk
            return lk

    def _effective_settings(self) -> dict[str, Any]:
        with self._lock:
            cfg = dict(self._cfg)

        raw_bin = (
            self._explicit_binary
            or str(cfg.get("binary") or cfg.get("cliPath") or "").strip()
            or os.environ.get("COLAB_CLI_BIN", "").strip()
            or os.environ.get("REXP_COLAB_BIN", "").strip()
        )
        raw_proxy = (
            self._explicit_proxy
            or str(cfg.get("proxyUrl") or cfg.get("proxy") or "").strip()
            or os.environ.get("COLAB_PROXY_URL", "").strip()
            or os.environ.get("REXP_COLAB_PROXY", "").strip()
        )
        proxy = validate_proxy_url(raw_proxy) if raw_proxy else ""

        cfg_dir = (
            self._explicit_config_dir
            or str(cfg.get("configDir") or "").strip()
            or os.environ.get("COLAB_CONFIG_DIR", "").strip()
            or None
        )
        default_acct = str(cfg.get("defaultAccount") or self._explicit_default_account).strip() or "default"
        min_ccu_raw = cfg.get("minCcuBalance")
        min_ccu = max(
            self._explicit_min_ccu,
            validate_non_negative_finite(min_ccu_raw, "minCcuBalance") if min_ccu_raw is not None else 0.0,
        )
        max_burn_raw = cfg.get("maxBurnRate")
        max_burn = tightest_max_burn_rate(self._explicit_max_burn, max_burn_raw)
        max_conc_raw = cfg.get("maxConcurrencyPerAccount")
        max_conc = (
            max(1, int(max_conc_raw))
            if (max_conc_raw is not None and self._explicit_max_concurrency == 1)
            else self._explicit_max_concurrency
        )

        accounts_src = self._explicit_accounts if self._explicit_accounts is not None else cfg.get("accounts")
        accounts_map = _normalize_accounts_input(
            accounts_src,
            default_account=default_acct,
            default_config_dir=cfg_dir,
            default_proxy_url=proxy or None,
            default_max_concurrency=max_conc,
            default_min_ccu=min_ccu,
            default_max_burn=max_burn,
        )
        if default_acct not in accounts_map:
            default_acct = next(iter(accounts_map.keys()))

        return {
            "rawBinary": raw_bin,
            "proxyUrl": proxy or None,
            "defaultAccount": default_acct,
            "accounts": accounts_map,
            "minCcuBalance": min_ccu,
            "maxBurnRate": max_burn,
            "maxConcurrencyPerAccount": max_conc,
        }

    def resolve_binary(self) -> str | None:
        settings = self._effective_settings()
        raw_bin = settings["rawBinary"]
        if raw_bin:
            candidate = Path(raw_bin)
            if candidate.is_file():
                return str(candidate.resolve())
            found = shutil.which(raw_bin)
            return str(Path(found).resolve()) if found else None
        found = shutil.which("colab")
        return str(Path(found).resolve()) if found else None

    def is_cli_available(self) -> bool:
        return self.resolve_binary() is not None

    def _account_allows_env_token_fallback(
        self,
        acct_info: Mapping[str, Any],
        *,
        default_account: str | None = None,
    ) -> bool:
        """Allow global `COLAB_OAUTH_TOKEN`/`GOOGLE_COLAB_TOKEN` ONLY for the default account without per-account config."""
        if acct_info.get("configDir") or acct_info.get("oauthConfig"):
            return False
        eff_default = default_account if default_account is not None else self._effective_settings()["defaultAccount"]
        return str(acct_info.get("name") or "") == str(eff_default)

    def _account_has_token(
        self,
        acct_info: Mapping[str, Any],
        *,
        default_account: str | None = None,
    ) -> bool:
        if self._account_allows_env_token_fallback(acct_info, default_account=default_account):
            if os.environ.get("COLAB_OAUTH_TOKEN", "").strip() or os.environ.get("GOOGLE_COLAB_TOKEN", "").strip():
                return True
        oauth_cfg = acct_info.get("oauthConfig")
        if oauth_cfg:
            p = Path(str(oauth_cfg))
            if p.is_file() and p.stat().st_size > 0:
                return True
        cfg_dir = acct_info.get("configDir")
        roots: list[Path] = []
        if cfg_dir:
            roots.append(Path(str(cfg_dir)))
        else:
            xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
            roots.append(Path(xdg) if xdg else (Path.home() / ".config"))
            roots.append(Path.home())
        for root in roots:
            for rel in _TOKEN_CANDIDATE_RELPATHS:
                cand = root / rel
                try:
                    if cand.is_file() and cand.stat().st_size > 0:
                        return True
                except OSError:
                    continue
        return False

    def list_accounts(self) -> list[dict[str, Any]]:
        settings = self._effective_settings()
        cli_ok = self.is_cli_available()
        items: list[dict[str, Any]] = []
        for acct in settings["accounts"].values():
            has_tok = self._account_has_token(acct)
            items.append(
                {
                    "name": acct["name"],
                    "configDir": acct["configDir"],
                    "proxyUrl": redact_proxy_url(acct.get("proxyUrl")),
                    "maxConcurrency": acct["maxConcurrency"],
                    "minCcuBalance": acct["minCcuBalance"],
                    "hasToken": has_tok,
                    "configured": bool(cli_ok and has_tok),
                }
            )
        return items

    def resolve_account(self, account: str | None = None) -> dict[str, Any]:
        settings = self._effective_settings()
        accounts_map = settings["accounts"]
        if not account:
            return dict(accounts_map[settings["defaultAccount"]])
        clean = validate_colab_ident(account, "account")
        if clean not in accounts_map:
            raise KeyError(f"Unknown Colab account: {clean}")
        return dict(accounts_map[clean])

    def get_account_max_concurrency(self, account: str | None = None) -> int:
        acct = self.resolve_account(account)
        return max(1, int(acct.get("maxConcurrency") or 1))

    def get_account_min_ccu(self, account: str | None = None) -> float:
        acct = self.resolve_account(account)
        return validate_non_negative_finite(acct.get("minCcuBalance") or 0.0, "minCcuBalance")

    def get_account_max_burn_rate(self, account: str | None = None) -> float | None:
        settings = self._effective_settings()
        acct = self.resolve_account(account)
        return tightest_max_burn_rate(settings.get("maxBurnRate"), acct.get("maxBurnRate"))

    def is_configured(self, *, account: str | None = None) -> bool:
        if not self.is_cli_available():
            return False
        if account is not None:
            try:
                acct = self.resolve_account(account)
            except (KeyError, ValueError):
                return False
            return self._account_has_token(acct)
        settings = self._effective_settings()
        return any(self._account_has_token(a) for a in settings["accounts"].values())

    def provider_status(self) -> dict[str, Any]:
        settings = self._effective_settings()
        resolved_bin = self.resolve_binary()
        cli_ok = resolved_bin is not None
        accts = self.list_accounts()
        configured = bool(cli_ok and any(a["hasToken"] for a in accts))
        if not cli_ok:
            msg = "未检测到 google-colab-cli (`colab`) 可执行文件，已静默待机"
        elif not configured:
            msg = "已检测到 colab CLI，但未找到 OAuth 授权凭据，已静默待机"
        else:
            msg = ""
        return {
            "id": self.id,
            "name": self.name,
            "configured": configured,
            "cliAvailable": cli_ok,
            "binary": resolved_bin,
            "proxyConfigured": bool(settings["proxyUrl"]),
            "proxyUrl": redact_proxy_url(settings["proxyUrl"]),
            "defaultAccount": settings["defaultAccount"],
            "accounts": accts,
            "minCcuBalance": settings["minCcuBalance"],
            "maxBurnRate": settings["maxBurnRate"],
            "maxConcurrencyPerAccount": settings["maxConcurrencyPerAccount"],
            "capabilities": dict(self.capabilities),
            "message": msg,
        }

    def build_env(self, *, account: str | None = None, ensure_config_dir: bool = True) -> dict[str, str]:
        settings = self._effective_settings()
        acct = self.resolve_account(account)
        allow_env_tok = self._account_allows_env_token_fallback(
            acct, default_account=settings["defaultAccount"]
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() not in _SECRET_ENV_EXACT
            and not k.upper().startswith(_SECRET_ENV_PREFIXES)
            and (
                not _is_secret_key_name(k)
                or (allow_env_tok and k.upper() in ("COLAB_OAUTH_TOKEN", "GOOGLE_COLAB_TOKEN"))
            )
        }
        env["COLAB_ACCOUNT"] = acct["name"]
        cfg_dir = acct.get("configDir")
        if cfg_dir:
            if ensure_config_dir:
                Path(str(cfg_dir)).mkdir(parents=True, exist_ok=True)
            env["XDG_CONFIG_HOME"] = str(cfg_dir)
            env["COLAB_CONFIG_DIR"] = str(cfg_dir)
        oauth_cfg = acct.get("oauthConfig")
        if oauth_cfg:
            env["COLAB_OAUTH_CONFIG"] = str(oauth_cfg)
        proxy = acct.get("proxyUrl")
        if proxy:
            safe_proxy = validate_proxy_url(str(proxy))
            env["HTTP_PROXY"] = safe_proxy
            env["HTTPS_PROXY"] = safe_proxy
            env["ALL_PROXY"] = safe_proxy
            env["http_proxy"] = safe_proxy
            env["https_proxy"] = safe_proxy
            env["all_proxy"] = safe_proxy
        return env

    def _cli_argv(self, binary_path: str, args: Sequence[str]) -> list[str]:
        if binary_path.lower().endswith(".py"):
            return [sys.executable, binary_path, *[str(a) for a in args]]
        return [binary_path, *[str(a) for a in args]]

    def _require_ready(self, account: str | None = None) -> tuple[str, dict[str, Any]]:
        binary = self.resolve_binary()
        if not binary:
            raise ColabCliUnavailableError("google-colab-cli (`colab`) binary is not installed or unavailable")
        acct = self.resolve_account(account)
        if not self._account_has_token(acct):
            raise ColabNotConfiguredError(
                f"Colab OAuth token not configured for account '{acct['name']}'"
            )
        return binary, acct

    def run_cli(
        self,
        args: Sequence[str],
        *,
        account: str | None = None,
        timeout_s: float | None = None,
        allow_json_fallback: bool = False,
    ) -> dict[str, Any]:
        binary, acct = self._require_ready(account)
        env = self.build_env(account=acct["name"], ensure_config_dir=True)
        eff_timeout = max(1.0, float(timeout_s if timeout_s is not None else self.timeout_s))

        def _invoke(cli_args: Sequence[str]) -> subprocess.CompletedProcess[str]:
            argv = self._cli_argv(binary, cli_args)
            return subprocess.run(
                argv,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=eff_timeout,
                shell=False,
                **_popen_extra_kwargs(),
            )

        try:
            proc = _invoke(args)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"colab CLI timed out after {eff_timeout:.1f}s") from exc
        except OSError as exc:
            raise ColabCliUnavailableError(f"Failed to execute colab CLI: {exc}") from exc

        if (
            allow_json_fallback
            and proc.returncode != 0
            and "--json" in args
            and _UNKNOWN_FLAG_RE.search(f"{proc.stderr}\n{proc.stdout}")
        ):
            retry_args = [a for a in args if a != "--json"]
            try:
                proc = _invoke(retry_args)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"colab CLI timed out after {eff_timeout:.1f}s") from exc

        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "account": acct["name"],
        }

    def parse_instance_id(self, instance_id: str, *, account: str | None = None) -> tuple[str, str]:
        """Parse `<account>:<session>` or `<session>` into validated `(account_name, session_name)`."""
        raw = str(instance_id or "").strip()
        if not raw:
            raise ValueError("Colab instance/session identifier is required")
        if ":" in raw and account is None:
            raw_acct, raw_sess = raw.split(":", 1)
            acct_info = self.resolve_account(raw_acct)
            return acct_info["name"], validate_colab_ident(raw_sess, "session")
        if ":" in raw and account is not None:
            raw_acct, raw_sess = raw.split(":", 1)
            acct_info = self.resolve_account(account)
            if raw_acct and raw_acct != acct_info["name"]:
                raise ValueError(
                    f"Colab instance ID account {raw_acct!r} conflicts with explicit account {acct_info['name']!r}"
                )
            return acct_info["name"], validate_colab_ident(raw_sess, "session")
        acct_info = self.resolve_account(account)
        return acct_info["name"], validate_colab_ident(raw, "session")

    def _effective_read_timeout_s(self, settings: Mapping[str, Any] | None = None) -> float:
        if self._explicit_read_timeout_s is not None:
            return self._explicit_read_timeout_s
        with self._lock:
            cfg = dict(self._cfg)
        raw_rt = cfg.get("readTimeoutSeconds")
        if raw_rt is not None and not isinstance(raw_rt, bool):
            try:
                rt = float(raw_rt)
                if math.isfinite(rt) and rt >= 1.0:
                    return min(rt, max(self.timeout_s, rt))
            except (TypeError, ValueError):
                pass
        eff = settings if settings is not None else self._effective_settings()
        has_proxy = bool(eff.get("proxyUrl")) or any(
            bool(a.get("proxyUrl")) for a in (eff.get("accounts") or {}).values() if isinstance(a, Mapping)
        )
        return max(1.0, min(self.timeout_s, 30.0 if has_proxy else 20.0))

    def build_ssh_proxy_spec(
        self,
        session_name: str,
        *,
        account: str | None = None,
        ssh_key: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Return structured ProxyCommand transport spec (real env for 0600/0700 wrapper, never CLI argv)."""
        acct_name, clean_session = self.parse_instance_id(session_name, account=account)
        settings = self._effective_settings()
        acct = self.resolve_account(acct_name)
        binary = self.resolve_binary() or "colab"

        wrapper_env: dict[str, str] = {"COLAB_ACCOUNT": acct["name"]}
        if acct.get("proxyUrl"):
            safe_proxy = validate_proxy_url(str(acct["proxyUrl"]))
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                wrapper_env[key] = safe_proxy
        if acct.get("configDir"):
            cfg_str = str(acct["configDir"])
            wrapper_env["XDG_CONFIG_HOME"] = cfg_str
            wrapper_env["COLAB_CONFIG_DIR"] = cfg_str
        if acct.get("oauthConfig"):
            wrapper_env["COLAB_OAUTH_CONFIG"] = str(acct["oauthConfig"])
        if self._account_allows_env_token_fallback(acct, default_account=settings["defaultAccount"]):
            for env_key in ("COLAB_OAUTH_TOKEN", "GOOGLE_COLAB_TOKEN"):
                val = os.environ.get(env_key, "").strip()
                if val:
                    wrapper_env[env_key] = val

        ssh_args = ["ssh", "--proxy-mode"]
        if force:
            ssh_args.append("--force")
        clean_key = str(ssh_key or "").strip()
        if clean_key:
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in clean_key):
                raise ValueError("Invalid control characters in ssh_key")
            ssh_args.extend(["-i", clean_key])
        ssh_args.extend(["-s", clean_session])
        proxy_argv = tuple(self._cli_argv(binary, ssh_args))
        return {
            "hostname": "colab-session",
            "port": 22,
            "user": "root",
            "account": acct["name"],
            "sessionName": clean_session,
            "proxyArgv": proxy_argv,
            "env": wrapper_env,
        }

    def write_ssh_proxy_wrapper(
        self,
        session_name: str,
        dest_path: str | Path,
        *,
        account: str | None = None,
    ) -> Path:
        """Atomically write an owner-only executable wrapper script keeping proxy creds & XDG_CONFIG_HOME off `ps` argv."""
        spec = self.build_ssh_proxy_spec(session_name, account=account)
        target = Path(dest_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(target.parent, 0o700)
            except OSError:
                pass
        lines = ["#!/bin/sh", "# Managed by REXP ColabProvider (proxy wrapper)", "set -eu"]
        for k in sorted(spec["env"]):
            v = str(spec["env"][k])
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                raise ValueError(f"Invalid wrapper environment variable name: {k!r}")
            lines.append(f"export {k}={shlex.quote(v)}")
        exec_cmd = " ".join(shlex.quote(str(tok)) for tok in spec["proxyArgv"])
        lines.append(f"exec {exec_cmd}")
        payload = ("\n".join(lines) + "\n").encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            if os.name != "nt":
                os.chmod(tmp_name, 0o700)
            os.replace(tmp_name, str(target))
            tmp_name = ""
        finally:
            if tmp_name:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
        return target

    def ssh_proxy_command(
        self,
        session_name: str,
        *,
        account: str | None = None,
        for_display: bool = True,
    ) -> str:
        """Return OpenSSH `ProxyCommand` string. Always redacts proxy credentials when `for_display=True` (default)."""
        acct_name, clean_session = self.parse_instance_id(session_name, account=account)
        acct = self.resolve_account(acct_name)
        binary = self.resolve_binary() or "colab"

        env_assignments: list[str] = []
        if acct.get("proxyUrl"):
            validated_proxy = validate_proxy_url(str(acct["proxyUrl"]))
            eff_proxy = (redact_proxy_url(validated_proxy) or "") if for_display else validated_proxy
            if eff_proxy:
                for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                    env_assignments.append(f"{key}={shlex.quote(eff_proxy)}")
        if acct.get("configDir"):
            cfg_q = shlex.quote(str(acct["configDir"]))
            env_assignments.append(f"XDG_CONFIG_HOME={cfg_q}")
            env_assignments.append(f"COLAB_CONFIG_DIR={cfg_q}")

        base_tokens = self._cli_argv(binary, ["ssh", "--proxy-mode", "-s", clean_session])
        cmd_str = " ".join(shlex.quote(t) for t in base_tokens)
        if env_assignments:
            return f"env {' '.join(env_assignments)} {cmd_str}"
        return cmd_str

    def get_ssh_info(self, instance_id: str) -> dict[str, Any]:
        """Return cloud-compatible SSH info (redacted ProxyCommand hint) for a Colab session."""
        if not self.is_configured():
            return {
                "configured": False,
                "cliAvailable": self.is_cli_available(),
                "provider": self.id,
                "message": "Colab CLI or OAuth token not configured",
            }
        acct_name, clean_session = self.parse_instance_id(instance_id)
        display_proxy = self.ssh_proxy_command(clean_session, account=acct_name, for_display=True)
        return {
            "configured": True,
            "provider": self.id,
            "instanceId": f"{acct_name}:{clean_session}",
            "account": acct_name,
            "sessionName": clean_session,
            "ssh": {
                "host": "colab-session",
                "port": 22,
                "user": "root",
                "transport": "proxy_command",
                "proxyCommand": display_proxy,
                "commandHint": f"ssh -o ProxyCommand={shlex.quote(display_proxy)} root@colab-session",
            },
        }

    def list_sessions(
        self,
        *,
        account: str | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        cli_ok = self.is_cli_available()
        if not cli_ok:
            return {
                "configured": False,
                "cliAvailable": False,
                "provider": self.id,
                "sessions": [],
                "message": "google-colab-cli (`colab`) binary is not available",
            }
        settings = self._effective_settings()
        if account is not None:
            targets = [self.resolve_account(account)]
            cache_key = targets[0]["name"]
        else:
            targets = [a for a in settings["accounts"].values() if self._account_has_token(a)]
            cache_key = "__all__"

        if not targets or not any(self._account_has_token(a) for a in targets):
            return {
                "configured": False,
                "cliAvailable": True,
                "provider": self.id,
                "sessions": [],
                "message": "Colab OAuth token not configured",
            }

        if not force_refresh and self._sessions_cache_ttl_s > 0.0:
            now_m = time.monotonic()
            with self._lock:
                cached = self._sessions_cache.get(cache_key)
                if cached is not None and (now_m - cached[0]) < self._sessions_cache_ttl_s:
                    return copy.deepcopy(cached[1])

        sessions: list[dict[str, Any]] = []
        account_errors: dict[str, str] = {}
        for acct in targets:
            acct_name = acct["name"]
            if not self._account_has_token(acct):
                continue
            try:
                res = self.run_cli(
                    ["sessions", "--json"],
                    account=acct_name,
                    timeout_s=self._effective_read_timeout_s(settings),
                    allow_json_fallback=True,
                )
                if not res["ok"]:
                    account_errors[acct_name] = sanitize_colab_error(
                        res["stderr"],
                        res["stdout"],
                        returncode=res["returncode"],
                        context=f"sessions:{acct_name}",
                    )
                    continue
                parsed = parse_colab_sessions_output(res["stdout"], account=acct_name)
                for sess in parsed:
                    sess["sshProxyCommand"] = self.ssh_proxy_command(sess["name"], account=acct_name)
                    sessions.append(sess)
            except Exception as exc:
                account_errors[acct_name] = sanitize_colab_error(
                    str(exc),
                    context=f"sessions:{acct_name}",
                )

        out: dict[str, Any] = {
            "configured": True,
            "cliAvailable": True,
            "provider": self.id,
            "sessions": sessions,
        }
        if account_errors:
            out["accountErrors"] = account_errors
        if self._sessions_cache_ttl_s > 0.0 and not account_errors and not out.get("error"):
            with self._lock:
                self._sessions_cache[cache_key] = (time.monotonic(), copy.deepcopy(out))
        return out

    def list_instances(
        self,
        *,
        total_budget_s: float | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """ProviderPlugin cloud-compatible alias returning normalized sessions as instances."""
        _ = total_budget_s
        res = self.list_sessions(force_refresh=force_refresh)
        instances = [
            {
                "id": f"{s['account']}:{s['name']}",
                "provider": self.id,
                "name": s["name"],
                "account": s["account"],
                "region": "google-colab",
                "status": str(s.get("status") or "running").strip().lower() or "running",
                "gpuName": s.get("gpu") or s.get("tpu") or "CPU",
                "gpuCount": 1 if (s.get("gpu") or s.get("tpu")) else 0,
                "nonGpuMode": not bool(s.get("gpu") or s.get("tpu")),
                "highMem": bool(s.get("highMem")),
                "sshProxyCommand": s.get("sshProxyCommand"),
                "ssh": {
                    "host": "colab-session",
                    "port": 22,
                    "user": "root",
                    "transport": "proxy_command",
                    "proxyCommand": s.get("sshProxyCommand"),
                },
            }
            for s in (res.get("sessions") or [])
        ]
        out = {
            "configured": bool(res.get("configured")),
            "cliAvailable": bool(res.get("cliAvailable")),
            "provider": self.id,
            "instances": instances,
        }
        if res.get("message"):
            out["message"] = res["message"]
        acct_errors = res.get("accountErrors")
        if acct_errors:
            out["accountErrors"] = acct_errors
            if not instances and not out.get("error"):
                if isinstance(acct_errors, Mapping):
                    out["error"] = "; ".join(f"{k}: {v}" for k, v in acct_errors.items())
                else:
                    out["error"] = str(acct_errors)
        return out

    def get_usage(self, *, account: str | None = None) -> dict[str, Any]:
        cli_ok = self.is_cli_available()
        acct = self.resolve_account(account)
        if not cli_ok or not self._account_has_token(acct):
            return {
                "configured": False,
                "cliAvailable": cli_ok,
                "provider": self.id,
                "account": acct["name"],
                "ccuBalance": None,
                "burnRatePerHour": None,
                "estimatedHoursRemaining": None,
                "tier": None,
                "message": "google-colab-cli unavailable" if not cli_ok else "Colab OAuth token not configured",
            }
        res = self.run_cli(
            ["usage", "--json"],
            account=acct["name"],
            timeout_s=self._effective_read_timeout_s(),
            allow_json_fallback=True,
        )
        if not res["ok"]:
            err = sanitize_colab_error(
                res["stderr"],
                res["stdout"],
                returncode=res["returncode"],
                context=f"usage:{acct['name']}",
            )
            raise RuntimeError(f"colab usage failed for account '{acct['name']}': {err}")
        usage = parse_colab_usage_output(res["stdout"], account=acct["name"])
        usage["provider"] = self.id
        return usage

    def get_wallet(
        self,
        *,
        account: str | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Return CCU wallet balance backed by `get_usage()`, aligned with `capabilities['billing'] = True`."""
        cli_ok = self.is_cli_available()
        if not cli_ok:
            return {
                "configured": False,
                "cliAvailable": False,
                "provider": self.id,
                "balance": None,
                "currency": "CCU",
                "message": "google-colab-cli (`colab`) binary is not available",
            }
        settings = self._effective_settings()
        if account is not None:
            targets = [self.resolve_account(account)]
            cache_key = targets[0]["name"]
        else:
            targets = [a for a in settings["accounts"].values() if self._account_has_token(a)]
            cache_key = "__all__"

        if not targets or not any(self._account_has_token(a) for a in targets):
            return {
                "configured": False,
                "cliAvailable": True,
                "provider": self.id,
                "balance": None,
                "currency": "CCU",
                "message": "Colab OAuth token not configured",
            }

        if not force_refresh and self._wallet_cache_ttl_s > 0.0:
            now_m = time.monotonic()
            with self._lock:
                cached = self._wallet_cache.get(cache_key)
                if cached is not None and (now_m - cached[0]) < self._wallet_cache_ttl_s:
                    return copy.deepcopy(cached[1])

        account_wallets: list[dict[str, Any]] = []
        account_errors: dict[str, str] = {}
        balances: list[float] = []
        for acct in targets:
            acct_name = acct["name"]
            if not self._account_has_token(acct):
                continue
            try:
                usage = self.get_usage(account=acct_name)
                bal = num_or_null(usage.get("ccuBalance"))
                if bal is not None:
                    balances.append(float(bal))
                account_wallets.append(
                    {
                        "account": acct_name,
                        "balance": round(float(bal), 3) if bal is not None else None,
                        "burnRatePerHour": usage.get("burnRatePerHour"),
                        "estimatedHoursRemaining": usage.get("estimatedHoursRemaining"),
                        "tier": usage.get("tier"),
                    }
                )
            except Exception as exc:
                account_errors[acct_name] = sanitize_colab_error(
                    str(exc),
                    context=f"wallet:{acct_name}",
                )

        total_balance = round(sum(balances), 3) if balances else None
        out: dict[str, Any] = {
            "configured": True,
            "cliAvailable": True,
            "provider": self.id,
            "balance": total_balance,
            "currency": "CCU",
            "accounts": account_wallets,
        }
        if len(account_wallets) == 1:
            single = account_wallets[0]
            out["account"] = single["account"]
            out["burnRatePerHour"] = single["burnRatePerHour"]
            out["estimatedHoursRemaining"] = single["estimatedHoursRemaining"]
            out["tier"] = single["tier"]
        if account_errors:
            out["accountErrors"] = account_errors
            if not account_wallets:
                out["error"] = "; ".join(f"{k}: {v}" for k, v in account_errors.items())
        if self._wallet_cache_ttl_s > 0.0 and not account_errors and not out.get("error"):
            with self._lock:
                self._wallet_cache[cache_key] = (time.monotonic(), copy.deepcopy(out))
        return out

    def check_ccu_guard(
        self,
        *,
        min_ccu_balance: float | None = None,
        max_burn_rate: float | None = None,
        account: str | None = None,
    ) -> dict[str, Any]:
        settings = self._effective_settings()
        acct = self.resolve_account(account)
        req_min = (
            validate_non_negative_finite(min_ccu_balance, "minCcuBalance")
            if min_ccu_balance is not None
            else 0.0
        )
        eff_min = max(
            0.0,
            validate_non_negative_finite(settings["minCcuBalance"], "minCcuBalance"),
            validate_non_negative_finite(acct.get("minCcuBalance") or 0.0, "minCcuBalance"),
            req_min,
        )
        eff_max_burn = tightest_max_burn_rate(
            settings["maxBurnRate"],
            acct.get("maxBurnRate"),
            max_burn_rate,
        )
        if eff_min <= 0.0 and eff_max_burn is None:
            return {
                "allowed": True,
                "guarded": False,
                "reason": "",
                "minCcuBalance": eff_min,
                "maxBurnRate": eff_max_burn,
                "usage": None,
            }

        usage = self.get_usage(account=acct["name"])
        if not usage.get("configured"):
            return {
                "allowed": False,
                "guarded": True,
                "reason": str(usage.get("message") or "Colab account is not configured"),
                "minCcuBalance": eff_min,
                "maxBurnRate": eff_max_burn,
                "usage": usage,
            }

        balance = usage.get("ccuBalance")
        burn_rate = usage.get("burnRatePerHour")
        if eff_min > 0.0:
            if balance is None:
                return {
                    "allowed": False,
                    "guarded": True,
                    "reason": (
                        f"Unable to verify CCU balance for account '{acct['name']}' "
                        f"while minCcuBalance guard ({eff_min:.2f}) is active"
                    ),
                    "minCcuBalance": eff_min,
                    "maxBurnRate": eff_max_burn,
                    "usage": usage,
                }
            if float(balance) < eff_min:
                return {
                    "allowed": False,
                    "guarded": True,
                    "reason": (
                        f"CCU balance ({float(balance):.2f}) for account '{acct['name']}' "
                        f"is below minimum guard ({eff_min:.2f})"
                    ),
                    "minCcuBalance": eff_min,
                    "maxBurnRate": eff_max_burn,
                    "usage": usage,
                }

        if eff_max_burn is not None:
            if burn_rate is None:
                return {
                    "allowed": False,
                    "guarded": True,
                    "reason": (
                        f"Unable to verify CCU burn rate for account '{acct['name']}' "
                        f"while maxBurnRate guard ({eff_max_burn:.2f}/h) is active"
                    ),
                    "minCcuBalance": eff_min,
                    "maxBurnRate": eff_max_burn,
                    "usage": usage,
                }
            if float(burn_rate) > float(eff_max_burn):
                return {
                    "allowed": False,
                    "guarded": True,
                    "reason": (
                        f"CCU burn rate ({float(burn_rate):.2f}/h) for account '{acct['name']}' "
                        f"exceeds maximum guard ({float(eff_max_burn):.2f}/h)"
                    ),
                    "minCcuBalance": eff_min,
                    "maxBurnRate": eff_max_burn,
                    "usage": usage,
                }

        return {
            "allowed": True,
            "guarded": True,
            "reason": "",
            "minCcuBalance": eff_min,
            "maxBurnRate": eff_max_burn,
            "usage": usage,
        }

    def list_active_sessions_for_account(self, account: str | None = None) -> list[dict[str, Any]]:
        """Query live non-stopped sessions for a single account (fail-closed on CLI errors)."""
        _, acct = self._require_ready(account)
        res = self.run_cli(
            ["sessions", "--json"],
            account=acct["name"],
            timeout_s=self._effective_read_timeout_s(),
            allow_json_fallback=True,
        )
        if not res["ok"]:
            err = sanitize_colab_error(
                res["stderr"],
                res["stdout"],
                returncode=res["returncode"],
                context=f"sessions:{acct['name']}",
            )
            raise RuntimeError(f"colab sessions failed for account '{acct['name']}': {err}")
        parsed = parse_colab_sessions_output(res["stdout"], account=acct["name"])
        return [s for s in parsed if str(s.get("status") or "").strip().lower() != "stopped"]

    def create_session(
        self,
        name: str | None = None,
        *,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        account: str | None = None,
        min_ccu_balance: float | None = None,
        max_burn_rate: float | None = None,
    ) -> dict[str, Any]:
        _, acct = self._require_ready(account)
        clean_name = validate_colab_ident(name, "session") if name else None
        clean_gpu = validate_colab_accelerator(gpu, "gpu") if gpu else None
        clean_tpu = validate_colab_accelerator(tpu, "tpu") if tpu else None
        if clean_gpu and clean_tpu:
            raise ValueError("Specify either gpu or tpu, not both")

        acct_name = acct["name"]
        max_conc = max(1, int(acct.get("maxConcurrency") or 1))
        with self._get_account_lock(acct_name):
            guard = self.check_ccu_guard(
                min_ccu_balance=min_ccu_balance,
                max_burn_rate=max_burn_rate,
                account=acct_name,
            )
            if not guard["allowed"]:
                raise ColabGuardError(guard["reason"])

            active_sessions = self.list_active_sessions_for_account(account=acct_name)
            if len(active_sessions) >= max_conc:
                active_names = ", ".join(s["name"] for s in active_sessions[:4])
                raise ColabConcurrencyError(
                    f"Account '{acct_name}' already has {len(active_sessions)}/{max_conc} active session(s) "
                    f"({active_names}); stop an existing session before creating another"
                )

            cli_args = ["new"]
            if clean_name:
                cli_args.extend(["-s", clean_name])
            if clean_gpu:
                cli_args.extend(["--gpu", clean_gpu])
            if clean_tpu:
                cli_args.extend(["--tpu", clean_tpu])
            if high_mem:
                cli_args.append("--high-mem")

            res = self.run_cli(cli_args, account=acct_name, timeout_s=max(self.timeout_s, 210.0))
            if not res["ok"]:
                err = sanitize_colab_error(
                    res["stderr"],
                    res["stdout"],
                    returncode=res["returncode"],
                    context=f"new:{acct_name}",
                )
                raise RuntimeError(f"colab new failed for account '{acct_name}': {err}")

        self._invalidate_read_caches()

        parsed = _extract_json(res["stdout"])
        resolved_name = clean_name
        runtime_id: str | None = None
        if isinstance(parsed, Mapping):
            resolved_name = str(
                parsed.get("name") or parsed.get("session") or parsed.get("sessionName") or resolved_name or ""
            ).strip() or resolved_name
            runtime_id = str(parsed.get("runtimeId") or parsed.get("runtime_id") or "").strip() or None
        if not resolved_name:
            m = re.search(r"(?:session|created|name)\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9._-]{0,63})", res["stdout"], re.IGNORECASE)
            resolved_name = m.group(1) if m else f"colab-{int(time.time())}"

        return {
            "ok": True,
            "provider": self.id,
            "account": acct_name,
            "name": resolved_name,
            "status": "running",
            "gpu": clean_gpu,
            "tpu": clean_tpu,
            "highMem": bool(high_mem),
            "runtimeId": runtime_id,
            "sshProxyCommand": self.ssh_proxy_command(resolved_name, account=acct_name),
            "usage": guard.get("usage"),
            "raw": parsed if parsed is not None else res["stdout"].strip(),
        }

    def stop_session(self, name: str, *, account: str | None = None) -> dict[str, Any]:
        clean_name = validate_colab_ident(name, "session")
        _, acct = self._require_ready(account)
        res = self.run_cli(["stop", "-s", clean_name], account=acct["name"])
        if not res["ok"]:
            err = sanitize_colab_error(
                res["stderr"],
                res["stdout"],
                returncode=res["returncode"],
                context=f"stop:{acct['name']}",
            )
            raise RuntimeError(f"colab stop failed for session '{clean_name}': {err}")
        self._invalidate_read_caches()
        parsed = _extract_json(res["stdout"])
        return {
            "ok": True,
            "provider": self.id,
            "account": acct["name"],
            "name": clean_name,
            "status": "stopped",
            "raw": parsed if parsed is not None else res["stdout"].strip(),
        }

    def build_run_argv(
        self,
        script_path: str,
        *,
        args: Sequence[str] = (),
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        session_name: str | None = None,
        account: str | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """Build `(argv, env)` for `colab run` ephemeral execution."""
        binary, acct = self._require_ready(account)
        cli_args = ["run"]
        if session_name:
            cli_args.extend(["-s", validate_colab_ident(session_name, "session")])
        if gpu:
            cli_args.extend(["--gpu", validate_colab_accelerator(gpu, "gpu")])
        if tpu:
            cli_args.extend(["--tpu", validate_colab_accelerator(tpu, "tpu")])
        if high_mem:
            cli_args.append("--high-mem")
        cli_args.append("--")
        cli_args.append(str(script_path))
        cli_args.extend(str(a) for a in args)
        return self._cli_argv(binary, cli_args), self.build_env(account=acct["name"], ensure_config_dir=True)

    def build_ssh_exec_argv(
        self,
        session_name: str,
        command: str | Sequence[str],
        *,
        account: str | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """Build `(argv, env)` for `colab ssh -s <session> -- <cmd...>` pooled execution."""
        binary, acct = self._require_ready(account)
        clean_session = validate_colab_ident(session_name, "session")
        if isinstance(command, str):
            cmd_str = command.strip()
            if not cmd_str:
                raise ValueError("command must not be empty")
            if any(tok in cmd_str for tok in ("&&", "||", "|", ";", ">", "<", "\n", "$(")):
                cmd_tokens = ["sh", "-c", cmd_str]
            else:
                try:
                    cmd_tokens = shlex.split(cmd_str)
                except ValueError:
                    cmd_tokens = ["sh", "-c", cmd_str]
        else:
            cmd_tokens = [str(x) for x in command if str(x) != ""]
        if not cmd_tokens:
            raise ValueError("command must not be empty")
        cli_args = ["ssh", "-s", clean_session, "--", *cmd_tokens]
        return self._cli_argv(binary, cli_args), self.build_env(account=acct["name"], ensure_config_dir=True)

    # ProviderPlugin lifecycle hooks
    def start(self, ctx: Any) -> None:
        cfg = ctx.get_plugin_config() if ctx is not None else {}
        with self._lock:
            self._cfg = dict(cfg or {})
            self._sessions_cache.clear()
            self._wallet_cache.clear()

    def refresh(self, ctx: Any) -> None:
        self.start(ctx)

    def stop(self) -> None:
        return None
