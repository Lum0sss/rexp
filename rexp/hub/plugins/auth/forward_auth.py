"""Forward-Auth plugin for external Traefik + Authelia / Pocket ID / OAuth2 Proxy."""
from __future__ import annotations

import hmac
import ipaddress
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import AuthContext, parse_strict_bool


_BIDI_CHARS = frozenset({
    "\u200e", "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069",
})


def _is_valid_forward_auth_user(user_val: str) -> bool:
    if not user_val or len(user_val) > 64:
        return False
    if user_val.startswith("-") or "/" in user_val or "\\" in user_val or ".." in user_val:
        return False
    for ch in user_val:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or ch in _BIDI_CHARS:
            return False
    return True


def _parse_group_list(raw: Any, *, default: Sequence[str] = ()) -> set[str]:
    if raw is None:
        return {str(g).strip().lower() for g in default if str(g).strip()}
    if isinstance(raw, str):
        return {g.strip().lower() for g in raw.split(",") if g.strip()}
    if isinstance(raw, (list, tuple, set, frozenset)):
        return {str(g).strip().lower() for g in raw if str(g).strip()}
    return set()


def _parse_trusted_proxies(raw: Any) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    if raw is None:
        items: list[str] = ["127.0.0.1/32", "::1/128"]
    elif isinstance(raw, str):
        items = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        items = [str(p).strip() for p in raw if str(p).strip()]
    else:
        return []
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in items:
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return nets


def _normalize_ip(raw_ip: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not raw_ip:
        return None
    text = str(raw_ip).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if "%" in text:
        text = text.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _is_peer_trusted(
    remote_addr: str | None,
    trusted_nets: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    if not trusted_nets:
        return False
    ip = _normalize_ip(remote_addr)
    if ip is None:
        return False
    for net in trusted_nets:
        if ip.version == net.version and ip in net:
            return True
    return False


def _extract_single_header(headers: Mapping[str, str], name: str) -> tuple[bool, str]:
    """Return `(ok, value)`. Fails closed (`ok=False`) on duplicate headers or control chars."""
    if not name:
        return True, ""
    target = name.lower()
    if hasattr(headers, "get_all"):
        try:
            vals = headers.get_all(name)  # type: ignore[attr-defined]
        except Exception:
            vals = None
        if vals is not None:
            if len(vals) > 1:
                return False, ""
            raw_val = str(vals[0]) if vals else ""
            if any(ch in raw_val for ch in ("\r", "\n", "\x00")):
                return False, ""
            return True, raw_val.strip()

    matched = [str(v) for k, v in headers.items() if str(k).lower() == target]
    if len(matched) > 1:
        return False, ""
    raw_val = matched[0] if matched else ""
    if any(ch in raw_val for ch in ("\r", "\n", "\x00")):
        return False, ""
    return True, raw_val.strip()


class ForwardAuthPlugin:
    id = "forward-auth"
    name = "External Reverse-Proxy Forward-Auth"
    version = "0.2.0"
    description = "信任外部反代（Traefik + Authelia / Pocket ID / OAuth2 Proxy / Nginx auth_request）透传的身份头。"

    def __init__(
        self,
        *,
        trust_proxy_headers: bool = False,
        trusted_proxies: Sequence[str] = ("127.0.0.1", "::1"),
        shared_secret_header: str = "",
        shared_secret: str = "",
        user_header: str = "x-auth-request-user",
        fallback_user_header: str = "x-forwarded-user",
        email_header: str = "x-auth-request-email",
        groups_header: str = "x-auth-request-groups",
        admin_groups: Sequence[str] = ("admin",),
        writer_groups: Sequence[str] = (),
        config_getter: Any = None,
    ) -> None:
        self._defaults = {
            "trustProxyHeaders": bool(trust_proxy_headers),
            "trustedProxies": list(trusted_proxies),
            "sharedSecretHeader": str(shared_secret_header or "").strip().lower(),
            "sharedSecret": str(shared_secret or ""),
            "userHeader": user_header.lower(),
            "fallbackUserHeader": fallback_user_header.lower(),
            "emailHeader": email_header.lower(),
            "groupsHeader": groups_header.lower(),
            "adminGroups": [g.lower() for g in admin_groups],
            "writerGroups": [g.lower() for g in writer_groups],
        }
        self._config_getter = config_getter

    def _cfg(self) -> dict[str, Any]:
        merged = dict(self._defaults)
        if callable(self._config_getter):
            raw = self._config_getter() or {}
            if isinstance(raw, Mapping):
                merged.update(raw)
        return merged

    def authenticate(
        self,
        headers: Mapping[str, str],
        *,
        remote_addr: str | None = None,
    ) -> AuthContext | None:
        cfg = self._cfg()
        try:
            trust_headers = parse_strict_bool(cfg.get("trustProxyHeaders"), "trustProxyHeaders", default=False)
        except ValueError:
            return None
        if not trust_headers:
            return None

        trusted_nets = _parse_trusted_proxies(cfg.get("trustedProxies"))
        if not _is_peer_trusted(remote_addr, trusted_nets):
            return None

        secret_hdr_cfg = str(cfg.get("sharedSecretHeader") or "").strip().lower()
        expected_secret = str(cfg.get("sharedSecret") or "")
        if secret_hdr_cfg and not expected_secret.strip():
            # Fail closed: sharedSecretHeader configured but sharedSecret is empty/missing.
            return None
        if expected_secret:
            secret_hdr = secret_hdr_cfg or "x-rexp-proxy-secret"
            ok_sec, got_secret = _extract_single_header(headers, secret_hdr)
            if (
                not ok_sec
                or not got_secret
                or not hmac.compare_digest(got_secret.encode("utf-8"), expected_secret.encode("utf-8"))
            ):
                return None

        user_hdr = str(cfg.get("userHeader") or "x-auth-request-user").strip().lower()
        fallback_hdr = str(cfg.get("fallbackUserHeader") or "").strip().lower()
        email_hdr = str(cfg.get("emailHeader") or "x-auth-request-email").strip().lower()
        groups_hdr = str(cfg.get("groupsHeader") or "x-auth-request-groups").strip().lower()

        ok_u, user_primary = _extract_single_header(headers, user_hdr)
        ok_fb, user_fallback = _extract_single_header(headers, fallback_hdr) if fallback_hdr else (True, "")
        ok_em, email = _extract_single_header(headers, email_hdr)
        ok_gr, groups_raw = _extract_single_header(headers, groups_hdr)
        if not (ok_u and ok_fb and ok_em and ok_gr):
            return None

        # Reject conflicting dual identity headers
        if user_primary and user_fallback and user_primary != user_fallback:
            return None

        user_val = (user_primary or user_fallback).strip()
        if not _is_valid_forward_auth_user(user_val):
            return None

        admin_groups = _parse_group_list(cfg.get("adminGroups"), default=("admin",))
        writer_groups = _parse_group_list(cfg.get("writerGroups"), default=())

        groups = tuple(g.strip() for g in groups_raw.split(",") if g.strip())
        lower_groups = {g.lower() for g in groups}
        if lower_groups & admin_groups:
            role = "admin"
        elif lower_groups & writer_groups:
            role = "writer"
        else:
            role = "viewer"

        return AuthContext(
            user_id=user_val,
            name=user_val,
            email=email,
            groups=groups,
            role=role,  # type: ignore[arg-type]
            strategy="forward-auth",
            authenticated=True,
        )
