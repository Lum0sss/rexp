"""Forward-Auth plugin for external Traefik + Authelia / Pocket ID / OAuth2 Proxy."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import AuthContext


class ForwardAuthPlugin:
    id = "forward-auth"
    name = "External Reverse-Proxy Forward-Auth"
    version = "0.2.0"
    description = "信任外部反代（Traefik + Authelia / Pocket ID / OAuth2 Proxy / Nginx auth_request）透传的身份头。"

    def __init__(
        self,
        *,
        trust_proxy_headers: bool = False,
        user_header: str = "x-auth-request-user",
        fallback_user_header: str = "x-forwarded-user",
        email_header: str = "x-auth-request-email",
        groups_header: str = "x-auth-request-groups",
        admin_groups: Sequence[str] = ("admin",),
        config_getter: Any = None,
    ) -> None:
        self._defaults = {
            "trustProxyHeaders": bool(trust_proxy_headers),
            "userHeader": user_header.lower(),
            "fallbackUserHeader": fallback_user_header.lower(),
            "emailHeader": email_header.lower(),
            "groupsHeader": groups_header.lower(),
            "adminGroups": [g.lower() for g in admin_groups],
        }
        self._config_getter = config_getter

    def _cfg(self) -> dict[str, Any]:
        merged = dict(self._defaults)
        if callable(self._config_getter):
            raw = self._config_getter() or {}
            if isinstance(raw, Mapping):
                merged.update(raw)
        return merged

    def authenticate(self, headers: Mapping[str, str]) -> AuthContext | None:
        cfg = self._cfg()
        if not bool(cfg.get("trustProxyHeaders", False)):
            return None

        lower = {str(k).lower(): str(v) for k, v in headers.items()}
        user_hdr = str(cfg.get("userHeader") or "x-auth-request-user").lower()
        fallback_hdr = str(cfg.get("fallbackUserHeader") or "x-forwarded-user").lower()
        email_hdr = str(cfg.get("emailHeader") or "x-auth-request-email").lower()
        groups_hdr = str(cfg.get("groupsHeader") or "x-auth-request-groups").lower()
        admin_groups = {str(g).strip().lower() for g in (cfg.get("adminGroups") or ["admin"])}

        user_val = (
            lower.get(user_hdr)
            or lower.get(fallback_hdr)
            or lower.get("remote-user")
            or ""
        ).strip()
        if not user_val:
            return None

        email = lower.get(email_hdr, "").strip()
        groups_raw = lower.get(groups_hdr, "")
        groups = tuple(g.strip() for g in groups_raw.split(",") if g.strip())
        role = "admin" if any(g.lower() in admin_groups for g in groups) else "viewer"

        return AuthContext(
            user_id=user_val,
            name=user_val,
            email=email,
            groups=groups,
            role=role,  # type: ignore[arg-type]
            strategy="forward-auth",
            authenticated=True,
        )
