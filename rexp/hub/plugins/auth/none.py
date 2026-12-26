"""Default v1 AuthPlugin: no built-in login authentication (direct access)."""
from __future__ import annotations

from typing import Mapping

from rexp.hub.kernel.contracts import AuthContext


class NoneAuthPlugin:
    id = "none"
    name = "No Auth (Default v1)"
    version = "0.2.0"
    description = "第一版默认免认证模式，放行请求并返回匿名管理员上下文；未来可无缝切换外部 OAuth/ForwardAuth。"

    def authenticate(
        self,
        headers: Mapping[str, str],
        *,
        remote_addr: str | None = None,
    ) -> AuthContext:
        return AuthContext(
            user_id="local-admin",
            name="Local Admin",
            email="",
            groups=("admin",),
            role="admin",
            strategy="none",
            authenticated=True,
        )
