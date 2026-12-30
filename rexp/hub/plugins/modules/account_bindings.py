"""Module 9: Authelia / Forward-Auth Per-Node Account Bindings, Legacy Linking & Personal API Keys.

Reuses the existing `user_node_bindings` and `user_api_keys` tables in `HubStore` (`hub.db`) and exposes:
- `GET /api/plugins/auth/bindings/me` (`viewer+`): caller's bound node accounts + linked legacy account
- `GET /api/plugins/auth/bindings` (`admin` only): all users' per-node bindings
- `PUT /api/plugins/auth/bindings` (`admin` only): upsert `(username, nodeId, serverUsername, uid?, linkedLegacyUser?)`
- `DELETE /api/plugins/auth/bindings` (`admin` only): delete a per-node binding
- `POST /api/plugins/auth/link-legacy` (`viewer+`): safely link an existing legacy local Hub account to the
  current external (`forward-auth`) identity with PBKDF2 password verification and privilege-escalation guardrails
- `GET /api/plugins/account-bindings/api-keys[?all=1]` (`viewer+`; `?all=1` requires `admin`): list personal API key
  metadata scoped to the active auth provider
- `POST /api/plugins/account-bindings/api-keys` (`viewer+`; requires authenticated non-`none`, non-`api-key` session):
  mint a personal API key (`rexp_...`) with optional `expiresInDays` (1..365)
- `DELETE /api/plugins/account-bindings/api-keys/:key_id` (`viewer+` owner or `admin`; blocked for `api-key` callers):
  revoke a personal API key
"""
from __future__ import annotations

try:
    import pwd
except ImportError:  # pragma: no cover - Windows
    pwd = None  # type: ignore[assignment]
import shlex
import subprocess
import threading
import time
from typing import Any, Mapping

from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.schedulers.slurm import _HUB_PROTECTED_USERS, resolve_local_os_user
from rexp.hub.store import (
    FORBIDDEN_UIDS,
    MAX_NON_SYSTEM_UID,
    MIN_NON_SYSTEM_UID,
    _ASCII_DIGITS_RE,
    AccountBindingError,
    validate_api_key_name,
    validate_auth_provider,
    validate_hub_username,
    validate_node_id,
    validate_non_system_uid,
    validate_posix_username,
)


def _require_authenticated(req: Mapping[str, Any]) -> Any:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    return user


def _require_admin(req: Mapping[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")
    return user


def _require_hub_store(ctx: Any) -> Any:
    hub_store = ctx.get_hub_store()
    if hub_store is None:
        raise RouteError(503, "Hub store is unavailable", code="SERVICE_UNAVAILABLE")
    return hub_store


def _extract_field(
    mapping: Mapping[str, Any],
    camel_key: str,
    snake_key: str | None = None,
) -> tuple[bool, Any]:
    has_camel = camel_key in mapping
    has_snake = bool(snake_key and snake_key in mapping)
    if has_camel and has_snake:
        if mapping[camel_key] != mapping[snake_key]:  # type: ignore[index]
            raise RouteError(
                400,
                f"Conflicting fields {camel_key!r} and {snake_key!r}",
                code="CONFLICTING_FIELDS",
            )
        return True, mapping[camel_key]
    if has_camel:
        return True, mapping[camel_key]
    if has_snake and snake_key is not None:
        return True, mapping[snake_key]
    return False, None


def _inspect_hub_uid(
    uid: int | None,
    server_username: str,
    *,
    binding_username: str | None = None,
    binding_is_admin: bool = False,
) -> dict[str, Any]:
    """Check whether `uid` (or `server_username`) is ready, missing, or conflicting on the Hub OS."""
    safe_uid = uid if (isinstance(uid, int) and not isinstance(uid, bool)) else None
    clean_server = str(server_username or "").strip()
    uid_out_of_range = safe_uid is not None and (
        safe_uid < MIN_NON_SYSTEM_UID
        or safe_uid > MAX_NON_SYSTEM_UID
        or safe_uid in FORBIDDEN_UIDS
    )
    if pwd is None:
        if uid_out_of_range:
            return {
                "hubStatus": "conflict",
                "hubLocalUser": None,
                "suggestedPlaceholder": None,
                "createCommand": None,
            }
        if safe_uid is None and clean_server.lower() in _HUB_PROTECTED_USERS:
            return {
                "hubStatus": "conflict",
                "hubLocalUser": clean_server,
                "suggestedPlaceholder": None,
                "createCommand": None,
            }
        has_valid_uid = safe_uid is not None and not uid_out_of_range
        return {
            "hubStatus": "unknown",
            "hubLocalUser": None,
            "suggestedPlaceholder": f"rexp_u{safe_uid}" if has_valid_uid else None,
            "createCommand": (
                f"sudo useradd -M -s /usr/sbin/nologin -u {safe_uid} rexp_u{safe_uid}"
                if has_valid_uid
                else None
            ),
        }

    clean_binding = str(binding_username or "").strip() or None
    current_os = resolve_local_os_user()

    def _is_conflicting_local_account(local_uid: int, local_name: str) -> bool:
        if (
            local_uid < MIN_NON_SYSTEM_UID
            or local_uid > MAX_NON_SYSTEM_UID
            or local_uid in FORBIDDEN_UIDS
            or not local_name
            or local_name.lower() in _HUB_PROTECTED_USERS
        ):
            return True
        if current_os and local_name == current_os:
            # Hub's own service user binding themselves is only valid for admins
            # (and never when current_os itself is a protected system account).
            return not (
                binding_is_admin
                and clean_binding is not None
                and clean_binding == current_os
            )
        return False

    entry = None
    if safe_uid is not None:
        if uid_out_of_range:
            return {
                "hubStatus": "conflict",
                "hubLocalUser": None,
                "suggestedPlaceholder": None,
                "createCommand": None,
            }
        try:
            entry = pwd.getpwuid(safe_uid)
        except (KeyError, OverflowError):
            entry = None
        if entry is None:
            placeholder = f"rexp_u{safe_uid}"
            return {
                "hubStatus": "missing",
                "hubLocalUser": None,
                "suggestedPlaceholder": placeholder,
                "createCommand": f"sudo useradd -M -s /usr/sbin/nologin -u {safe_uid} {placeholder}",
            }
        local_name = str(entry.pw_name or "").strip()
        local_uid = int(entry.pw_uid)
        if _is_conflicting_local_account(local_uid, local_name):
            return {
                "hubStatus": "conflict",
                "hubLocalUser": local_name,
                "suggestedPlaceholder": f"rexp_u{safe_uid}",
                "createCommand": None,
            }
        return {
            "hubStatus": "ok",
            "hubLocalUser": local_name,
            "suggestedPlaceholder": local_name,
            "createCommand": None,
        }

    # No explicit UID recorded yet: check protected names and whether server_username exists locally on Hub.
    if clean_server.lower() in _HUB_PROTECTED_USERS:
        return {
            "hubStatus": "conflict",
            "hubLocalUser": clean_server,
            "suggestedPlaceholder": None,
            "createCommand": None,
        }
    try:
        entry = pwd.getpwnam(clean_server)
    except KeyError:
        entry = None
    if entry is None:
        return {
            "hubStatus": "unknown",
            "hubLocalUser": None,
            "suggestedPlaceholder": None,
            "createCommand": None,
        }
    local_uid = int(entry.pw_uid)
    local_name = str(entry.pw_name or "").strip()
    if _is_conflicting_local_account(local_uid, local_name):
        return {
            "hubStatus": "conflict",
            "hubLocalUser": local_name,
            "suggestedPlaceholder": None,
            "createCommand": None,
        }
    return {
        "hubStatus": "ok",
        "hubLocalUser": local_name,
        "suggestedPlaceholder": local_name,
        "createCommand": None,
    }


def _serialize_binding(
    item: Mapping[str, Any],
    *,
    binding_is_admin: bool = False,
) -> dict[str, Any]:
    uid_val = item.get("uid")
    safe_uid = uid_val if (isinstance(uid_val, int) and not isinstance(uid_val, bool)) else None
    server_user = str(item["server_username"])
    binding_user = str(item.get("username") or "").strip() or None
    hub_info = _inspect_hub_uid(
        safe_uid,
        server_user,
        binding_username=binding_user,
        binding_is_admin=binding_is_admin,
    )
    return {
        "username": item["username"],
        "nodeId": item["node_id"],
        "serverUsername": server_user,
        "uid": safe_uid,
        "authProvider": item.get("auth_provider") or "local",
        "linkedLegacyUser": item.get("linked_legacy_user"),
        "verifiedAt": item.get("verified_at") or "",
        "updatedAt": item.get("updated_at") or item.get("verified_at") or "",
        **hub_info,
    }


def _serialize_legacy_link(link: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not link or not link.get("legacy_username"):
        return None
    return {
        "legacyUsername": link["legacy_username"],
        "authProvider": link.get("auth_provider") or "forward-auth",
        "linkedAt": link.get("linked_at") or "",
    }


def _node_username_map(bindings: list[dict[str, Any]]) -> dict[str, str]:
    return {b["node_id"]: b["server_username"] for b in bindings}


def _extra_privileged_usernames(ctx: Any) -> set[str]:
    cfg = ctx.get_plugin_config() or {}
    raw = cfg.get("privilegedUsernames")
    if isinstance(raw, str):
        return {p.strip().lower() for p in raw.split(",") if p.strip()}
    if isinstance(raw, (list, tuple, set, frozenset)):
        return {str(p).strip().lower() for p in raw if str(p).strip()}
    return set()


def _parse_optional_uid(raw: Any) -> int | None:
    if raw is None:
        return None
    try:
        return validate_non_system_uid(raw, allow_string=False)
    except AccountBindingError as exc:
        raise RouteError(exc.status, str(exc), code=exc.code) from exc


class AccountBindingsModulePlugin:
    id = "account-bindings"
    name = "Account Bindings & Legacy Account Linking"
    version = "0.1.0"
    description = "Authelia / Forward-Auth 统一身份与多节点 Linux 账号映射及旧本地账号安全绑定。"

    def __init__(self) -> None:
        self._link_rate_lock = threading.Lock()
        self._link_failures_by_legacy: dict[str, list[float]] = {}
        self._link_failures_by_caller: dict[str, list[float]] = {}
        self._link_sem = threading.Semaphore(4)

    def _check_link_rate_limit(self, caller: str, legacy_user: str) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        caller_key = caller.strip().lower()
        legacy_key = legacy_user.strip().lower()
        with self._link_rate_lock:
            legacy_hits = [ts for ts in self._link_failures_by_legacy.get(legacy_key, ()) if ts >= cutoff]
            if legacy_hits:
                self._link_failures_by_legacy[legacy_key] = legacy_hits
            else:
                self._link_failures_by_legacy.pop(legacy_key, None)

            caller_hits = [ts for ts in self._link_failures_by_caller.get(caller_key, ()) if ts >= cutoff]
            if caller_hits:
                self._link_failures_by_caller[caller_key] = caller_hits
            else:
                self._link_failures_by_caller.pop(caller_key, None)

            if len(legacy_hits) >= 5 or len(caller_hits) >= 10:
                raise RouteError(
                    429,
                    "Too many failed legacy account link attempts; try again in 60 seconds",
                    code="TOO_MANY_REQUESTS",
                )

    def _record_link_failure(self, caller: str, legacy_user: str) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        caller_key = caller.strip().lower()
        legacy_key = legacy_user.strip().lower()
        with self._link_rate_lock:
            legacy_hits = [ts for ts in self._link_failures_by_legacy.get(legacy_key, ()) if ts >= cutoff]
            legacy_hits.append(now)
            self._link_failures_by_legacy[legacy_key] = legacy_hits
            if len(self._link_failures_by_legacy) > 2048:
                self._link_failures_by_legacy = {
                    k: [t for t in v if t >= cutoff]
                    for k, v in self._link_failures_by_legacy.items()
                    if any(t >= cutoff for t in v)
                }

            caller_hits = [ts for ts in self._link_failures_by_caller.get(caller_key, ()) if ts >= cutoff]
            caller_hits.append(now)
            self._link_failures_by_caller[caller_key] = caller_hits
            if len(self._link_failures_by_caller) > 2048:
                self._link_failures_by_caller = {
                    k: [t for t in v if t >= cutoff]
                    for k, v in self._link_failures_by_caller.items()
                    if any(t >= cutoff for t in v)
                }

    def _clear_link_failures(self, caller: str, legacy_user: str) -> None:
        legacy_key = legacy_user.strip().lower()
        with self._link_rate_lock:
            self._link_failures_by_legacy.pop(legacy_key, None)

    def register_routes(self, router: Any, ctx: Any) -> None:
        def get_my_bindings(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            hub_store = _require_hub_store(ctx)
            username = str(getattr(user, "user_id", "") or "").strip()
            if not username:
                raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")

            query = req.get("query") or {}
            has_node, raw_node_id = _extract_field(query, "nodeId", "node_id")
            node_filter: str | None = None
            if has_node and str(raw_node_id or "").strip():
                try:
                    node_filter = validate_node_id(raw_node_id)
                except AccountBindingError as exc:
                    raise RouteError(exc.status, str(exc), code=exc.code) from exc

            all_user_bindings = hub_store.list_user_node_bindings(username=username)
            visible_bindings = (
                [b for b in all_user_bindings if b["node_id"] == node_filter]
                if node_filter is not None
                else all_user_bindings
            )
            legacy_link = hub_store.get_legacy_account_link(username)
            caller_is_admin = getattr(user, "role", None) == "admin"
            payload: dict[str, Any] = {
                "ok": True,
                "username": username,
                "role": getattr(user, "role", "viewer"),
                "authStrategy": getattr(user, "strategy", "none"),
                "defaultServerUsername": username,
                "linkedLegacyUser": legacy_link["legacy_username"] if legacy_link else None,
                "legacyLink": _serialize_legacy_link(legacy_link),
                "bindings": [_serialize_binding(b, binding_is_admin=caller_is_admin) for b in visible_bindings],
                "nodeUsernames": _node_username_map(visible_bindings),
            }
            if node_filter is not None:
                payload["nodeId"] = node_filter
                payload["resolvedServerUsername"] = hub_store.resolve_node_username(username, node_filter)
            return payload

        def list_all_bindings(req: dict[str, Any]) -> dict[str, Any]:
            actor = _require_admin(req)
            actor_user = str(getattr(actor, "user_id", "") or "").strip()
            hub_store = _require_hub_store(ctx)
            query = req.get("query") or {}

            user_filter: str | None = None
            raw_username = query.get("username")
            if raw_username is not None and str(raw_username).strip():
                try:
                    user_filter = validate_hub_username(raw_username, label="username")
                except AccountBindingError as exc:
                    raise RouteError(exc.status, str(exc), code=exc.code) from exc

            node_filter: str | None = None
            has_node, raw_node = _extract_field(query, "nodeId", "node_id")
            if has_node and str(raw_node or "").strip():
                try:
                    node_filter = validate_node_id(raw_node)
                except AccountBindingError as exc:
                    raise RouteError(exc.status, str(exc), code=exc.code) from exc

            rows = hub_store.list_user_node_bindings(username=user_filter, node_id=node_filter)
            legacy_links = hub_store.list_legacy_account_links()
            if user_filter is not None:
                legacy_links = {k: v for k, v in legacy_links.items() if k == user_filter}

            by_user: dict[str, dict[str, Any]] = {}
            for item in rows:
                uname = item["username"]
                entry = by_user.setdefault(
                    uname,
                    {
                        "username": uname,
                        "linkedLegacyUser": (legacy_links.get(uname) or {}).get("legacy_username")
                        or item.get("linked_legacy_user"),
                        "nodeUsernames": {},
                        "bindings": [],
                    },
                )
                entry["nodeUsernames"][item["node_id"]] = item["server_username"]
                entry["bindings"].append(
                    _serialize_binding(item, binding_is_admin=bool(actor_user and uname == actor_user))
                )

            if node_filter is None:
                for uname, link in legacy_links.items():
                    if uname not in by_user:
                        by_user[uname] = {
                            "username": uname,
                            "linkedLegacyUser": link["legacy_username"],
                            "nodeUsernames": {},
                            "bindings": [],
                        }

            serialized = [
                _serialize_binding(r, binding_is_admin=bool(actor_user and r["username"] == actor_user))
                for r in rows
            ]
            return {
                "ok": True,
                "bindings": serialized,
                "byUser": dict(sorted(by_user.items())),
                "legacyLinks": {
                    uname: _serialize_legacy_link(link)
                    for uname, link in sorted(legacy_links.items())
                },
                "total": len(serialized),
            }

        def upsert_binding(req: dict[str, Any]) -> dict[str, Any]:
            actor = _require_admin(req)
            hub_store = _require_hub_store(ctx)
            body = req.get("body")
            if not isinstance(body, Mapping):
                raise RouteError(400, "Request body must be a JSON object", code="INVALID_BODY")

            has_user, raw_username = _extract_field(body, "username")
            has_node, raw_node_id = _extract_field(body, "nodeId", "node_id")
            has_server, raw_server_user = _extract_field(body, "serverUsername", "server_username")
            has_uid, raw_uid = _extract_field(body, "uid")
            has_provider, raw_provider = _extract_field(body, "authProvider", "auth_provider")
            has_legacy, raw_legacy = _extract_field(body, "linkedLegacyUser", "linked_legacy_user")

            if not has_user or raw_username is None:
                raise RouteError(400, "username is required", code="INVALID_USERNAME")
            if not has_node or raw_node_id is None:
                raise RouteError(400, "nodeId is required", code="INVALID_NODE_ID")
            if not has_server or raw_server_user is None:
                raise RouteError(400, "serverUsername is required", code="INVALID_SERVER_USERNAME")

            uid_val = _parse_optional_uid(raw_uid) if has_uid else None
            provider_val = "forward-auth"
            if has_provider and raw_provider is not None and str(raw_provider).strip():
                try:
                    provider_val = validate_auth_provider(raw_provider)
                except AccountBindingError as exc:
                    raise RouteError(exc.status, str(exc), code=exc.code) from exc

            legacy_val: str | None = None
            if has_legacy and raw_legacy is not None:
                if not isinstance(raw_legacy, str):
                    raise RouteError(400, "linkedLegacyUser must be a string", code="INVALID_LEGACY_USER")
                if raw_legacy.strip():
                    legacy_val = raw_legacy.strip()

            try:
                clean_user = validate_hub_username(raw_username, label="username")
                clean_node = validate_node_id(raw_node_id)
                clean_server = validate_posix_username(
                    raw_server_user,
                    label="serverUsername",
                    forbid_system=True,
                )
                actor_user = str(getattr(actor, "user_id", "") or "").strip()
                current_os_user = resolve_local_os_user()
                if current_os_user and clean_server == current_os_user and clean_user != actor_user:
                    raise RouteError(
                        403,
                        f"Refusing to bind non-self user '{clean_user}' to Hub service OS user '{current_os_user}'",
                        code="PRIVILEGED_ACCOUNT_FORBIDDEN",
                    )
                if uid_val is not None and pwd is not None and current_os_user and clean_user != actor_user:
                    try:
                        hub_pw = pwd.getpwnam(current_os_user)
                        if int(hub_pw.pw_uid) == int(uid_val):
                            raise RouteError(
                                403,
                                f"Refusing to bind non-self user '{clean_user}' to Hub service UID {uid_val}",
                                code="PRIVILEGED_ACCOUNT_FORBIDDEN",
                            )
                    except KeyError:
                        pass
                saved = hub_store.upsert_user_node_binding(
                    clean_user,
                    clean_node,
                    clean_server,
                    uid=uid_val,
                    auth_provider=provider_val,
                    linked_legacy_user=legacy_val,
                )
            except AccountBindingError as exc:
                raise RouteError(exc.status, str(exc), code=exc.code) from exc

            hub_store.record_audit(
                actor=str(getattr(actor, "user_id", "admin")),
                role=str(getattr(actor, "role", "admin")),
                action="auth.upsert_binding",
                target_node=saved["node_id"],
                detail={
                    "username": saved["username"],
                    "nodeId": saved["node_id"],
                    "serverUsername": saved["server_username"],
                    "uid": saved["uid"],
                    "authProvider": saved["auth_provider"],
                    "linkedLegacyUser": saved["linked_legacy_user"],
                },
            )
            actor_user = str(getattr(actor, "user_id", "") or "").strip()
            return {
                "ok": True,
                "binding": _serialize_binding(
                    saved,
                    binding_is_admin=bool(actor_user and saved["username"] == actor_user),
                ),
                "resolvedServerUsername": hub_store.resolve_node_username(
                    saved["username"], saved["node_id"]
                ),
            }

        def delete_binding(req: dict[str, Any]) -> dict[str, Any]:
            actor = _require_admin(req)
            hub_store = _require_hub_store(ctx)
            body = req.get("body") if isinstance(req.get("body"), Mapping) else {}
            query = req.get("query") if isinstance(req.get("query"), Mapping) else {}

            has_user, raw_username = _extract_field(body, "username")
            if not has_user:
                has_user, raw_username = _extract_field(query, "username")

            has_node, raw_node_id = _extract_field(body, "nodeId", "node_id")
            if not has_node:
                has_node, raw_node_id = _extract_field(query, "nodeId", "node_id")

            has_server, raw_server_user = _extract_field(body, "serverUsername", "server_username")
            if not has_server:
                has_server, raw_server_user = _extract_field(query, "serverUsername", "server_username")

            if not has_user or raw_username is None:
                raise RouteError(400, "username is required", code="INVALID_USERNAME")
            if not has_node or raw_node_id is None:
                raise RouteError(400, "nodeId is required", code="INVALID_NODE_ID")

            try:
                clean_user = validate_hub_username(raw_username, label="username")
                clean_node = validate_node_id(raw_node_id)
                clean_server: str | None = None
                if has_server and raw_server_user is not None and str(raw_server_user).strip():
                    clean_server = validate_posix_username(
                        raw_server_user,
                        label="serverUsername",
                        forbid_system=False,
                    )
            except AccountBindingError as exc:
                raise RouteError(exc.status, str(exc), code=exc.code) from exc

            deleted = hub_store.delete_user_node_binding(
                clean_user,
                clean_node,
                server_username=clean_server,
            )
            if not deleted:
                raise RouteError(
                    404,
                    f"Binding not found for ({clean_user}, {clean_node})",
                    code="BINDING_NOT_FOUND",
                )

            hub_store.record_audit(
                actor=str(getattr(actor, "user_id", "admin")),
                role=str(getattr(actor, "role", "admin")),
                action="auth.delete_binding",
                target_node=clean_node,
                detail={
                    "username": clean_user,
                    "nodeId": clean_node,
                    "serverUsername": clean_server,
                },
            )
            out: dict[str, Any] = {
                "ok": True,
                "deleted": True,
                "username": clean_user,
                "nodeId": clean_node,
            }
            if clean_server is not None:
                out["serverUsername"] = clean_server
            return out

        def link_legacy(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            strategy = str(getattr(user, "strategy", "none") or "none").strip().lower()
            if strategy == "api-key":
                raise RouteError(
                    403,
                    "API keys cannot be used to link legacy accounts",
                    code="FORBIDDEN",
                )
            if strategy == "none" or not getattr(user, "authenticated", False):
                raise RouteError(
                    400,
                    "Legacy account linking requires an authenticated external identity (e.g. forward-auth)",
                    code="AUTH_STRATEGY_UNSUPPORTED",
                )
            auth_username = str(getattr(user, "user_id", "") or "").strip()
            if not auth_username:
                raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")

            body = req.get("body")
            if not isinstance(body, Mapping):
                raise RouteError(400, "Request body must be a JSON object", code="INVALID_BODY")

            has_legacy, raw_legacy = _extract_field(body, "legacyUsername", "legacy_username")
            raw_password = body.get("password")
            if not has_legacy or raw_legacy is None:
                raise RouteError(400, "legacyUsername is required", code="INVALID_LEGACY_USER")
            if not isinstance(raw_password, str) or not raw_password:
                raise RouteError(400, "password is required", code="INVALID_CREDENTIALS")

            hub_store = _require_hub_store(ctx)
            is_admin = getattr(user, "role", None) == "admin"
            self._check_link_rate_limit(auth_username, str(raw_legacy))
            if not self._link_sem.acquire(timeout=2.0):
                raise RouteError(503, "Too many concurrent legacy link verifications; retry shortly", code="SERVICE_UNAVAILABLE")
            try:
                result = hub_store.link_legacy_account(
                    auth_username,
                    raw_legacy,
                    raw_password,
                    auth_provider=strategy,
                    allow_privileged=is_admin,
                    extra_privileged_usernames=_extra_privileged_usernames(ctx),
                )
            except AccountBindingError as exc:
                if exc.status in (401, 403):
                    self._record_link_failure(auth_username, str(raw_legacy))
                raise RouteError(exc.status, str(exc), code=exc.code) from exc
            finally:
                self._link_sem.release()
            self._clear_link_failures(auth_username, str(raw_legacy))

            hub_store.record_audit(
                actor=auth_username,
                role=str(getattr(user, "role", "viewer")),
                action="auth.link_legacy",
                detail={
                    "username": result["username"],
                    "authProvider": result["auth_provider"],
                    "linkedLegacyUser": result["linked_legacy_user"],
                    "adoptedBindings": result["adopted_bindings"],
                },
            )
            return {
                "ok": True,
                "username": result["username"],
                "authProvider": result["auth_provider"],
                "linkedLegacyUser": result["linked_legacy_user"],
                "linkedAt": result["linked_at"],
                "legacyRole": result["legacy_role"],
                "legacyServerUsername": result["legacy_server_username"],
                "adoptedBindings": result["adopted_bindings"],
                "bindings": [_serialize_binding(b, binding_is_admin=is_admin) for b in result["bindings"]],
                "nodeUsernames": _node_username_map(result["bindings"]),
            }

        def list_api_keys(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            auth_subject = str(getattr(user, "user_id", None) or getattr(user, "id", "") or "").strip()
            if not auth_subject:
                raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
            hub_store = _require_hub_store(ctx)
            query = req.get("query") or {}
            raw_all = str(query.get("all") or "").strip().lower()
            want_all = raw_all in ("1", "true", "yes", "on")
            active_provider = (
                ctx.host.get_auth_snapshot()[0]
                if hasattr(ctx.host, "get_auth_snapshot")
                else str(getattr(ctx.host, "active_auth_id", "") or "").strip().lower()
            ) or None
            if want_all:
                if getattr(user, "role", None) != "admin":
                    raise RouteError(403, "Admin role required", code="FORBIDDEN")
                keys = hub_store.list_api_keys(auth_subject=None, auth_provider=active_provider)
            else:
                keys = hub_store.list_api_keys(auth_subject=auth_subject, auth_provider=active_provider)
            return {"ok": True, "apiKeys": keys}

        def create_api_key(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            auth_subject = str(getattr(user, "user_id", None) or getattr(user, "id", "") or "").strip()
            if not auth_subject:
                raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
            auth_provider = str(getattr(user, "strategy", "none") or "none").strip().lower()
            if auth_provider == "api-key":
                raise RouteError(403, "API keys cannot mint new API keys", code="FORBIDDEN")
            if auth_provider == "none" or not getattr(user, "authenticated", False):
                raise RouteError(
                    400,
                    "API keys require forward-auth or an authenticated session",
                    code="AUTH_REQUIRED_FOR_API_KEY",
                )
            body = req.get("body")
            if not isinstance(body, Mapping):
                raise RouteError(400, "Request body must be a JSON object", code="INVALID_BODY")
            raw_name = body.get("name")
            try:
                name = validate_api_key_name(raw_name)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_NAME") from exc
            has_expires, raw_expires = _extract_field(body, "expiresInDays", "expires_in_days")
            expires_in_days: int | None = None
            if has_expires and raw_expires is not None:
                if type(raw_expires) is not int or raw_expires < 1 or raw_expires > 365:
                    raise RouteError(
                        400,
                        "expiresInDays must be an integer between 1 and 365",
                        code="INVALID_EXPIRES",
                    )
                expires_in_days = raw_expires
            raw_role = str(getattr(user, "role", "viewer") or "viewer").strip().lower()
            role = raw_role if raw_role in ("viewer", "writer", "admin") else "viewer"
            hub_store = _require_hub_store(ctx)
            try:
                created = hub_store.create_api_key(
                    auth_subject=auth_subject,
                    auth_provider=auth_provider,
                    name=name,
                    role=role,
                    expires_in_days=expires_in_days,
                    audit_actor=auth_subject,
                )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_API_KEY") from exc
            return {"ok": True, "apiKey": created}

        def revoke_api_key(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            strategy = str(getattr(user, "strategy", "none") or "none").strip().lower()
            if strategy == "api-key":
                raise RouteError(403, "API keys cannot revoke API keys", code="FORBIDDEN")
            auth_subject = str(getattr(user, "user_id", None) or getattr(user, "id", "") or "").strip()
            if not auth_subject:
                raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
            key_id = str((req.get("params") or {}).get("key_id") or "").strip()
            if not key_id:
                raise RouteError(400, "key_id is required", code="INVALID_KEY_ID")
            is_admin = getattr(user, "role", None) == "admin"
            active_provider = (
                ctx.host.get_auth_snapshot()[0]
                if hasattr(ctx.host, "get_auth_snapshot")
                else str(getattr(ctx.host, "active_auth_id", "") or "").strip().lower()
            ) or None
            hub_store = _require_hub_store(ctx)
            revoked = hub_store.revoke_api_key(
                key_id,
                auth_subject=auth_subject,
                is_admin=is_admin,
                auth_provider=active_provider,
                audit_actor=auth_subject,
                audit_role=str(getattr(user, "role", "viewer") or "viewer"),
            )
            if not revoked:
                raise RouteError(404, "API key not found or not authorized", code="NOT_FOUND")
            return {"ok": True, "revoked": True}

        def probe_node_uid(req: dict[str, Any]) -> dict[str, Any]:
            actor = _require_admin(req)
            actor_user = str(getattr(actor, "user_id", "") or "").strip()
            body = req.get("body")
            if not isinstance(body, Mapping):
                raise RouteError(400, "Request body must be a JSON object", code="INVALID_BODY")
            has_node, raw_node_id = _extract_field(body, "nodeId", "node_id")
            has_server, raw_server_user = _extract_field(body, "serverUsername", "server_username")
            has_user, raw_username = _extract_field(body, "username")
            if not has_node or raw_node_id is None:
                raise RouteError(400, "nodeId is required", code="INVALID_NODE_ID")
            if not has_server or raw_server_user is None:
                raise RouteError(400, "serverUsername is required", code="INVALID_SERVER_USERNAME")
            clean_binding_user: str | None = None
            try:
                clean_node = validate_node_id(raw_node_id)
                clean_server = validate_posix_username(
                    raw_server_user,
                    label="serverUsername",
                    forbid_system=True,
                )
                if has_user and raw_username is not None and str(raw_username).strip():
                    clean_binding_user = validate_hub_username(raw_username, label="username")
            except AccountBindingError as exc:
                raise RouteError(exc.status, str(exc), code=exc.code) from exc

            if clean_node == "*":
                raise RouteError(400, "Specify a concrete nodeId to probe UID", code="INVALID_NODE_ID")

            store = getattr(ctx, "store", None)
            node_rec = None
            if store is not None:
                if hasattr(store, "get_node"):
                    node_rec = store.get_node(clean_node)
                if node_rec is None and hasattr(store, "build_snapshot"):
                    snap = store.build_snapshot() or {}
                    for n in snap.get("nodes") or []:
                        if isinstance(n, Mapping) and str(n.get("id") or "") == clean_node:
                            node_rec = n
                            break

            if node_rec is None:
                raise RouteError(404, f"Node '{clean_node}' not found", code="NODE_NOT_FOUND")

            provider = str(node_rec.get("provider") or "").strip().lower()
            ssh_cfg = node_rec.get("ssh") if isinstance(node_rec.get("ssh"), Mapping) else None
            is_local = bool(node_rec.get("local")) or (ssh_cfg and bool(ssh_cfg.get("local")))
            is_mock = provider == "mock"

            uid_val: int | None = None
            source = "ssh"
            if is_mock:
                source = "mock"
                uid_val = 2000 + (sum(ord(ch) for ch in clean_server) % 500)
            elif is_local:
                source = "local"
                try:
                    proc = subprocess.run(
                        ["id", "-u", clean_server],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                        shell=False,
                    )
                except Exception as exc:
                    raise RouteError(503, f"Local UID probe failed: {exc}", code="PROBE_FAILED") from exc
                if proc.returncode != 0:
                    raise RouteError(
                        404,
                        f"Linux user '{clean_server}' not found on local node '{clean_node}'",
                        code="NODE_USER_NOT_FOUND",
                    )
                raw_uid_str = (proc.stdout or "").strip()
                if not _ASCII_DIGITS_RE.fullmatch(raw_uid_str):
                    raise RouteError(502, f"Unexpected id -u output: {proc.stdout!r}", code="PROBE_FAILED")
                uid_val = int(raw_uid_str)
            elif ssh_cfg and getattr(ctx, "ssh_runner", None) is not None:
                try:
                    res = ctx.ssh_runner.exec(ssh_cfg, f"id -u {shlex.quote(clean_server)}", timeout_s=10.0)
                except Exception as exc:
                    raise RouteError(503, f"SSH UID probe failed on '{clean_node}': {exc}", code="PROBE_FAILED") from exc
                if isinstance(res, Mapping):
                    raw_rc = res.get("returncode")
                    if raw_rc is None:
                        raw_rc = res.get("exit_code")
                    if raw_rc is None:
                        exit_code = 0 if res.get("ok") else 1
                    else:
                        exit_code = int(raw_rc)
                    raw_stdout = str(res.get("stdout") or "")
                    raw_stderr = str(res.get("stderr") or "")
                else:
                    exit_code = int(getattr(res, "exit_code", getattr(res, "returncode", 1)))
                    raw_stdout = str(getattr(res, "stdout", "") or "")
                    raw_stderr = str(getattr(res, "stderr", "") or "")
                if exit_code != 0:
                    err_msg = (raw_stderr or raw_stdout).strip()
                    if "no such user" in err_msg.lower() or exit_code == 1:
                        raise RouteError(
                            404,
                            f"Linux user '{clean_server}' not found on node '{clean_node}'",
                            code="NODE_USER_NOT_FOUND",
                        )
                    raise RouteError(503, f"SSH UID probe error on '{clean_node}': {err_msg}", code="PROBE_FAILED")
                lines_out = raw_stdout.strip().splitlines()
                raw_uid_str = lines_out[-1].strip() if lines_out else ""
                if not _ASCII_DIGITS_RE.fullmatch(raw_uid_str):
                    raise RouteError(502, "Unexpected id -u output from remote node", code="PROBE_FAILED")
                uid_val = int(raw_uid_str)
            else:
                raise RouteError(
                    400,
                    f"Node '{clean_node}' has no SSH or local execution configured for UID probe",
                    code="NODE_UNREACHABLE",
                )

            try:
                uid_val = validate_non_system_uid(uid_val, allow_string=False)
            except AccountBindingError as exc:
                raise RouteError(
                    400,
                    f"Refused invalid or system UID ({uid_val}): {exc}",
                    code="INVALID_UID",
                ) from exc

            return {
                "ok": True,
                "nodeId": clean_node,
                "serverUsername": clean_server,
                "uid": uid_val,
                "source": source,
                **_inspect_hub_uid(
                    uid_val,
                    clean_server,
                    binding_username=clean_binding_user,
                    binding_is_admin=bool(actor_user and clean_binding_user == actor_user),
                ),
            }

        router.get("/api/plugins/auth/bindings/me", get_my_bindings)
        router.get("/api/plugins/auth/bindings", list_all_bindings)
        router.put("/api/plugins/auth/bindings", upsert_binding)
        router.delete("/api/plugins/auth/bindings", delete_binding)
        router.post("/api/plugins/auth/bindings/probe-uid", probe_node_uid)
        router.post("/api/plugins/auth/link-legacy", link_legacy)
        router.get("/api/plugins/account-bindings/api-keys", list_api_keys)
        router.post("/api/plugins/account-bindings/api-keys", create_api_key)
        router.delete("/api/plugins/account-bindings/api-keys/:key_id", revoke_api_key)
