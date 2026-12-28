"""Shared caller identity, node alias resolution, and ownership helpers for Hub modules."""
from __future__ import annotations

from typing import Any, Collection, Mapping

from rexp.hub.kernel.host import RouteError


def caller_identity(caller: Any) -> tuple[str, str, bool]:
    """Return `(caller_id, strategy, is_admin)` for a request `AuthContext`."""
    if caller is None:
        return "", "none", False
    strategy = str(getattr(caller, "strategy", "none") or "none").strip().lower()
    caller_id = str(getattr(caller, "user_id", "") or "").strip()
    is_admin = bool(strategy == "none" or getattr(caller, "role", None) == "admin")
    return caller_id, strategy, is_admin


def is_auth_enforced_non_admin(caller: Any) -> bool:
    """Return True when auth is active (`strategy != 'none'`) and caller is NOT an admin."""
    if caller is None:
        return False
    _, strategy, is_admin = caller_identity(caller)
    return strategy != "none" and not is_admin


def resolve_node_aliases(ctx: Any, node_name: str | None) -> set[str]:
    """Resolve `node_name` across both Hub node `id` and `slurmNode` aliases from `ctx.store`."""
    clean = str(node_name or "").strip()
    if not clean:
        return set()
    aliases: set[str] = {clean}
    store = getattr(ctx, "store", None)
    if store is None:
        return aliases

    get_node = getattr(store, "get_node", None)
    if callable(get_node):
        try:
            sn = get_node(clean)
        except Exception:
            sn = None
        if isinstance(sn, Mapping):
            for key in ("id", "slurmNode"):
                val = str(sn.get(key) or "").strip()
                if val:
                    aliases.add(val)

    list_nodes = getattr(store, "list_nodes", None)
    if callable(list_nodes):
        try:
            nodes = list_nodes() or ()
        except Exception:
            nodes = ()
        for item in nodes:
            if not isinstance(item, Mapping):
                continue
            nid = str(item.get("id") or "").strip()
            sname = str(item.get("slurmNode") or "").strip()
            if clean == nid or (sname and clean == sname):
                if nid:
                    aliases.add(nid)
                if sname:
                    aliases.add(sname)
    return aliases


def list_caller_node_bindings(ctx: Any, username: str) -> list[dict[str, Any]]:
    """List `user_node_bindings` rows for `username` via `ctx.get_hub_store()`, returning `[]` if unavailable."""
    clean_user = str(username or "").strip()
    if not clean_user:
        return []
    get_hub_store = getattr(ctx, "get_hub_store", None)
    if not callable(get_hub_store):
        return []
    hub_store = get_hub_store()
    if hub_store is None or not hasattr(hub_store, "list_user_node_bindings"):
        return []
    try:
        rows = hub_store.list_user_node_bindings(username=clean_user) or []
    except Exception:
        return []
    return [dict(r) for r in rows if isinstance(r, Mapping)]


def resolve_bound_server_usernames(
    ctx: Any,
    caller_id: str,
    *,
    node_name: str | None = None,
) -> list[str]:
    """Return matching bound POSIX `server_username` entries for `caller_id` (node/alias matches before `*`)."""
    bindings = list_caller_node_bindings(ctx, caller_id)
    if not bindings:
        return []
    node_aliases = resolve_node_aliases(ctx, node_name) if node_name else set()
    exact_matches: list[str] = []
    wildcard_matches: list[str] = []
    for row in bindings:
        b_node = str(row.get("node_id") or "").strip()
        b_srv = str(row.get("server_username") or "").strip()
        if not b_srv:
            continue
        if not node_aliases:
            if b_srv not in exact_matches:
                exact_matches.append(b_srv)
        elif b_node in node_aliases:
            if b_srv not in exact_matches:
                exact_matches.append(b_srv)
        elif b_node == "*":
            if b_srv not in wildcard_matches:
                wildcard_matches.append(b_srv)
    out = list(exact_matches)
    for srv in wildcard_matches:
        if srv not in out:
            out.append(srv)
    return out


def resolve_preferred_bound_username(
    ctx: Any,
    caller_id: str,
    *,
    node_name: str | None = None,
) -> str | None:
    """Return the preferred bound POSIX username for `(caller_id, node_name)` or `None` if unbound."""
    matches = resolve_bound_server_usernames(ctx, caller_id, node_name=node_name)
    return matches[0] if matches else None


def allowed_owner_usernames(
    ctx: Any,
    caller_id: str,
    *,
    node_name: str | None = None,
    include_caller_id: bool = True,
) -> set[str]:
    """Return the set of owner usernames permitted to match `caller_id` on `node_name`."""
    clean_id = str(caller_id or "").strip()
    allowed: set[str] = set()
    if include_caller_id and clean_id:
        allowed.add(clean_id)
    if clean_id:
        allowed.update(resolve_bound_server_usernames(ctx, clean_id, node_name=node_name))
    return allowed


def require_owner_or_admin(
    *,
    caller: Any,
    owner_id: str | None,
    resource_desc: str,
    allowed_owners: Collection[str] | None = None,
) -> None:
    """Raise `RouteError(401/403)` unless `caller` is admin (or auth=none) or matches `owner_id`."""
    if caller is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    caller_id, strategy, is_admin = caller_identity(caller)
    if is_admin:
        return
    if strategy != "none" and not caller_id:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    clean_owner = str(owner_id or "").strip()
    permitted = set(allowed_owners) if allowed_owners is not None else ({caller_id} if caller_id else set())
    if not clean_owner or clean_owner not in permitted:
        raise RouteError(
            403,
            f"Only an admin or the owner of {resource_desc} can perform this action",
            code="FORBIDDEN",
        )
