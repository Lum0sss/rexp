"""Client configuration: which server to talk to.

Stored outside PLATFORM_ROOT at ~/.rexp/client.yaml so a remote controller
(e.g. a MacBook) can carry its own client config.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

CLIENT_CONFIG = Path(
    os.environ.get("REXP_CLIENT_CONFIG", Path.home() / ".rexp" / "client.yaml")
)
DEFAULT_SERVER_URL = "http://127.0.0.1:8765"


def load_client_config() -> dict:
    try:
        if CLIENT_CONFIG.exists():
            import yaml

            data = yaml.safe_load(CLIENT_CONFIG.read_text(encoding="utf-8")) or {}
            url = data.get("server_url")
            if url:
                return {"server_url": str(url)}
    except Exception:
        pass
    return {"server_url": DEFAULT_SERVER_URL}


def save_client_config(cfg: dict) -> None:
    import yaml

    CLIENT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CLIENT_CONFIG.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def server_url() -> str:
    return load_client_config()["server_url"]


def set_server_url(url: str) -> str:
    parsed = urlparse(url if "://" in url else f"http://{url}")
    if not parsed.hostname:
        raise ValueError(f"invalid server URL: {url}")
    normalized = f"{parsed.scheme or 'http'}://{parsed.hostname}"
    if parsed.port:
        normalized += f":{parsed.port}"
    save_client_config({"server_url": normalized})
    return normalized


def set_server_host(host: str) -> str:
    parsed = urlparse(server_url())
    return set_server_url(f"{parsed.scheme}://{host}:{parsed.port or 8765}")


def set_server_port(port: int) -> str:
    if not (1 <= int(port) <= 65535):
        raise ValueError("port must be between 1 and 65535")
    parsed = urlparse(server_url())
    return set_server_url(f"{parsed.scheme}://{parsed.hostname}:{port}")
