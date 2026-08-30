"""Thin wrapper: client config lives in the standalone rexp_client package."""

from rexp_client.config import (  # noqa: F401
    CLIENT_CONFIG,
    DEFAULT_SERVER_URL,
    load_client_config,
    save_client_config,
    server_url,
    set_server_host,
    set_server_port,
    set_server_url,
)
