"""Client: thin wrappers around the standalone rexp_client package."""

import sys
from pathlib import Path

try:
    import rexp_client  # noqa: F401
except ImportError:
    _client_root = Path(__file__).resolve().parents[2] / "client"
    if _client_root.exists():
        sys.path.insert(0, str(_client_root))
    import rexp_client  # noqa: F401
