"""Thread-safe in-memory EventBus for micro-kernel pub/sub decoupling."""
from __future__ import annotations

from collections import defaultdict
import threading
from typing import Any, Callable


class EventBus:
    """Lightweight synchronous event dispatcher with per-listener fault isolation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._listeners: dict[str, list[Callable[[Any], None]]] = defaultdict(list)

    def on(self, event: str, handler: Callable[[Any], None]) -> Callable[[], None]:
        with self._lock:
            handlers = self._listeners[event]
            if handler not in handlers:
                handlers.append(handler)
        return lambda: self.off(event, handler)

    def off(self, event: str, handler: Callable[[Any], None]) -> None:
        with self._lock:
            handlers = self._listeners.get(event)
            if handlers and handler in handlers:
                handlers.remove(handler)

    def emit(self, event: str, payload: Any = None) -> None:
        with self._lock:
            snapshot = list(self._listeners.get(event, ()))
        for handler in snapshot:
            try:
                handler(payload)
            except Exception:
                # Never allow a failing plugin subscriber to crash the event bus.
                continue

    def clear(self) -> None:
        with self._lock:
            self._listeners.clear()
