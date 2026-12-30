"""Server-Sent Events (SSE) Hub with 1.5s coalescing, 20s heartbeats, and viewer tracking.

Features:
- Coalesces high-frequency GPU/CPU/Slurm telemetry updates at 1.5s intervals
- Sends initial `snapshot` + `plugins` frames immediately on connect (before joining broadcast set)
- Emits named `event: ping\\ndata: {"ts":...}\\n\\n` every 20s for proxy keepalive (`X-Accel-Buffering: no`)
- Feeds live viewer count directly into `PluginHost` / `OnDemandController` without re-entrant deadlocks
"""
from __future__ import annotations

from collections import deque
import json
import math
import threading
import time
from typing import Any, Callable, Iterator

from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.store import TelemetryStore

SSE_RESPONSE_HEADERS: tuple[tuple[str, str], ...] = (
    ("Content-Type", "text/event-stream; charset=utf-8"),
    ("Cache-Control", "no-cache, no-transform"),
    ("Connection", "close"),
    ("X-Accel-Buffering", "no"),
)


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def format_sse_frame(event_name: str, data: Any) -> bytes:
    safe_data = _sanitize_json_value(data)
    payload = json.dumps(safe_data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return f"event: {event_name}\ndata: {payload}\n\n".encode("utf-8")


def format_sse_ping(ts_ms: int | None = None) -> bytes:
    now = int(ts_ms if ts_ms is not None else time.time() * 1000)
    return f'event: ping\ndata: {{"ts":{now}}}\n\n'.encode("utf-8")


class SseClient:
    """Thread-safe bounded outbound frame queue backed by deque(maxlen) + Condition."""

    def __init__(
        self,
        hub: "SseHub",
        max_queue: int = 64,
        *,
        on_notify: Callable[[], None] | None = None,
    ) -> None:
        self._hub = hub
        self._cond = threading.Condition()
        self._deque: deque[bytes] = deque(maxlen=max(1, int(max_queue)))
        self._closed = False
        self._on_notify = on_notify

    def _fire_notify(self) -> None:
        cb = self._on_notify
        if cb is not None:
            try:
                cb()
            except Exception:
                pass

    def push(self, frame: bytes) -> bool:
        with self._cond:
            if self._closed:
                return False
            self._deque.append(frame)
            self._cond.notify()
        self._fire_notify()
        return True

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        self._fire_notify()

    def pop_frame_nowait(self) -> tuple[bool, bytes | None]:
        """Non-blocking pop for event-loop driven async SSE bridges (0 worker threads while idle)."""
        with self._cond:
            if self._deque:
                return True, self._deque.popleft()
            if self._closed:
                return False, None
            return True, None

    def get_frame(self, timeout: float = 0.25) -> tuple[bool, bytes | None]:
        """Wait up to `timeout` seconds for the next frame.

        Returns `(alive, frame_bytes_or_none)`:
        - `(False, None)` when the client/hub has been closed.
        - `(True, None)` on timeout with no frame pending.
        - `(True, frame)` when a frame is ready.
        """
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while not self._deque and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return True, None
                self._cond.wait(timeout=remaining)
            if self._closed:
                return False, None
            if self._deque:
                return True, self._deque.popleft()
            return True, None

    def iter_frames(self, *, heartbeat_s: float = 20.0) -> Iterator[bytes]:
        try:
            while True:
                alive, frame = self.get_frame(timeout=heartbeat_s)
                if not alive:
                    break
                if frame is None:
                    yield format_sse_ping()
                else:
                    yield frame
        finally:
            self._hub.unsubscribe(self)


class SseCapacityError(RuntimeError):
    """Raised when `SseHub` reaches its configured concurrent subscriber limit."""


class SseHub:
    """Coalesced real-time SSE broadcaster coupled with OnDemandController."""

    def __init__(
        self,
        *,
        event_bus: EventBus,
        store: TelemetryStore,
        plugin_host: Any,
        coalesce_ms: int = 1500,
        heartbeat_ms: int = 20000,
        max_clients: int = 128,
    ) -> None:
        self.event_bus = event_bus
        self.store = store
        self.plugin_host = plugin_host
        self.coalesce_s = max(0.05, coalesce_ms / 1000.0)
        self.heartbeat_s = max(0.2, heartbeat_ms / 1000.0)
        self.max_clients = max(1, int(max_clients))

        self._lock = threading.RLock()
        self._clients: set[SseClient] = set()
        self._dirty = False
        self._flush_timer: threading.Timer | None = None
        self._closed = False
        self._syncing = False
        self._viewer_sync_needed = False

        self._unsubs = [
            event_bus.on("telemetry:gpu", lambda _: self._schedule_snapshot()),
            event_bus.on("telemetry:cpu", lambda _: self._schedule_snapshot()),
            event_bus.on("telemetry:processes", lambda _: self._schedule_snapshot()),
            event_bus.on("telemetry:channel", lambda _: self._schedule_snapshot()),
            event_bus.on("node:upsert", lambda _: self._schedule_snapshot()),
            event_bus.on("node:remove", lambda _: self._schedule_snapshot()),
            event_bus.on("health:update", lambda _: self._schedule_snapshot()),
            event_bus.on("monitoring:changed", lambda _: self._schedule_snapshot()),
            event_bus.on("slurm:update", lambda _: self._schedule_snapshot()),
            event_bus.on("preemption:update", lambda _: self._schedule_snapshot()),
            event_bus.on("plugin:status", lambda statuses: self.broadcast("plugins", statuses)),
            event_bus.on("event:logged", lambda entry: self.broadcast("event", entry)),
        ]

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def _sync_viewer_count(self) -> None:
        """Serialize viewer count notifications without holding locks across callbacks."""
        if self.plugin_host is None:
            return
        with self._lock:
            self._viewer_sync_needed = True
            if self._syncing:
                return
            self._syncing = True
        try:
            while True:
                with self._lock:
                    if not self._viewer_sync_needed or self._closed:
                        self._viewer_sync_needed = False
                        self._syncing = False
                        return
                    self._viewer_sync_needed = False
                    live_count = len(self._clients)
                self.plugin_host.set_viewer_count(live_count)
        except Exception:
            with self._lock:
                self._syncing = False
            raise

    def subscribe(self, *, on_notify: Callable[[], None] | None = None) -> SseClient:
        client = SseClient(self, on_notify=on_notify)
        with self._lock:
            if self._closed:
                client.close()
                return client
            if len(self._clients) >= self.max_clients:
                client.close()
                raise SseCapacityError(f"SSE subscriber limit reached ({self.max_clients})")
        # Push initial snapshot + plugins BEFORE adding to `_clients` so they are
        # guaranteed to be delivered first and never interleaved with broadcasts.
        try:
            client.push(format_sse_frame("snapshot", self.store.build_snapshot()))
            if self.plugin_host is not None:
                client.push(format_sse_frame("plugins", self.plugin_host.get_plugin_statuses()))
            with self._lock:
                if self._closed:
                    client.close()
                    return client
                if len(self._clients) >= self.max_clients:
                    client.close()
                    raise SseCapacityError(f"SSE subscriber limit reached ({self.max_clients})")
                self._clients.add(client)
            self._sync_viewer_count()
        except Exception:
            self.unsubscribe(client)
            raise
        return client

    def unsubscribe(self, client: SseClient) -> None:
        removed = False
        with self._lock:
            if client in self._clients:
                self._clients.discard(client)
                removed = True
        client.close()
        if removed:
            self._sync_viewer_count()

    def _schedule_snapshot(self) -> None:
        with self._lock:
            if self._closed or not self._clients:
                return
            self._dirty = True
            if self._flush_timer is not None:
                return
            timer = threading.Timer(self.coalesce_s, self._flush_coalesced)
            timer.daemon = True
            self._flush_timer = timer
            timer.start()

    def _flush_coalesced(self) -> None:
        with self._lock:
            self._flush_timer = None
            if not self._dirty or self._closed:
                return
            self._dirty = False
        self.broadcast_snapshot()

    def broadcast_snapshot(self) -> None:
        with self._lock:
            if not self._clients or self._closed:
                return
        self.broadcast("snapshot", self.store.build_snapshot())

    def broadcast(self, event_name: str, data: Any) -> None:
        with self._lock:
            clients = list(self._clients)
        if not clients:
            return
        frame = format_sse_frame(event_name, data)
        dropped: list[SseClient] = []
        for client in clients:
            if not client.push(frame):
                dropped.append(client)
        for client in dropped:
            self.unsubscribe(client)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._flush_timer is not None:
                self._flush_timer.cancel()
                self._flush_timer = None
            clients = list(self._clients)
            self._clients.clear()
        for unsub in self._unsubs:
            try:
                unsub()
            except Exception:
                pass
        for client in clients:
            client.close()
