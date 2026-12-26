"""Server-Sent Events (SSE) Hub with 1.5s coalescing, 20s heartbeats, and viewer tracking.

Features:
- Coalesces high-frequency GPU/CPU telemetry updates at 1.5s intervals
- Sends initial `snapshot` + `plugins` frames immediately on connect
- Emits `: ping\n\n` every 20s for proxy keepalive (`X-Accel-Buffering: no`)
- Feeds live viewer count directly into `PluginHost` / `OnDemandController` so 0 viewers
  automatically puts SSH collectors into standby!
"""
from __future__ import annotations

import json
import queue
import threading
from typing import Any, Iterator

from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.store import TelemetryStore

_CLOSE_SENTINEL = object()

SSE_RESPONSE_HEADERS: tuple[tuple[str, str], ...] = (
    ("Content-Type", "text/event-stream; charset=utf-8"),
    ("Cache-Control", "no-cache, no-transform"),
    ("Connection", "keep-alive"),
    ("X-Accel-Buffering", "no"),
)


def format_sse_frame(event_name: str, data: Any) -> bytes:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_name}\ndata: {payload}\n\n".encode("utf-8")


class SseClient:
    """Thread-safe outbound frame queue for one connected SSE browser/client."""

    def __init__(self, hub: "SseHub", max_queue: int = 64) -> None:
        self._hub = hub
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue)
        self._closed = False

    def push(self, frame: bytes) -> bool:
        if self._closed:
            return False
        try:
            self._queue.put_nowait(frame)
            return True
        except queue.Full:
            # Drop oldest frame to keep client caught up without blocking producer threads
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame)
                return True
            except queue.Full:
                return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put_nowait(_CLOSE_SENTINEL)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(_CLOSE_SENTINEL)
            except Exception:
                pass

    def get_frame(self, timeout: float = 0.25) -> tuple[bool, bytes | None]:
        """Wait up to `timeout` seconds for the next frame.

        Returns `(alive, frame_bytes_or_none)`:
        - `(False, None)` when the client/hub has been closed.
        - `(True, None)` on timeout with no frame pending.
        - `(True, frame)` when a frame is ready.
        """
        if self._closed:
            return False, None
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return not self._closed, None
        if item is _CLOSE_SENTINEL:
            return False, None
        return True, item

    def iter_frames(self, *, heartbeat_s: float = 20.0) -> Iterator[bytes]:
        try:
            while not self._closed:
                alive, frame = self.get_frame(timeout=heartbeat_s)
                if not alive:
                    break
                if frame is None:
                    yield b": ping\n\n"
                else:
                    yield frame
        finally:
            self._hub.unsubscribe(self)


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
    ) -> None:
        self.event_bus = event_bus
        self.store = store
        self.plugin_host = plugin_host
        self.coalesce_s = max(0.05, coalesce_ms / 1000.0)
        self.heartbeat_s = max(0.2, heartbeat_ms / 1000.0)

        self._lock = threading.RLock()
        self._viewer_lock = threading.Lock()
        self._clients: set[SseClient] = set()
        self._dirty = False
        self._flush_timer: threading.Timer | None = None
        self._closed = False

        self._unsubs = [
            event_bus.on("telemetry:gpu", lambda _: self._schedule_snapshot()),
            event_bus.on("telemetry:cpu", lambda _: self._schedule_snapshot()),
            event_bus.on("telemetry:processes", lambda _: self._schedule_snapshot()),
            event_bus.on("telemetry:channel", lambda _: self._schedule_snapshot()),
            event_bus.on("node:upsert", lambda _: self.broadcast_snapshot()),
            event_bus.on("node:remove", lambda _: self.broadcast_snapshot()),
            event_bus.on("health:update", lambda _: self.broadcast_snapshot()),
            event_bus.on("monitoring:changed", lambda _: self.broadcast_snapshot()),
            event_bus.on("slurm:update", lambda _: self.broadcast_snapshot()),
            event_bus.on("plugin:status", lambda statuses: self.broadcast("plugins", statuses)),
            event_bus.on("event:logged", lambda entry: self.broadcast("event", entry)),
        ]

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def _sync_viewer_count(self) -> None:
        """Serialize viewer count notifications using live client count to prevent race reversals."""
        if self.plugin_host is None:
            return
        with self._viewer_lock:
            with self._lock:
                if self._closed:
                    return
                live_count = len(self._clients)
            self.plugin_host.set_viewer_count(live_count)

    def subscribe(self) -> SseClient:
        client = SseClient(self)
        with self._lock:
            if self._closed:
                client.close()
                return client
            self._clients.add(client)
        try:
            self._sync_viewer_count()
            client.push(format_sse_frame("snapshot", self.store.build_snapshot()))
            if self.plugin_host is not None:
                client.push(format_sse_frame("plugins", self.plugin_host.get_plugin_statuses()))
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
