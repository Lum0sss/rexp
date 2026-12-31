"""Focused unit tests verifying PluginHost broadcasts plugin:status SSE on collector wake/standby."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.host import PluginHost
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.sse import SseHub
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore


class _FakeCollectorHandle:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class _FakeCollector:
    id = "fake-gpu"
    name = "Fake GPU Collector"
    version = "0.1.0"
    description = "Test collector"
    capabilities: dict[str, Any] = {}

    def __init__(self) -> None:
        self.handles: list[_FakeCollectorHandle] = []

    def supports(self, node: dict[str, Any]) -> bool:
        return True

    def attach(self, node: dict[str, Any], ctx: Any) -> _FakeCollectorHandle:
        h = _FakeCollectorHandle()
        self.handles.append(h)
        return h


class TestHostCollectorSseBroadcast(unittest.TestCase):
    def _make_host(self, td: str) -> tuple[EventBus, TelemetryStore, PluginHost, _FakeCollector]:
        bus = EventBus()
        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
        runner = SshRunner()
        reg = PluginRegistry(config_path=Path(td) / "nonexistent.yaml")
        reg._explicit_path = False
        reg.load()
        host = PluginHost(
            registry=reg,
            event_bus=bus,
            store=store,
            ssh_runner=runner,
            monitoring_mode="on-demand",
            standby_grace_s=60.0,
        )
        col = _FakeCollector()
        host.register_collector(col)
        host.start_all()
        return bus, store, host, col

    def test_sync_and_detach_emit_plugin_status_outside_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bus, store, host, _col = self._make_host(td)
            received: list[dict[str, Any]] = []
            reentrant_ok: list[bool] = []

            def _on_status(payload: Any) -> None:
                received.append(payload)
                # Calling get_plugin_statuses() inside the callback acquires host._lock:
                # this verifies event_bus.emit("plugin:status", ...) runs outside host._lock.
                snap = host.get_plugin_statuses()
                reentrant_ok.append(isinstance(snap.get("collectors"), list))

            bus.on("plugin:status", _on_status)
            try:
                # Starts in standby when monitoring_mode="on-demand" and 0 viewers
                initial = host.get_plugin_statuses()["collectors"]
                self.assertEqual(len(initial), 1)
                self.assertEqual(initial[0]["status"], "standby")
                self.assertEqual(len(received), 0)

                # Wake monitoring -> standby -> running must emit plugin:status
                host.set_viewer_count(1)
                self.assertEqual(len(received), 1)
                self.assertEqual(received[-1]["collectors"][0]["status"], "running")
                self.assertEqual(reentrant_ok, [True])

                # Calling _sync_all_collectors() again when already running must not emit duplicate status
                host._sync_all_collectors()
                self.assertEqual(len(received), 1)

                # Detach collectors -> running -> standby must emit plugin:status
                host._detach_all_collectors()
                self.assertEqual(len(received), 2)
                self.assertEqual(received[-1]["collectors"][0]["status"], "standby")
                self.assertEqual(reentrant_ok, [True, True])

                # Calling _detach_all_collectors() again when already standby must not emit duplicate status
                host._detach_all_collectors()
                self.assertEqual(len(received), 2)
            finally:
                host.stop_all()
                store.close()

    def test_sse_client_receives_plugins_frame_on_monitoring_wake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bus, store, host, _col = self._make_host(td)
            sse = SseHub(event_bus=bus, store=store, plugin_host=host, coalesce_ms=20, heartbeat_ms=5000)
            client = sse.subscribe()
            try:
                # Drain initial snapshot + initial plugins frames
                alive1, frame1 = client.get_frame(timeout=1.0)
                self.assertTrue(alive1 and frame1 is not None and b"event: snapshot" in frame1)
                alive2, frame2 = client.get_frame(timeout=1.0)
                self.assertTrue(alive2 and frame2 is not None and b"event: plugins" in frame2)

                # Because sse.subscribe() bumped viewer count 0 -> 1, the collector should now be running
                # either already in the initial plugins frame or in an immediately pushed plugins frame.
                saw_running = b'"status":"running"' in frame2
                if not saw_running:
                    for _ in range(5):
                        alive, frame = client.get_frame(timeout=1.0)
                        if not alive or frame is None:
                            break
                        if b"event: plugins" in frame and b'"status":"running"' in frame:
                            saw_running = True
                            break
                self.assertTrue(saw_running, "Connected SSE client must observe collector status transition to running")

                # Detach back to standby -> SSE client must receive plugins frame with standby
                host._detach_all_collectors()
                saw_standby = False
                for _ in range(5):
                    alive, frame = client.get_frame(timeout=1.0)
                    if not alive or frame is None:
                        break
                    if b"event: plugins" in frame and b'"status":"standby"' in frame:
                        saw_standby = True
                        break
                self.assertTrue(saw_standby, "Connected SSE client must observe collector status transition to standby")
            finally:
                sse.unsubscribe(client)
                sse.close()
                host.stop_all()
                store.close()


if __name__ == "__main__":
    unittest.main()
