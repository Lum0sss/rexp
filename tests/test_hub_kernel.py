"""Unit tests for the REXP Open Micro-Kernel (`rexp.hub.kernel`)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from rexp.hub.kernel.contracts import (
    JOB_STATES,
    SubmitJobSpec,
    assert_valid_transition,
    err_envelope,
    is_terminal_state,
    is_valid_transition,
    map_slurm_state,
    ok_envelope,
)
from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.host import OnDemandController, PluginHost
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.auth import ForwardAuthPlugin, NoneAuthPlugin


class _DummyCollector:
    id = "dummy-gpu"
    name = "Dummy Collector"
    version = "0.1.0"
    channel = "gpu"
    description = "test collector"

    def __init__(self) -> None:
        self.attached: list[str] = []
        self.detached: list[str] = []

    def supports(self, node: dict) -> bool:
        return bool(node.get("ssh"))

    def attach(self, node: dict, _ctx):
        node_id = node["id"]
        self.attached.append(node_id)

        class _Handle:
            def __init__(self, outer, nid):
                self._outer = outer
                self._nid = nid

            def stop(self):
                self._outer.detached.append(self._nid)

        return _Handle(self, node_id)


class TestHubKernel(unittest.TestCase):
    def test_envelopes_and_generic_job_fsm(self):
        ok = ok_envelope({"x": 1}, job_id="42", state="queued", next_action="poll")
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["jobId"], "42")
        self.assertEqual(ok["state"], "queued")
        self.assertEqual(ok["next"], "poll")
        self.assertEqual(ok["data"], {"x": 1})

        err = err_envelope("BAD_REQ", "invalid input", retriable=False, status=400)
        self.assertFalse(err["ok"])
        self.assertEqual(err["error"], "invalid input")
        self.assertEqual(err["errorDetail"]["code"], "BAD_REQ")

        self.assertEqual(len(JOB_STATES), 10)
        self.assertTrue(is_terminal_state("completed"))
        self.assertTrue(is_terminal_state("cancelled"))
        self.assertTrue(is_terminal_state("failed"))
        self.assertFalse(is_terminal_state("running"))

        self.assertTrue(is_valid_transition("queued", "preparing", actor="api"))
        self.assertFalse(is_valid_transition("running", "recovering", actor="api"))
        self.assertTrue(is_valid_transition("running", "recovering", actor="system"))
        with self.assertRaises(ValueError):
            assert_valid_transition("completed", "running", actor="system")

        self.assertEqual(map_slurm_state(["PENDING"]), "queued")
        self.assertEqual(map_slurm_state(["CONFIGURING"]), "preparing")
        self.assertEqual(map_slurm_state(["RUNNING"]), "running")
        self.assertEqual(map_slurm_state(["COMPLETING"]), "verifying")
        self.assertEqual(map_slurm_state(["COMPLETED"]), "completed")
        self.assertEqual(map_slurm_state(["CANCELLED"]), "cancelled")
        self.assertEqual(map_slurm_state(["OUT_OF_MEMORY"]), "failed")
        self.assertEqual(map_slurm_state(["WEIRD_UNKNOWN"]), "orphaned")

    def test_declarative_registry_override_disable_reload_and_error_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "plugins.yaml"
            cfg_path.write_text(
                "schemaVersion: 1\n"
                "monitoring:\n"
                "  mode: always\n"
                "plugins:\n"
                "  providers:\n"
                "    mock:\n"
                "      enabled: true\n"
                "    autodl:\n"
                "      enabled: false\n",
                encoding="utf-8",
            )
            reg = PluginRegistry(config_path=cfg_path)
            self.assertTrue(reg.status()["valid"])
            self.assertTrue(reg.status()["loadedFromFile"])
            self.assertTrue(reg.is_enabled("providers", "mock"))
            self.assertFalse(reg.is_enabled("providers", "autodl"))
            self.assertEqual(reg.get_manifest()["monitoring"]["mode"], "always")

            # Corrupt YAML or wrong schemaVersion must NOT crash core; records structured error & falls back cleanly
            cfg_path.write_text("schemaVersion: 99\nplugins: {}\n", encoding="utf-8")
            st = reg.reload()
            self.assertFalse(st["valid"])
            self.assertEqual(st["errors"][0]["code"], "UNSUPPORTED_SCHEMA_VERSION")
            # Default manifest stays usable
            self.assertTrue(reg.is_enabled("auth", "none"))

            cfg_path.write_text("plugins: [not: valid: yaml\n", encoding="utf-8")
            st2 = reg.reload()
            self.assertFalse(st2["valid"])
            self.assertEqual(st2["errors"][0]["code"], "MANIFEST_PARSE_ERROR")

    def test_entry_points_external_plugin_discovery_and_fault_isolation(self):
        class _ExtModule:
            id = "ext-custom"
            name = "External Custom Module"
            version = "1.0.0"
            description = "Installed via entry_points"
            plugin_kind = "module"

            def register_routes(self, router, ctx):
                router.get("/api/plugins/ext-custom/ping", lambda _r: {"pong": True})

        class _FakeEP:
            def __init__(self, name, fn):
                self.name = name
                self._fn = fn

            def load(self):
                return self._fn()

        class _FakeEPCollection:
            def select(self, group: str):
                if group != "rexp.plugins":
                    return []
                return [
                    _FakeEP("good_ext", lambda: _ExtModule()),
                    _FakeEP("broken_ext", lambda: (_ for _ in ()).throw(RuntimeError("boom"))),
                ]

        with tempfile.TemporaryDirectory() as tmp:
            reg = PluginRegistry(config_path=Path(tmp) / "missing.yaml")
            bus = EventBus()
            store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
            self.addCleanup(store.close)
            host = PluginHost(registry=reg, event_bus=bus, store=store, ssh_runner=SshRunner())
            with mock.patch("rexp.hub.kernel.registry.importlib_metadata.entry_points", return_value=_FakeEPCollection()):
                loaded = host.load_external_entry_points()
            self.assertEqual(loaded, 1)
            self.assertIn("ext-custom", host.modules)
            statuses = host.get_plugin_statuses()
            self.assertEqual(len(statuses["entryPointErrors"]), 1)
            self.assertEqual(statuses["entryPointErrors"][0]["entryPoint"], "broken_ext")

    def test_telemetry_store_history_rollup_stalled_30m_and_excluded_gpu(self):
        bus = EventBus()
        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus, stall_threshold_ms=30 * 60 * 1000)
        self.addCleanup(store.close)

        store.upsert_node(
            {
                "id": "node-a",
                "provider": "static-ssh",
                "name": "Node A",
                "zone": "zone-a",
                "features": ["bf16", "fp8"],
                "excludedGpus": [0],
                "excludedGpuReasons": {"0": "hardware_fault"},
            }
        )
        t0 = 1_700_000_000_000
        # GPU 0 is excluded; GPU 1 holds 20GB VRAM at 0% util (stalling); GPU 2 is idle
        gpus = [
            {"index": 0, "uuid": "G0", "name": "V100", "util": 0, "memUsedMiB": 0, "memTotalMiB": 16384, "powerW": 30, "powerLimitW": 300, "tempC": 40},
            {"index": 1, "uuid": "G1", "name": "RTX 4080 SUPER", "util": 0, "memUsedMiB": 20000, "memTotalMiB": 32760, "powerW": 45, "powerLimitW": 320, "tempC": 46},
            {"index": 2, "uuid": "G2", "name": "RTX 4080 SUPER", "util": 0, "memUsedMiB": 20, "memTotalMiB": 32760, "powerW": 18, "powerLimitW": 320, "tempC": 34},
        ]
        store.update_gpus("node-a", gpus, now_ms=t0)
        store.update_cpu("node-a", {"usedCores": 4.0, "cores": 32, "memUsedBytes": 16 * 1024**3, "memTotalBytes": 64 * 1024**3, "load1": "4.0", "isContainer": False}, now_ms=t0 + 200)

        # At t0, GPU 1 is not yet past 30min threshold
        snap0 = store.build_snapshot(now_ms=t0)
        self.assertEqual(snap0["summary"]["totalGpus"], 2)       # GPU 0 excluded!
        self.assertEqual(snap0["summary"]["excludedGpus"], 1)
        self.assertEqual(snap0["summary"]["idleGpus"], 1)        # GPU 2 idle
        self.assertEqual(snap0["summary"]["stalledGpus"], 0)
        self.assertEqual(snap0["summary"]["totalVramMiB"], 65520)

        # 31 minutes later, still 0% util & 20GB VRAM -> marked stalled!
        t1 = t0 + 31 * 60 * 1000
        store.update_gpus("node-a", gpus, now_ms=t1)
        snap1 = store.build_snapshot(now_ms=t1)
        gpu1 = next(g for g in snap1["nodes"][0]["gpus"] if g["index"] == 1)
        gpu0 = next(g for g in snap1["nodes"][0]["gpus"] if g["index"] == 0)
        self.assertTrue(gpu0["excluded"])
        self.assertEqual(gpu0["excludedReason"], "hardware_fault")
        self.assertTrue(gpu1["stalled"])
        self.assertEqual(gpu1["stalledSince"], t0)
        self.assertEqual(snap1["summary"]["stalledGpus"], 1)

        # 1m rollup persists cleanly to SQLite
        written = store.persist_rollup(now_ms=t1)
        self.assertEqual(written, 1)
        hist_2s = store.get_recent_history("node-a", limit=10)
        self.assertEqual(len(hist_2s), 2)

    def test_on_demand_controller_zero_viewers_standby_and_collector_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = PluginRegistry(config_path=Path(tmp) / "missing.yaml")
            bus = EventBus()
            store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
            self.addCleanup(store.close)
            runner = SshRunner()
            host = PluginHost(
                registry=reg,
                event_bus=bus,
                store=store,
                ssh_runner=runner,
                monitoring_mode="on-demand",
                standby_grace_s=0.1,
            )
            self.addCleanup(host.stop_all)

            collector = _DummyCollector()
            host.register_collector(collector, enabled=True)
            host.start_all()
            host.upsert_node_and_sync(
                {"id": "n1", "provider": "static-ssh", "ssh": {"local": True}, "os": "linux"}
            )

            # 0 viewers -> standby -> 0 collectors attached, 0 SSH subprocesses
            self.assertFalse(host.get_monitoring_state()["active"])
            self.assertEqual(collector.attached, [])
            self.assertEqual(runner.active_process_count, 0)

            # 1 viewer joins -> immediately wakes collectors
            host.set_viewer_count(1)
            self.assertTrue(host.get_monitoring_state()["active"])
            self.assertEqual(collector.attached, ["n1"])

            # Viewer leaves -> after grace period -> detaches collectors and enters standby
            host.set_viewer_count(0)
            time.sleep(0.25)
            self.assertFalse(host.get_monitoring_state()["active"])
            self.assertEqual(collector.detached, ["n1"])
            self.assertEqual(runner.active_process_count, 0)

    def test_auth_plugins_none_and_forward_auth_trust_switch(self):
        none_auth = NoneAuthPlugin()
        ctx = none_auth.authenticate({})
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx.role, "admin")
        self.assertEqual(ctx.strategy, "none")

        # Untrusted proxy headers -> must reject!
        fa_untrusted = ForwardAuthPlugin(trust_proxy_headers=False)
        self.assertIsNone(fa_untrusted.authenticate({"x-auth-request-user": "alice", "x-auth-request-groups": "admin"}))

        # Trusted proxy headers -> authenticates user and role accurately
        fa_trusted = ForwardAuthPlugin(trust_proxy_headers=True, admin_groups=("lab-admins",))
        self.assertIsNone(fa_trusted.authenticate({}))
        member_ctx = fa_trusted.authenticate({"X-Auth-Request-User": "bob", "X-Auth-Request-Groups": "students"})
        self.assertIsNotNone(member_ctx)
        self.assertEqual(member_ctx.user_id, "bob")
        self.assertEqual(member_ctx.role, "viewer")

        admin_ctx = fa_trusted.authenticate({"X-Forwarded-User": "alice", "X-Auth-Request-Groups": "lab-admins,devs"})
        self.assertIsNotNone(admin_ctx)
        self.assertEqual(admin_ctx.role, "admin")

    def test_submit_job_spec_camel_and_snake_case_validation(self):
        spec = SubmitJobSpec.from_dict(
            {
                "jobKind": "command",
                "name": "train-bf16",
                "command": "python train.py",
                "partition": "zone-a",
                "nodelist": ["node-main"],
                "excludeNodes": ["node-kss"],
                "gpuType": "rtx3090",
                "gpuCount": 2,
                "features": ["bf16", "fp8"],
                "excludeFeatures": ["v100"],
                "enforceNvlink": True,
                "memMb": 16384,
                "timeLimit": "04:00:00",
                "signalBeforeEnd": "B:USR1@120",
            }
        )
        self.assertEqual(spec.gpu_type, "rtx3090")
        self.assertEqual(spec.exclude_nodes, ["node-kss"])
        self.assertTrue(spec.enforce_nvlink)


if __name__ == "__main__":
    unittest.main()
