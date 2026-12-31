"""Regression tests for Slurm-only node / heterogeneous DCU structural fixes."""
from __future__ import annotations

import base64
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.collectors.hygon_dcu import (
    HygonDcuCollector,
    _infer_default_dcu_name,
    parse_hygon_smi_output,
)
from rexp.hub.plugins.providers.scnet import SCNetProvider, _infer_scnet_gpu_info
from rexp.hub.plugins.providers.slurm_nodes import (
    SlurmNodesProvider,
    _infer_accelerator_from_slurm,
)
from rexp.hub.slurm_cloud import (
    CloudSlurmManager,
    _infer_cloud_accelerator,
    render_container_gres_conf,
)

LIVE_BW1000_HY_SMI_STDOUT = (
    "Error: [2026-12-31 19:15:11.223] Unable to open process directory\n"
    "Error: [2026-12-31 19:15:11.223] Failed to show current process information: A generic error has occurred.\n"
    '{"card0": {"Average Graphics Package Power (W)": "72.0""Average GFX Core Power (W)": "9.0""Average Memory Power (W)": "35.0", '
    '"Temperature (Sensor edge) (C)": "53.0", "Temperature (Sensor junction) (C)": "56.0", '
    '"Temperature (Sensor mem) (C)": "51.0", "Temperature (Sensor core) (C)": "51.0", '
    '"HCU use (%)": "0.0", "vram Total Memory (MiB)": "65520", "vram Total Used Memory (MiB)": "2"}}\n'
    "Warning: [2026-12-31 19:15:11.223] One or more commands failed\n"
)


class _StubScheduler:
    def __init__(self, nodes: list[dict[str, Any]]) -> None:
        self.nodes = nodes

    def is_available(self) -> bool:
        return True

    def list_nodes(self) -> list[dict[str, Any]]:
        return list(self.nodes)


class _StubProviderCtx:
    def __init__(self, store: TelemetryStore, scheduler: _StubScheduler) -> None:
        self.store = store
        self._scheduler = scheduler

    def get_scheduler(self) -> _StubScheduler:
        return self._scheduler

    def upsert_node(self, raw_node: dict[str, Any]) -> dict[str, Any]:
        return self.store.upsert_node(raw_node)

    def remove_node(self, node_id: str) -> None:
        self.store.remove_node(node_id)


def _make_jwt(expire_ms: int) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode("ascii").rstrip("=")
    payload = (
        base64.urlsafe_b64encode(json.dumps({"expireTime": expire_ms}).encode("utf-8"))
        .decode("ascii")
        .rstrip("=")
    )
    return f"{header}.{payload}.sig"


class TestHygonDcuLiveBw1000Fidelity(unittest.TestCase):
    def test_verbatim_live_bw1000_hy_smi_output_parsing(self) -> None:
        gpus, procs, rc = parse_hygon_smi_output(
            LIVE_BW1000_HY_SMI_STDOUT + "---REXP-PS---:1\n",
            default_name="Hygon BW1000 (gfx936)",
        )
        self.assertEqual(rc, 1)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(procs, [])

        g0 = gpus[0]
        self.assertEqual(g0["index"], 0)
        self.assertEqual(g0["name"], "Hygon BW1000 (gfx936)")
        self.assertEqual(g0["powerW"], 72.0)
        self.assertEqual(g0["memTotalMiB"], 65520)
        self.assertEqual(g0["memUsedMiB"], 2)
        self.assertEqual(g0["tempC"], 53.0)
        self.assertEqual(g0["util"], 0)
        self.assertEqual(float(g0["util"]), 0.0)

    def test_temp_extraction_supports_sensor_core_and_sensor_mem(self) -> None:
        core_only = (
            '{"card0": {"HCU use (%)": "12.0", "vram Total Memory (MiB)": "65520", '
            '"vram Total Used Memory (MiB)": "1024", "Temperature (Sensor core) (C)": "49.5"}}'
        )
        gpus_core, _, _ = parse_hygon_smi_output(core_only)
        self.assertEqual(gpus_core[0]["tempC"], 49.5)

        mem_only = (
            '{"card0": {"HCU use (%)": "12.0", "vram Total Memory (MiB)": "65520", '
            '"vram Total Used Memory (MiB)": "1024", "Temperature (Sensor mem) (C)": "51.0"}}'
        )
        gpus_mem, _, _ = parse_hygon_smi_output(mem_only)
        self.assertEqual(gpus_mem[0]["tempC"], 51.0)

    def test_poll_once_live_bw1000_infers_model_name_from_slurm_metadata(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        node_desc = store.upsert_node(
            {
                "id": "scnet-bw-01",
                "provider": "cloud-slurm",
                "name": "scnet-bw-01",
                "accelerator": "dcu",
                "ssh": {"alias": "scnet-bw-01"},
                "features": ["zone-cloud", "scnet"],
                "slurmNode": "scnet-bw-01",
            }
        )
        store.update_slurm_node_state(
            "scnet-bw-01",
            slurm_state=["IDLE"],
            features=["zone-cloud", "bw1000"],
            gpu_types={"bw1000": 1},
            gpus_total=1,
        )

        class _StubRunner:
            def exec(self, _target: Any, _cmd: str, timeout_s: float = 15.0) -> dict[str, Any]:
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": LIVE_BW1000_HY_SMI_STDOUT + "---REXP-PS---:1\n",
                    "stderr": "",
                }

        class _StubCtx:
            def __init__(self) -> None:
                self.store = store
                self.ssh_runner = _StubRunner()

            def get_plugin_config(self) -> dict[str, Any]:
                return {}

        coll = HygonDcuCollector()
        gpus, procs = coll.poll_once(node_desc, _StubCtx())
        self.assertEqual(len(gpus), 1)
        self.assertEqual(procs, [])
        g0 = gpus[0]
        self.assertEqual(g0["name"], "Hygon BW1000 (gfx936)")
        self.assertEqual(g0["powerW"], 72.0)
        self.assertEqual(g0["memTotalMiB"], 65520)
        self.assertEqual(g0["memUsedMiB"], 2)
        self.assertEqual(g0["tempC"], 53.0)
        self.assertEqual(g0["util"], 0)

        snap = store.build_snapshot()
        snap_node = next(n for n in snap["nodes"] if n["id"] == "scnet-bw-01")
        self.assertEqual(snap_node["channels"]["gpu"]["state"], "connected")
        self.assertEqual(snap_node["gpus"][0]["name"], "Hygon BW1000 (gfx936)")
        self.assertEqual(snap_node["gpus"][0]["powerW"], 72.0)

    def test_infer_default_dcu_name_variants(self) -> None:
        self.assertEqual(
            _infer_default_dcu_name({"features": ["gfx936"]}, None),
            "Hygon BW1000 (gfx936)",
        )
        self.assertEqual(
            _infer_default_dcu_name({"slurmGpuTypes": {"bw1000": 4}}, None),
            "Hygon BW1000 (gfx936)",
        )
        self.assertEqual(
            _infer_default_dcu_name({"features": ["k100"]}, None),
            "Hygon K100 (gfx928)",
        )
        self.assertEqual(
            _infer_default_dcu_name({"features": ["gfx928"]}, None),
            "Hygon K100 (gfx928)",
        )
        self.assertEqual(
            _infer_default_dcu_name({"slurmGpuTypes": {"z100": 2}}, None),
            "Hygon Z100 (gfx926)",
        )
        self.assertEqual(
            _infer_default_dcu_name({"features": ["gfx926"]}, None),
            "Hygon Z100 (gfx926)",
        )
        self.assertEqual(
            _infer_default_dcu_name({"features": ["zone-cloud"]}, None, accel="dcu"),
            "Hygon DCU",
        )
        self.assertEqual(
            _infer_default_dcu_name({"features": ["zone-cloud"]}, None, accel="rocm"),
            "AMD ROCm GPU",
        )


class TestSlurmNodesProviderAndStoreOverlay(unittest.TestCase):
    def test_infer_accelerator_from_slurm_all_families(self) -> None:
        # DCU / ROCm
        self.assertEqual(_infer_accelerator_from_slurm(["bw1000", "zone-cloud"], {"bw1000": 1}, 1), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm(["gfx936"], {}, 4), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm([], {"dcu": 2}, 2), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm(["k100"], {}, 1), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm(["z100"], {}, 1), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm(["rocm6"], {}, 8), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm(["amd"], {}, 8), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm([], {"mi250x": 8}, 8), "dcu")
        self.assertEqual(_infer_accelerator_from_slurm(["mi300x"], {}, 8), "dcu")

        # Ascend
        self.assertEqual(_infer_accelerator_from_slurm(["ascend910b"], {}, 8), "ascend")
        self.assertEqual(_infer_accelerator_from_slurm(["npu"], {"910a": 8}, 8), "ascend")

        # MUSA
        self.assertEqual(_infer_accelerator_from_slurm(["musa"], {}, 4), "musa")
        self.assertEqual(_infer_accelerator_from_slurm([], {"mtt_s4000": 8}, 8), "musa")

        # NVIDIA (including verifying amd64 CPU arch does not trigger DCU)
        self.assertEqual(_infer_accelerator_from_slurm(["amd64", "fp8", "nvlink"], {"rtx4090": 4}, 4), "nvidia")
        self.assertEqual(_infer_accelerator_from_slurm(["zone-a"], {"a100": 8}, 8), "nvidia")

        # CPU-only
        self.assertEqual(_infer_accelerator_from_slurm(["zone-cpu", "amd64"], {}, 0), "none")

    def test_slurm_nodes_provider_emits_dcu_accelerator_and_full_slurm_capacity_snapshot(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        sched = _StubScheduler(
            [
                {
                    "name": "dcu-bw-01",
                    "state": ["IDLE"],
                    "partitions": ["zone-cloud"],
                    "features": ["zone-cloud", "bw1000", "gfx936"],
                    "cpus": 64,
                    "allocCpus": 16,
                    "realMemoryMb": 256000,
                    "freeMemoryMb": 192000,
                    "gpusTotal": 4,
                    "gpuTypes": {"bw1000": 4},
                    "drainedGpus": [],
                    "reason": "maintenance window",
                },
                {
                    "name": "cpu-only-01",
                    "state": ["IDLE"],
                    "partitions": ["zone-a"],
                    "features": ["zone-a"],
                    "cpus": 32,
                    "allocCpus": 0,
                    "realMemoryMb": 64000,
                    "freeMemoryMb": 60000,
                    "gpusTotal": 0,
                    "gpuTypes": {},
                    "drainedGpus": [],
                    "reason": "",
                },
            ]
        )
        ctx = _StubProviderCtx(store, sched)
        prov = SlurmNodesProvider()
        prov.start(ctx)

        snap = store.build_snapshot()
        by_id = {n["id"]: n for n in snap["nodes"]}
        self.assertIn("dcu-bw-01", by_id)
        dcu = by_id["dcu-bw-01"]
        self.assertEqual(dcu["accelerator"], "dcu")
        self.assertFalse(dcu["noGpu"])
        self.assertEqual(dcu["slurmGpuTypes"], {"bw1000": 4})
        self.assertEqual(dcu["slurmGpusTotal"], 4)
        self.assertEqual(dcu["slurmCpusTotal"], 64)
        self.assertEqual(dcu["slurmCpusAlloc"], 16)
        self.assertEqual(dcu["slurmMemTotalMiB"], 256000)
        self.assertEqual(dcu["slurmMemFreeMiB"], 192000)
        self.assertEqual(dcu["slurmReason"], "maintenance window")

        cpu = by_id["cpu-only-01"]
        self.assertEqual(cpu["accelerator"], "none")
        self.assertTrue(cpu["noGpu"])
        self.assertEqual(cpu["slurmGpuTypes"], {})
        self.assertEqual(cpu["slurmGpusTotal"], 0)
        self.assertEqual(cpu["slurmCpusTotal"], 32)
        self.assertEqual(cpu["slurmReason"], "")

        # Clearing reason resets slurmReason to ""
        sched.nodes[0]["reason"] = ""
        prov.refresh(ctx)
        snap2 = store.build_snapshot()
        dcu2 = next(n for n in snap2["nodes"] if n["id"] == "dcu-bw-01")
        self.assertEqual(dcu2["slurmReason"], "")

    def test_slurm_nodes_provider_yields_ownership_to_later_ssh_node_different_id(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        sched = _StubScheduler(
            [
                {
                    "name": "dcu-node-a",
                    "state": ["IDLE"],
                    "partitions": ["zone-cloud"],
                    "features": ["zone-cloud", "bw1000"],
                    "cpus": 32,
                    "allocCpus": 4,
                    "realMemoryMb": 128000,
                    "freeMemoryMb": 96000,
                    "gpusTotal": 1,
                    "gpuTypes": {"bw1000": 1},
                    "drainedGpus": [],
                    "reason": "",
                }
            ]
        )
        ctx = _StubProviderCtx(store, sched)
        prov = SlurmNodesProvider()
        prov.start(ctx)
        self.assertEqual([n["id"] for n in store.list_nodes()], ["dcu-node-a"])

        # Later, static-ssh registers an SSH-backed node referencing the same slurmNode under a different id
        store.upsert_node(
            {
                "id": "ssh-dcu-alias",
                "provider": "static-ssh",
                "name": "Hygon DCU Node A",
                "accelerator": "dcu",
                "ssh": {"host": "dcu-a.example.test", "port": 22, "user": "root"},
                "slurmNode": "dcu-node-a",
            }
        )
        prov.refresh(ctx)

        nodes = store.list_nodes()
        self.assertEqual([n["id"] for n in nodes], ["ssh-dcu-alias"])
        snap_node = store.build_snapshot()["nodes"][0]
        self.assertEqual(snap_node["provider"], "static-ssh")
        self.assertEqual(snap_node["accelerator"], "dcu")
        self.assertEqual(snap_node["ssh"]["host"], "dcu-a.example.test")
        self.assertEqual(snap_node["slurmGpuTypes"], {"bw1000": 1})
        self.assertEqual(snap_node["slurmCpusTotal"], 32)
        self.assertEqual(snap_node["slurmMemTotalMiB"], 128000)

    def test_slurm_nodes_provider_yields_ownership_same_id_never_overwrites_or_prunes_ssh_node(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
        sched = _StubScheduler(
            [
                {
                    "name": "cloud-scnet-1",
                    "state": ["IDLE"],
                    "partitions": ["zone-cloud"],
                    "features": ["zone-cloud", "bw1000"],
                    "cpus": 16,
                    "allocCpus": 0,
                    "realMemoryMb": 64000,
                    "freeMemoryMb": 60000,
                    "gpusTotal": 1,
                    "gpuTypes": {"bw1000": 1},
                    "drainedGpus": [],
                    "reason": "",
                }
            ]
        )
        ctx = _StubProviderCtx(store, sched)
        prov = SlurmNodesProvider()
        prov.start(ctx)

        # cloud-slurm takes over the exact same node ID with SSH credentials and dcu accelerator
        store.upsert_node(
            {
                "id": "cloud-scnet-1",
                "provider": "cloud-slurm",
                "name": "cloud-scnet-1",
                "accelerator": "dcu",
                "ssh": {"alias": "cloud-scnet-1"},
                "slurmNode": "cloud-scnet-1",
            }
        )
        prov.refresh(ctx)

        cur = store.get_node("cloud-scnet-1")
        assert cur is not None
        self.assertEqual(cur["provider"], "cloud-slurm")
        self.assertEqual(cur["accelerator"], "dcu")
        self.assertEqual(cur["ssh"]["alias"], "cloud-scnet-1")

        # Even if Slurm temporarily drops the node or provider stops, SSH-backed node MUST survive!
        sched.nodes = []
        prov.refresh(ctx)
        self.assertIsNotNone(store.get_node("cloud-scnet-1"))
        prov.stop()
        self.assertIsNotNone(store.get_node("cloud-scnet-1"))


class TestSCNetAndSlurmCloudDcuClassification(unittest.TestCase):
    def test_infer_scnet_gpu_info_never_none(self) -> None:
        self.assertEqual(
            _infer_scnet_gpu_info({"resourceGroupCode": "kshd_bw1000", "acceleratorMode": ""}),
            ("Hygon BW1000", "bw1000"),
        )
        self.assertEqual(
            _infer_scnet_gpu_info({"resourceGroupCode": "group-bw-01"}),
            ("Hygon BW1000", "bw1000"),
        )
        self.assertEqual(
            _infer_scnet_gpu_info({"acceleratorMode": "BW-1"}),
            ("Hygon BW1000", "bw1000"),
        )
        self.assertEqual(
            _infer_scnet_gpu_info({"acceleratorMode": "K100", "resourceGroupCode": "std-dcu"}),
            ("K100", "dcu"),
        )
        self.assertEqual(
            _infer_scnet_gpu_info({"resourceGroupCode": "std-group"}),
            ("Hygon DCU", "dcu"),
        )

    def test_scnet_list_instances_populates_gpu_name_and_gpu_type(self) -> None:
        valid_jwt = _make_jwt(int(time.time() * 1000) + 3_600_000)

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                if length:
                    self.rfile.read(length)
                if self.path.startswith("/api/user/v3/tokens"):
                    self._send(
                        200,
                        {
                            "code": "0",
                            "data": [{"clusterId": "101", "clusterName": "kunshan", "token": valid_jwt}],
                        },
                    )
                    return
                self._send(404, {"code": "404"})

            def do_GET(self) -> None:
                if self.path.startswith("/ac/openapi/v2/center"):
                    self._send(
                        200,
                        {
                            "code": "0",
                            "data": {
                                "aiUrls": [
                                    {
                                        "enable": True,
                                        "url": f"http://127.0.0.1:{self.server.server_port}",
                                    }
                                ]
                            },
                        },
                    )
                    return
                if self.path.startswith("/ai/openapi/v2/notebook/list"):
                    self._send(
                        200,
                        {
                            "code": "0",
                            "data": {
                                "total": 2,
                                "records": [
                                    {
                                        "id": "nb-bw",
                                        "notebookName": "bw-worker",
                                        "notebookStatus": "Running",
                                        "acceleratorMode": "",
                                        "acceleratorType": "",
                                        "acceleratorNumber": 1,
                                        "resourceGroupCode": "kshd_bw1",
                                    },
                                    {
                                        "id": "nb-dcu",
                                        "notebookName": "k100-worker",
                                        "notebookStatus": "Running",
                                        "acceleratorMode": "K100",
                                        "acceleratorNumber": 4,
                                        "resourceGroupCode": "kshd_k100",
                                    },
                                ],
                            },
                        },
                    )
                    return
                self._send(404, {"code": "404"})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            prov = SCNetProvider(
                user="u-test",
                access_key="AK",
                secret_key="SK",
                api_base=base,
                www_base=base,
            )
            res = prov.list_instances()
            by_id = {inst["id"]: inst for inst in res["instances"]}
            self.assertEqual(by_id["nb-bw"]["gpuName"], "Hygon BW1000")
            self.assertEqual(by_id["nb-bw"]["gpuType"], "bw1000")
            self.assertEqual(by_id["nb-dcu"]["gpuName"], "K100")
            self.assertEqual(by_id["nb-dcu"]["gpuType"], "dcu")
            for inst in res["instances"]:
                self.assertIsNotNone(inst["gpuType"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_slurm_cloud_accelerator_inference_and_gres_conf(self) -> None:
        self.assertEqual(_infer_cloud_accelerator(provider="scnet", gpu_type="", gpu_count=1), "dcu")
        self.assertEqual(_infer_cloud_accelerator(provider="scnet", gpu_type="dcu", gpu_count=1), "dcu")
        self.assertEqual(_infer_cloud_accelerator(provider="scnet", gpu_type="bw1000", gpu_count=1), "dcu")
        self.assertEqual(_infer_cloud_accelerator(provider="autodl", gpu_type="gfx936", gpu_count=1), "dcu")
        self.assertEqual(_infer_cloud_accelerator(provider="autodl", gpu_type="rtx4090", gpu_count=2), "nvidia")
        self.assertEqual(_infer_cloud_accelerator(provider="scnet", gpu_type="", gpu_count=0), "none")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = CloudSlurmManager(
                db_path=root / "cloud.db",
                slurm_conf_path=root / "slurm.conf",
                ssh_config_path=root / "ssh_config",
                controller_host="hub-ctrl",
                controller_ip="127.0.0.1",
            )
            try:
                desc_scnet, host_scnet = mgr._build_cloud_node_descriptors(
                    provider="scnet",
                    instance_id="nb-1",
                    node_name="cloud-scnet-nb1",
                    partition="zone-cloud",
                    gpu_type="dcu",
                    gpu_count=1,
                )
                self.assertEqual(desc_scnet["accelerator"], "dcu")
                self.assertEqual(host_scnet["accelerator"], "dcu")

                desc_scnet_untyped, _ = mgr._build_cloud_node_descriptors(
                    provider="scnet",
                    instance_id="nb-2",
                    node_name="cloud-scnet-nb2",
                    partition="zone-cloud",
                    gpu_type="",
                    gpu_count=2,
                )
                self.assertEqual(desc_scnet_untyped["accelerator"], "dcu")

                desc_nv, _ = mgr._build_cloud_node_descriptors(
                    provider="autodl",
                    instance_id="ad-1",
                    node_name="cloud-autodl-ad1",
                    partition="zone-cloud",
                    gpu_type="rtx4090",
                    gpu_count=1,
                )
                self.assertEqual(desc_nv["accelerator"], "nvidia")
            finally:
                mgr._conn.close()

        self.assertIn("File=/dev/kfd", render_container_gres_conf("cloud-scnet-1", "dcu", 1))
        self.assertIn("AutoDetect=rsmi", render_container_gres_conf("cloud-scnet-1", "bw1000", 4))


if __name__ == "__main__":
    unittest.main()
