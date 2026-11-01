"""Ascend host contracts and real runner processes; NPU compute needs hardware."""

import contextlib
import io
import json
import os
import sys
import types
from unittest import TestCase, mock

from rexp.core.accelerators import ascend_visible_ids, runner_device_environment, search_controller_environment
from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.paths import Paths
from rexp.core.provenance import ENV_PROBE, environment_snapshot
from rexp.server import node
from rexp.server.scheduler import Scheduler
from tests.helpers import PlatformTestCase


class TestContainerResources(TestCase):
    def detect(self, files, host_cpu=640, affinity=640, host_ram=2013.4):
        with mock.patch.object(node._platform, "system", return_value="Linux"), \
             mock.patch.object(node, "_read_resource_file", side_effect=lambda p: files.get(p, "")), \
             mock.patch.object(node.os, "cpu_count", return_value=host_cpu), \
             mock.patch.object(node.os, "sched_getaffinity", return_value=set(range(affinity)), create=True), \
             mock.patch.object(node, "_total_ram_gb", return_value=host_ram):
            return node._available_cpu_cores(), node._available_ram_gb()

    def test_real_a3_container_v1_quotas(self):
        self.assertEqual(self.detect({
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "3200000",
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": "137438953472",
        }), (32, 128))

    def test_v2_parent_limit_and_affinity(self):
        files = {"/proc/self/cgroup": "0::/tenant/job",
                 "/sys/fs/cgroup/tenant/cpu.max": "800000 100000",
                 "/sys/fs/cgroup/tenant/job/cpu.max": "max 100000",
                 "/sys/fs/cgroup/tenant/memory.max": str(8 * 1024**3)}
        self.assertEqual(self.detect(files, affinity=4), (4, 8))

    def test_unlimited_and_missing_limits_keep_host_resources(self):
        self.assertEqual(self.detect({"/sys/fs/cgroup/cpu.max": "max 100000",
            "/sys/fs/cgroup/memory.max": "max",
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712"}), (640, 2013.4))
        self.assertEqual(self.detect({}, host_cpu=8, affinity=8, host_ram=16), (8, 16))

    def test_invalid_limits_do_not_override_host(self):
        self.assertEqual(self.detect({"/sys/fs/cgroup/cpu.max": "2 0",
            "/sys/fs/cgroup/memory.max": "0"}, host_cpu=8, affinity=8, host_ram=16), (8, 16))


class TestAscendDetection(TestCase):
    def test_a3_mapping_keeps_physical_id_out_of_device_name(self):
        mapping = (
            "NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name\n"
            "1  0  0  2  Ascend910\n"
            "1  1  1  3  Ascend910\n"
            "1  2  -  -  Mcu\n"
        )
        def query(argv, **kwargs):
            return types.SimpleNamespace(returncode=0, stdout=(
                mapping if "-m" in argv else "HBM Capacity(MB) : 65536\n"))
        with mock.patch.object(node.subprocess, "run", side_effect=query), \
             mock.patch.dict(os.environ, {}, clear=True):
            name, count, memory, _, devices = node._detect_npus()
        self.assertEqual(name, "Ascend910, Ascend910")
        self.assertEqual((count, memory), (2, 65536))
        self.assertEqual([d["index"] for d in devices], [0, 1])
        self.assertEqual([d["chip_id"] for d in devices], [0, 1])
        self.assertTrue(all(d["card_id"] == 1 for d in devices))

    def test_mapping_uses_runtime_logical_ids_and_hbm_per_chip(self):
        mapping = "NPU ID Chip ID Chip Logic ID Chip Name\n0 0 2 Ascend910B\n0 1 5 Ascend910B\n"

        def query(argv, **kwargs):
            if argv[0] == "nvidia-smi":
                raise FileNotFoundError()
            output = mapping if "-m" in argv else "DDR Capacity(MB): 999999\nHBM Capacity(MB): 65536\n"
            return types.SimpleNamespace(returncode=0, stdout=output)

        with mock.patch.object(node._platform, "platform", return_value="Linux"), \
             mock.patch.object(node.subprocess, "run", side_effect=query), \
             mock.patch.dict(os.environ, {}, clear=True):
            hardware = node.detect_local_node()
        self.assertEqual(hardware["accelerator_backend"], "npu")
        self.assertEqual(hardware["gpu_count"], 2)
        devices = json.loads(hardware["gpu_devices"])
        self.assertEqual([d["index"] for d in devices], [2, 5])
        self.assertEqual([d["chip_id"] for d in devices], [0, 1])
        self.assertEqual([d["memory_mb"] for d in devices], [65536, 65536])
        with mock.patch.object(node.subprocess, "run", side_effect=query), \
             mock.patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "5"}, clear=True):
            devices = node._detect_npus()[-1]
        self.assertEqual([d["index"] for d in devices], [5])

    def test_unknown_mapping_does_not_invent_device_numbers(self):
        with mock.patch.object(node.subprocess, "run", return_value=types.SimpleNamespace(
                returncode=0, stdout="unsupported output format")):
            self.assertEqual(node._detect_npus()[1], 0)

    def test_probe_reports_npu_even_when_cuda_is_unavailable(self):
        torch = types.ModuleType("torch")
        torch.__version__ = "2.test"
        torch.version = types.SimpleNamespace(cuda=None)
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.npu = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
        torch_npu = types.ModuleType("torch_npu")
        torch_npu.__version__ = "2.test.npu"
        with mock.patch.dict(sys.modules, {"torch": torch, "torch_npu": torch_npu, "transformers": None}):
            snapshot = environment_snapshot()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(ENV_PROBE, {})
        target = json.loads(output.getvalue())
        for info in (snapshot, target):
            self.assertFalse(info["cuda_available"])
            self.assertTrue(info["npu_available"])
            self.assertEqual(info["npu_device_count"], 2)
            self.assertEqual(info["torch_npu"], "2.test.npu")

    def test_broken_npu_probe_keeps_cuda_facts_and_reports_error(self):
        torch = types.ModuleType("torch")
        torch.__version__ = "2.test"
        torch.version = types.SimpleNamespace(cuda="12.test")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        torch.npu = types.SimpleNamespace(is_available=mock.Mock(side_effect=RuntimeError("driver unavailable")))
        with mock.patch.dict(sys.modules, {"torch": torch, "torch_npu": types.ModuleType("torch_npu"),
                                          "transformers": None}):
            snapshot = environment_snapshot()
        self.assertTrue(snapshot["cuda_available"])
        self.assertFalse(snapshot["npu_available"])
        self.assertIn("driver unavailable", snapshot["npu_error"])

    def test_search_preserves_parent_scope_and_ray_does_not_clear_npu_mask(self):
        parent = {'ASCEND_RT_VISIBLE_DEVICES': '2,5', 'ASCEND_VISIBLE_DEVICES': '4,7'}
        env = search_controller_environment({'accelerator_backend': 'npu'}, parent)
        self.assertEqual(env['ASCEND_RT_VISIBLE_DEVICES'], '2,5')
        self.assertEqual(env['ASCEND_VISIBLE_DEVICES'], '4,7')
        self.assertEqual(env['RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES'], '1')
        self.assertEqual(runner_device_environment({'accelerator_backend': 'npu'}, [5], env)['ASCEND_RT_VISIBLE_DEVICES'], '5')
        self.assertNotIn('CUDA_VISIBLE_DEVICES', parent)
        try:
            from ray._private.accelerators.npu import NPUAcceleratorManager
        except ImportError:
            return
        with mock.patch.dict(os.environ, env, clear=True):
            NPUAcceleratorManager.set_current_process_visible_accelerator_ids([])
            self.assertEqual(os.environ['ASCEND_RT_VISIBLE_DEVICES'], '2,5')

    def test_visibility_preserves_container_setting_and_hides_cpu_devices(self):
        hardware = {"accelerator_backend": "npu"}
        parent = {"ASCEND_VISIBLE_DEVICES": "2,5", "ASCEND_RT_VISIBLE_DEVICES": "2,5"}
        env = runner_device_environment(hardware, [5], parent)
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "5")
        self.assertEqual(env["ASCEND_VISIBLE_DEVICES"], "2,5")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(parent["ASCEND_RT_VISIBLE_DEVICES"], "2,5")
        self.assertEqual(runner_device_environment(hardware, [], parent)["ASCEND_RT_VISIBLE_DEVICES"], "-1")
        with self.assertRaises(ValueError):
            runner_device_environment(hardware, [0], parent)

    def test_malformed_parent_mask_cannot_expose_additional_devices(self):
        self.assertIsNone(ascend_visible_ids(None))
        self.assertEqual(ascend_visible_ids("2,5"), {2, 5})
        for mask in ("", "-1", "2,x,5", "5,2", "2,2", "2, 5"):
            with self.subTest(mask=mask):
                self.assertEqual(ascend_visible_ids(mask), set())
                with self.assertRaises(ValueError):
                    runner_device_environment({"accelerator_backend": "npu"}, [5],
                                              {"ASCEND_RT_VISIBLE_DEVICES": mask})


class TestAscendScheduling(PlatformTestCase):
    def test_real_hardware_smoke_template_can_be_scaffolded_and_submitted(self):
        self.run_cli("project", "create", "ascend_check", "--version", "v1", "--template", "ascend_smoke")
        config = self.root / "research/ascend_check/v1/configs/smoke.yaml"
        self.run_cli("submit", "ascend_check", "v1", "--config", str(config))
        store = self.store()
        try:
            run = store.list_runs()[0]
            self.assertIn("npu", run["config_snapshot"])
        finally:
            store.close()

    def test_npu_tune_template_can_be_scaffolded(self):
        self.run_cli("project", "create", "ascend_search", "--template", "ray_tune_npu")
        entry = self.root / "research/ascend_search/v1/experiment/trainable.py"
        self.assertIn("torch_npu", entry.read_text())
        path = self.root / "research/ascend_search/v1/configs/smoke.yaml"
        self.run_cli("submit", "ascend_search", "v1", "--config", str(path))
        payload = json.loads(self.run_cli("tune", "list", "--json").stdout)
        self.assertIn("npu", payload["accelerator_backends"])

    def prepare(self, npu_available=1):
        self.create_project()
        (self.root / "research/p1/v1/experiment/experiment.py").write_text(
            "import os, time\nclass Experiment:\n"
            " def __init__(self, config, ctx): pass\n"
            " def setup(self, ctx): pass\n"
            " def run(self, ctx):\n"
            "  ctx.artifact('visibility.json', {k: os.environ.get(k) for k in "
            "('ASCEND_RT_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')})\n"
            "  time.sleep(2)\n", encoding="utf-8")
        config = self.write_config(**{"experiment.resources.gpu_count": 1,
                                      "experiment.resources.accelerator_backend": "npu"})
        for _ in range(3):
            self.run_cli("submit", "p1", "v1", "--config", str(config))
        store = self.store()
        cfg = load_platform_config(Paths(self.root))
        nodes = load_nodes_config(Paths(self.root))
        store.upsert_node(node_id=nodes.node_id, accelerator_backend="npu", gpu_count=2,
                          gpu_devices=json.dumps([{"index": i, "memory_mb": 65536} for i in (2, 5)]),
                          cpu_cores=16, ram_gb=64)
        store.set_env_cache("default", python=sys.executable, cuda_available=0,
                            npu_available=npu_available, npu_device_count=2, torch_npu="2.test")
        store.set_platform_status("RUNNING", scheduler_pid=os.getpid())
        scheduler = Scheduler(Paths(self.root), store)
        self.addCleanup(store.close)

        def stop_processes():
            for proc in scheduler._procs.values():
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=10)
        self.addCleanup(stop_processes)
        return store, scheduler, nodes, cfg

    def test_npu_jobs_run_with_cuda_false_and_each_gets_a_separate_device(self):
        store, scheduler, nodes, cfg = self.prepare()
        scheduler._dispatch(nodes, cfg)
        scheduler._dispatch(nodes, cfg)
        scheduler._dispatch(nodes, cfg)
        rows = store.list_runs(newest_first=False)
        self.assertEqual([r["status"] for r in rows], ["RUNNING", "RUNNING", "WAITING_FOR_RESOURCE"])
        self.assertEqual([json.loads(r["allocated_gpu_ids"]) for r in rows[:2]], [[2], [5]])
        for row, expected in zip(rows[:2], ("2", "5")):
            scheduler._procs[row["run_id"]].wait(timeout=10)
            self.assertEqual(store.get_run(row["run_id"])["status"], "COMPLETED")
            visibility = json.loads((self.root / "runs/p1/v1" / row["run_id"] /
                                     "artifacts/visibility.json").read_text())
            self.assertEqual(visibility, {"ASCEND_RT_VISIBLE_DEVICES": expected, "CUDA_VISIBLE_DEVICES": ""})
        scheduler._release_finished_allocations()
        scheduler._dispatch(nodes, cfg)
        self.assertEqual(store.get_run(rows[2]["run_id"])["status"], "RUNNING")

    def test_missing_or_unusable_npu_runtime_waits_instead_of_running(self):
        store, scheduler, nodes, cfg = self.prepare(npu_available=None)
        for available in (None, 0):
            with self.subTest(available=available):
                store.set_env_cache("default", python=sys.executable, cuda_available=0,
                                    npu_available=available, npu_device_count=0)
                scheduler._dispatch(nodes, cfg)
                self.assertFalse(scheduler._procs)
                rows = store.list_runs()
                self.assertTrue(all(r["status"] == "WAITING_FOR_RESOURCE" for r in rows))
                self.assertTrue(all("NPU" in r["wait_reason"] for r in rows))

    def test_backend_mismatch_and_missing_topology_do_not_launch_runner(self):
        store, scheduler, nodes, cfg = self.prepare()
        store.upsert_node(node_id=nodes.node_id, accelerator_backend="cuda")
        scheduler._dispatch(nodes, cfg)
        self.assertFalse(scheduler._procs)
        self.assertTrue(all("node backend is cuda" in r["wait_reason"] for r in store.list_runs()))
        store.upsert_node(node_id=nodes.node_id, accelerator_backend="npu", gpu_devices="[]")
        scheduler._dispatch(nodes, cfg)
        self.assertFalse(scheduler._procs)
        self.assertTrue(all("logical IDs are unknown" in r["wait_reason"] for r in store.list_runs()))

    def test_npu_facts_survive_database_reopen_and_zero_visible_devices_wait(self):
        store, scheduler, nodes, cfg = self.prepare()
        reopened = self.store()
        try:
            self.assertEqual(reopened.get_env_cache("default")["torch_npu"], "2.test")
            self.assertEqual(reopened.get_env_cache("default")["npu_device_count"], 2)
            self.assertEqual(reopened.get_node(nodes.node_id)["accelerator_backend"], "npu")
        finally:
            reopened.close()
        store.set_env_cache("default", python=sys.executable, npu_available=1, npu_device_count=0)
        scheduler._dispatch(nodes, cfg)
        self.assertFalse(scheduler._procs)
        self.assertTrue(all("sees fewer NPUs" in r["wait_reason"] for r in store.list_runs()))
