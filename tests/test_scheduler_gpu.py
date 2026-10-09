"""Resource reservations must serialize a card and allow separate cards to run."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest import mock

from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.paths import Paths
from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore
from rexp.server.services import cancel_run
from rexp.server.scheduler import Scheduler
from rexp.server import node as node_local
from tests.helpers import PlatformTestCase


class TestGpuReservations(PlatformTestCase):
    def _prepare(self, device_memory: list[int], count: int = 2, ram_gb: float = 64):
        self.create_project()
        script = self.root / "research/p1/v1/experiment/experiment.py"
        script.write_text(
            "import os, time\n"
            "class Experiment:\n"
            "    def __init__(self, config, ctx): pass\n"
            "    def setup(self, ctx): pass\n"
            "    def run(self, ctx):\n"
            "        ctx.artifact('gpu.txt', os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'))\n"
            "        time.sleep(2)\n",
            encoding="utf-8",
        )
        config = self.write_config(
            **{"experiment.resources.gpu_count": 1,
               "experiment.resources.min_vram_gb": 20,
               "experiment.resources.ram_gb": 4},
        )
        for _ in range(count):
            self.run_cli("submit", "p1", "v1", "--config", str(config))
        paths = Paths(self.root)
        store = StateStore(paths)
        node_cfg = load_nodes_config(paths)
        platform_cfg = load_platform_config(paths)
        store.upsert_node(
            node_id=node_cfg.node_id, gpu_name="simulated", gpu_count=len(device_memory),
            gpu_vram_mb=max(device_memory),
            gpu_devices=json.dumps([{"index": i, "uuid": f"GPU-test-{i}",
                                     "name": f"GPU {i}", "memory_mb": size}
                                    for i, size in enumerate(device_memory)]),
            cpu_cores=16, ram_gb=ram_gb,
        )
        store.set_env_cache("default", python=os.sys.executable, cuda_available=1)
        store.set_platform_status("RUNNING", scheduler_pid=os.getpid())
        scheduler = Scheduler(paths, store)
        ids = [run["run_id"] for run in store.list_runs()]
        return store, scheduler, node_cfg, platform_cfg, ids

    def _cleanup(self, store, scheduler):
        for proc in scheduler._procs.values():
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
        store.close()

    def test_single_gpu_queues_until_first_process_exits(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024])
        try:
            scheduler._dispatch(node, cfg)
            scheduler._dispatch(node, cfg)
            first, second = (store.get_run(run_id) for run_id in ids)
            self.assertEqual(first["status"], "RUNNING")
            self.assertEqual(json.loads(first["allocated_gpu_ids"]), [0])
            provenance = self.root / "runs/p1/v1" / ids[0] / "metadata/provenance.json"
            self.assertEqual(json.loads(provenance.read_text())["allocated_gpu_ids"], [0])
            self.assertEqual(second["status"], "WAITING_FOR_RESOURCE")
            self.assertIn(ids[0], second["wait_reason"])
            scheduler._procs[ids[0]].wait(timeout=10)
            scheduler._release_finished_allocations()
            scheduler._dispatch(node, cfg)
            self.assertEqual(store.get_run(ids[1])["status"], "RUNNING")
            artifact = self.root / "runs/p1/v1" / ids[1] / "artifacts/gpu.txt"
            deadline = time.time() + 5
            while not artifact.exists() and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(artifact.read_text(), "GPU-test-0")
        finally:
            self._cleanup(store, scheduler)

    def test_two_gpus_run_on_different_cards(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024, 24 * 1024])
        node.max_gpus_per_run = 1
        try:
            scheduler._dispatch(node, cfg)
            scheduler._dispatch(node, cfg)
            runs = [store.get_run(run_id) for run_id in ids]
            self.assertEqual([run["status"] for run in runs], ["RUNNING", "RUNNING"])
            self.assertEqual([json.loads(run["allocated_gpu_ids"]) for run in runs], [[0], [1]])
        finally:
            self._cleanup(store, scheduler)

    def test_node_gpu_limit_rejects_two_card_run_but_allows_one_card_job(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024, 24 * 1024])
        node.max_gpus_per_run = 1
        first = store.get_run(ids[0])
        snapshot = ExperimentConfig.from_yaml_text(first["config_snapshot"])
        snapshot.resources.gpu_count = 2
        store.update_run(ids[0], config_snapshot=snapshot.to_yaml_text(),
                         resources=json.dumps(snapshot.resources.model_dump(mode="json")))
        try:
            scheduler._dispatch(node, cfg)
            blocked, running = (store.get_run(run_id) for run_id in ids)
            self.assertEqual(blocked["status"], "WAITING_FOR_RESOURCE")
            self.assertIn("at most 1 GPU(s) per run", blocked["wait_reason"])
            self.assertEqual(running["status"], "RUNNING")
            self.assertEqual(json.loads(running["allocated_gpu_ids"]), [0])
        finally:
            self._cleanup(store, scheduler)

    def test_new_scheduler_instance_respects_persisted_assignment(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024])
        try:
            scheduler._dispatch(node, cfg)
            restarted = Scheduler(Paths(self.root), store)
            restarted._dispatch(node, cfg)
            self.assertEqual(store.get_run(ids[1])["status"], "WAITING_FOR_RESOURCE")
            self.assertFalse(store.claim_scheduler(os.getpid()))
        finally:
            self._cleanup(store, scheduler)

    def test_two_card_run_reserves_both_cards(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024, 24 * 1024])
        first = store.get_run(ids[0])
        snapshot = ExperimentConfig.from_yaml_text(first["config_snapshot"])
        snapshot.resources.gpu_count = 2
        store.update_run(ids[0], config_snapshot=snapshot.to_yaml_text(),
                         resources=json.dumps(snapshot.resources.model_dump(mode="json")))
        try:
            scheduler._dispatch(node, cfg)
            scheduler._dispatch(node, cfg)
            self.assertEqual(json.loads(store.get_run(ids[0])["allocated_gpu_ids"]), [0, 1])
            self.assertEqual(store.get_run(ids[1])["status"], "WAITING_FOR_RESOURCE")
        finally:
            self._cleanup(store, scheduler)

    def test_heterogeneous_cards_and_shared_ram_limit(self):
        store, scheduler, node, cfg, ids = self._prepare([8 * 1024, 24 * 1024], ram_gb=6)
        try:
            scheduler._dispatch(node, cfg)
            scheduler._dispatch(node, cfg)
            self.assertEqual(json.loads(store.get_run(ids[0])["allocated_gpu_ids"]), [1])
            self.assertEqual(store.get_run(ids[1])["status"], "WAITING_FOR_RESOURCE")
        finally:
            self._cleanup(store, scheduler)

    def test_ram_reservation_blocks_second_gpu_task(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024, 24 * 1024], ram_gb=6)
        try:
            scheduler._dispatch(node, cfg)
            scheduler._dispatch(node, cfg)
            self.assertEqual(store.get_run(ids[1])["status"], "WAITING_FOR_RESOURCE")
            self.assertIn("RAM", store.get_run(ids[1])["wait_reason"])
        finally:
            self._cleanup(store, scheduler)

    def test_cancelled_run_holds_card_until_process_exits(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024])
        try:
            scheduler._dispatch(node, cfg)
            cancel_run(Paths(self.root), ids[0])
            scheduler._dispatch(node, cfg)
            self.assertEqual(store.get_run(ids[1])["status"], "WAITING_FOR_RESOURCE")
            scheduler._procs[ids[0]].terminate()
            scheduler._procs[ids[0]].wait(timeout=10)
            scheduler._release_finished_allocations()
            scheduler._dispatch(node, cfg)
            self.assertEqual(store.get_run(ids[1])["status"], "RUNNING")
        finally:
            self._cleanup(store, scheduler)

    def test_completed_run_holds_card_during_cleanup(self):
        store, scheduler, node, cfg, ids = self._prepare([24 * 1024])
        script = self.root / "research/p1/v1/experiment/experiment.py"
        script.write_text(
            "import time\n"
            "class Experiment:\n"
            "    def __init__(self, config, ctx): pass\n"
            "    def setup(self, ctx): pass\n"
            "    def run(self, ctx): pass\n"
            "    def cleanup(self, ctx): time.sleep(2)\n",
            encoding="utf-8",
        )
        try:
            scheduler._dispatch(node, cfg)
            self.wait_status(ids[0], {"COMPLETED"}, timeout=10)
            scheduler._dispatch(node, cfg)
            self.assertEqual(store.get_run(ids[1])["status"], "WAITING_FOR_RESOURCE")
            scheduler._procs[ids[0]].wait(timeout=10)
            scheduler._release_finished_allocations()
            scheduler._dispatch(node, cfg)
            self.assertEqual(store.get_run(ids[1])["status"], "RUNNING")
        finally:
            self._cleanup(store, scheduler)

    def test_hardware_detection_reports_each_card(self):
        output = "0, GPU-small, small, 8192, driver\n1, GPU-large, large, 24576, driver\n"
        with mock.patch.object(node_local.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = output
            name, count, maximum, driver, devices = node_local._detect_gpus()
        self.assertEqual((name, count, maximum, driver), ("small, large", 2, 24576, "driver"))
        self.assertEqual([device["memory_mb"] for device in devices], [8192, 24576])
        self.assertEqual([device["uuid"] for device in devices], ["GPU-small", "GPU-large"])
