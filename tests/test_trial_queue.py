"""Unified normal/trial admission: priority, FIFO, affinity and live allocation ownership."""
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.paths import Paths
from rexp.core.schemas import ExperimentConfig
from rexp.server.scheduler import Scheduler
from rexp.server.services import submit_run, queue_snapshot
from rexp.server.tuning import search_details, set_search_policy, sorted_trials
from tests.helpers import PlatformTestCase


class TestTrialQueue(PlatformTestCase):
    def setUp(self):
        super().setUp()
        self.create_project()
        (self.root / 'research/p1/v1/experiment/trainable.py').write_text('def trainable(config): return {}\n')
        path = self.write_config(**{'experiment.resources.gpu_count': 2,
                                  'experiment.resources.cpu_cores': 2,
                                  'experiment.resources.ram_gb': 2,
                                  'experiment.tune': {'yield_to_normal': True, 'num_samples': -1,
                                    'max_concurrent_trials': 2, 'gpus_per_trial': 1,
                                    'space': {'x': {'type': 'choice', 'values': [1, 2]}}}})
        self.search = submit_run(Paths(self.root), 'p1', 'v1', str(path))['run_id']
        self.db = self.store()
        self.addCleanup(self.db.close)
        self.db.update_run(self.search, status='RUNNING', pid=os.getpid())
        self.node = load_nodes_config(Paths(self.root))
        self.node.max_gpus_per_run = 1
        self.cfg = load_platform_config(Paths(self.root))
        self.db.upsert_node(node_id=self.node.node_id, gpu_count=2, gpu_vram_mb=11264,
                            cpu_cores=8, ram_gb=32, accelerator_backend='cuda')
        self.db.set_env_cache('default', python=sys.executable, cuda_available=1)
        self.db.set_platform_status('RUNNING', scheduler_pid=os.getpid())
        self.scheduler = Scheduler(Paths(self.root), self.db)
        self.dispatches = []
        def start(run, node, hardware, cfg, devices):
            self.assertTrue(self.db.reserve_run(run['run_id'], os.getpid(), devices, 1, 1, 8, 32))
            self.db.finish_run_launch(run['run_id'], os.getpid(), sys.executable)
            self.dispatches.append((run['run_id'], devices))
        self.patch = mock.patch.object(self.scheduler, '_start_run', side_effect=start)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def trial(self, name, pid=None):
        resources = {'gpu_count': 1, 'cpu_cores': 1, 'ram_gb': 1}
        self.db.request_trial(name, self.search, name, pid or os.getpid(), os.getpid(), resources)
        return name

    def normal(self, affinity=None):
        patch = {'experiment.resources.gpu_count': 1}
        if affinity is not None:
            patch['experiment.resources.gpu_ids'] = affinity
        path = self.write_config(name='normal', **patch)
        return submit_run(Paths(self.root), 'p1', 'v1', str(path))['run_id']

    def dispatch(self):
        self.scheduler._dispatch(self.node, self.cfg)

    def finish_trial(self, name):
        self.db.update_trial_lease(name, status='RELEASED')

    def test_trial_uses_only_authorized_uuid_after_indices_shift(self):
        if self.db.get_node(self.node.node_id).get('accelerator_backend') == 'npu':
            self.skipTest('Current NPU detector does not expose stable UUIDs')
        self.db.upsert_node(node_id=self.node.node_id,gpu_devices=json.dumps([
            {'index':0,'uuid':'GPU-foreign','memory_mb':11264},
            {'index':1,'uuid':'GPU-mine','memory_mb':11264}]))
        self.node.allowed_device_uuids=['GPU-mine']
        lease=self.trial('restricted')
        self.dispatch()
        allocation=self.db.get_trial_lease(lease)
        self.assertEqual(json.loads(allocation['allocated_gpu_ids']),[1])
        self.assertEqual(json.loads(allocation['allocated_device_uuids']),['GPU-mine'])
        self.node.allowed_device_uuids=[]
        waiting=self.trial('blocked')
        self.dispatch()
        self.assertEqual(self.db.get_trial_lease(waiting)['status'],'REQUESTED')
        self.assertIn('device access policy',self.db.get_trial_lease(waiting)['wait_reason'])

    def test_one_free_card_runs_normal_while_other_trial_continues_then_search_refills(self):
        a, b = self.trial('a'), self.trial('b')
        self.dispatch(); self.dispatch()
        self.assertEqual([json.loads(self.db.get_trial_lease(x)['allocated_gpu_ids']) for x in [a,b]], [[0],[1]])
        c = self.trial('c')
        normal = self.normal()
        self.dispatch()
        self.assertEqual(self.db.get_run(normal)['status'], 'WAITING_FOR_RESOURCE')
        self.finish_trial(a)
        self.dispatch()
        self.assertEqual(self.dispatches, [(normal, [0])])
        self.assertEqual(self.db.get_trial_lease(b)['status'], 'GRANTED')
        self.assertEqual(self.db.get_trial_lease(c)['status'], 'REQUESTED')
        # One idle card is sufficient; do not wait for the ordinary run on card 0.
        self.finish_trial(b)
        self.dispatch()
        self.assertEqual(json.loads(self.db.get_trial_lease(c)['allocated_gpu_ids']), [1])
        self.assertEqual(len(self.db.list_runs()), 2)  # parent + ordinary; no trial runs

    def test_dynamic_policy_reprioritizes_waiting_trials_and_preserves_running(self):
        a = self.trial('a')
        self.dispatch()
        b = self.trial('b')
        normal = self.normal()
        result = json.loads(self.run_cli('tune', 'policy', self.search, '--no-yield-to-normal', '--json').stdout)
        self.assertEqual(result['trial_priority'], 0)
        self.dispatch()
        self.assertEqual(self.db.get_trial_lease(b)['status'], 'GRANTED')
        self.assertEqual(self.db.get_run(normal)['status'], 'PENDING')
        c = self.trial('c')
        set_search_policy(Paths(self.root), self.search, True)
        self.finish_trial(b)
        self.dispatch()
        self.assertEqual(self.dispatches, [(normal, [1])])
        self.assertEqual(self.db.get_trial_lease(a)['status'], 'GRANTED')
        self.assertEqual(self.db.get_trial_lease(c)['status'], 'REQUESTED')
        detail = search_details(Paths(self.root), self.search)
        self.assertTrue(detail['search']['yield_to_normal'])
        self.assertIsNone(detail['total_trials'])
        self.assertEqual(queue_snapshot(Paths(self.root))['trials'][0]['priority'], 1)
        # A new StateStore observes the same policy (not an in-process flag).
        self.assertTrue(json.loads(self.run_cli('tune', 'show', self.search, '--json').stdout)['search']['yield_to_normal'])

    def test_fifo_after_disabling_yield_does_not_jump_older_normal_run(self):
        normal = self.normal()
        t = self.trial('later')
        set_search_policy(Paths(self.root), self.search, False)
        self.dispatch()
        self.assertEqual(self.dispatches, [(normal, [0])])
        self.dispatch()
        self.assertEqual(json.loads(self.db.get_trial_lease(t)['allocated_gpu_ids']), [1])

    def test_affinity_blocked_head_does_not_block_next_runnable_job(self):
        a = self.trial('a')
        self.dispatch()  # GPU 0 occupied
        blocked = self.normal([0])
        runnable = self.normal([1])
        self.dispatch()
        self.assertEqual(self.dispatches, [(runnable, [1])])
        self.assertEqual(self.db.get_run(blocked)['status'], 'WAITING_FOR_RESOURCE')
        self.assertEqual(self.db.get_trial_lease(a)['status'], 'GRANTED')

    def test_atomic_normal_reservation_refuses_card_held_by_trial(self):
        a = self.trial('a')
        self.dispatch()
        normal = self.normal()
        self.assertFalse(self.db.reserve_run(normal, os.getpid(), [0], 1, 1, 8, 32))
        self.assertTrue(self.db.reserve_run(normal, os.getpid(), [1], 1, 1, 8, 32))

    def test_finished_trial_retains_lease_until_worker_exits(self):
        process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            a = self.trial('a', process.pid)
            self.dispatch()
            self.db.update_trial_lease(a, status='RELEASING')
            self.scheduler._release_finished_allocations()
            self.assertEqual(self.db.get_trial_lease(a)['status'], 'RELEASING')
            process.terminate(); process.wait(10)
            self.scheduler._release_finished_allocations()
            self.assertEqual(self.db.get_trial_lease(a)['status'], 'RELEASED')
        finally:
            if process.poll() is None:
                process.kill(); process.wait(10)

    def test_pause_stops_admission_and_search_pool_caps_trials(self):
        a,b,c = [self.trial(x) for x in ['a','b','c']]
        self.dispatch(); self.dispatch(); self.dispatch()
        self.assertEqual(self.db.get_trial_lease(c)['status'], 'REQUESTED')
        self.finish_trial(a)
        self.db.update_run(self.search, status='PAUSING')
        self.dispatch()
        self.assertEqual(self.db.get_trial_lease(c)['status'], 'REQUESTED')

    @unittest.skipIf(os.name == 'nt', 'Unix process group lifecycle')
    def test_orphan_trial_children_are_terminated_after_actor_and_controller_exit(self):
        lease = self.trial('orphan', 999991)
        self.db.update_trial_lease(lease, status='GRANTED')
        with mock.patch('rexp.server.scheduler.is_process_alive', return_value=False), \
                mock.patch('rexp.server.scheduler.is_process_group_alive', side_effect=[True, True, False, False]), \
                mock.patch('rexp.server.scheduler.os.killpg', create=True) as kill_group:
            self.scheduler._release_finished_allocations()
        if os.name != 'nt':
            kill_group.assert_called_once()
        self.assertEqual(self.db.get_trial_lease(lease)['status'], 'RELEASED')

    def test_effect_sorting_uses_direction_and_missing_values_last(self):
        rows = [{'trial_id': str(i), 'metrics': m} for i,m in enumerate([{'score': 2}, {}, {'score': 5}])]
        self.assertEqual([r['trial_id'] for r in sorted_trials(rows, {'score':'max'})], ['2','0','1'])
        self.assertEqual([r['trial_id'] for r in sorted_trials(rows, {'score':'min'})], ['0','2','1'])
        self.assertEqual([r['trial_id'] for r in sorted_trials(rows, {'score':'max','cost':'min'}, ['0'])], ['0','2','1'])


class TestNpuTrialQueue(TestTrialQueue):
    """Run priority/FIFO/affinity/lease tests against the NPU backend too."""
    def setUp(self):
        super().setUp()
        self.db.upsert_node(node_id=self.node.node_id, accelerator_backend='npu',
                            gpu_devices=json.dumps([{'index': i, 'memory_mb': 65536,
                              'backend': 'npu', 'card_id': 1, 'chip_id': i} for i in (0, 1)]))
        self.db.set_env_cache('default', python=sys.executable, cuda_available=0,
                              npu_available=1, npu_device_count=2)

    def test_worker_receives_npu_lease_before_user_import_and_releases_after_exit(self):
        from rexp.core.accelerators import search_controller_environment
        script = '''import json, os, sys
from rexp.server.trial_queue import trial_allocation
experiment = json.loads(sys.argv[2])
with trial_allocation(sys.argv[1], sys.argv[3], 'worker', int(sys.argv[4]), experiment) as devices:
 print(json.dumps({'allocated': devices, 'mask': os.environ['ASCEND_RT_VISIBLE_DEVICES'],
                   'cuda': os.environ['CUDA_VISIBLE_DEVICES'], 'container': os.environ['ASCEND_VISIBLE_DEVICES'],
                   'backend': os.environ['REXP_ACCELERATOR_BACKEND']}), flush=True)
'''
        env = search_controller_environment({'accelerator_backend': 'npu'},
                {**os.environ, 'ASCEND_RT_VISIBLE_DEVICES': '0,1', 'ASCEND_VISIBLE_DEVICES': '2,3'})
        config = ExperimentConfig.from_yaml_text(self.db.get_run(self.search)['config_snapshot']).model_dump(mode='json')
        process = subprocess.Popen([sys.executable, '-c', script, str(self.root), json.dumps(config), self.search, str(os.getpid())], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            import time
            deadline = time.monotonic() + 10
            while not self.db.trial_leases(self.search) and time.monotonic() < deadline:
                time.sleep(.05)
            self.dispatch()
            out, err = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, err)
            self.assertEqual(json.loads(out), {'allocated': [0], 'mask': '0', 'cuda': '', 'container': '2,3', 'backend': 'npu'})
            self.scheduler._release_finished_allocations()
            self.assertEqual(self.db.trial_leases(self.search), [])
        finally:
            if process.poll() is None:
                process.kill(); process.wait(10)
