"""Shared-node access stays on physical GPUs when driver indices change."""
import json
import os
from unittest.mock import patch

from rexp.core.config import load_nodes_config, save_nodes_config
from rexp.core.device_policy import policy_snapshot
from rexp.server import services
from tests import test_scheduler_gpu as gpu_tests
from tests.helpers import PlatformTestCase
from rexp.core.paths import Paths


class TestDevicePolicy(PlatformTestCase):
    _prepare = gpu_tests.TestGpuReservations._prepare
    _cleanup = gpu_tests.TestGpuReservations._cleanup

    def test_cli_policy_resolves_indices_once_and_validates_atomically(self):
        with patch('rexp.server.services.node_info', return_value={'gpu_devices': [
            {'index': 0, 'uuid': 'GPU-a', 'name': 'A'}, {'index': 1, 'uuid': 'GPU-b', 'name': 'B'}]}):
            result = services.node_devices(Paths(self.root), ['0'])
        self.assertEqual(result['allowed_device_uuids'], ['GPU-a'])
        r = self.run_cli('node', 'devices', '--none', '--json')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(json.loads(r.stdout)['allowed_device_uuids'], [])

    def test_missing_allowed_card_does_not_admit_renumbered_foreign_card(self):
        store, scheduler, node, cfg, ids = self._prepare([24576]*5, count=1)
        try:
            node.allowed_device_uuids = [f'GPU-test-{i}' for i in range(4)]
            # Original GPU 0 vanished, original GPUs 1..4 now have indices 0..3.
            inventory = [{'index': i-1, 'uuid': f'GPU-test-{i}', 'memory_mb': 24576} for i in range(1,5)]
            info = {**store.get_node(node.node_id), 'gpu_devices': json.dumps(inventory), 'gpu_count':4}
            snapshot = policy_snapshot(node, info)
            self.assertEqual(snapshot['missing_device_uuids'], ['GPU-test-0'])
            self.assertEqual([d['index'] for d in snapshot['devices'] if d['allowed']], [0,1,2])
            holder = {'run_id':'other', 'allocated_gpu_ids':'[1]', 'allocated_device_uuids':'["GPU-test-1"]', 'resources':'{"gpu_count":1}'}
            decision, chosen = scheduler._check_can_start(store.get_run(ids[0]), node, info, cfg, [holder])
            self.assertIsNone(decision)
            self.assertEqual(chosen,[1]) # index 0 is occupied by GPU-test-1; index 3 is not authorized
            node.allowed_device_uuids=['GPU-test-0']
            decision, chosen = scheduler._check_can_start(store.get_run(ids[0]), node, info, cfg, [])
            self.assertIn('device access policy', decision[1])
            self.assertEqual(chosen,[])
            node.allowed_device_uuids=[]
            self.assertIn('device access policy', scheduler._check_can_start(store.get_run(ids[0]), node, info, cfg, [])[0][1])
        finally:
            self._cleanup(store,scheduler)

    def test_dispatch_refreshes_and_persists_uuid_for_normal_run(self):
        store, scheduler, node, cfg, ids = self._prepare([24576]*2,count=1)
        try:
            node.allowed_device_uuids=['GPU-test-1']
            devices=[{'index':0,'uuid':'GPU-test-1','memory_mb':24576}]
            with patch('rexp.server.scheduler.node_local._detect_nvidia_gpus',return_value=('test',1,24576,'driver',devices)):
                scheduler._dispatch(node,cfg,refresh_hardware=True)
            row=store.get_run(ids[0])
            self.assertEqual(json.loads(row['allocated_device_uuids']),['GPU-test-1'])
            self.assertEqual(json.loads(row['allocated_gpu_ids']),[0])
        finally:
            self._cleanup(store,scheduler)

    def test_invalid_or_unstable_selection_does_not_change_policy(self):
        from rexp.core.paths import Paths
        paths=Paths(self.root)
        config=load_nodes_config(paths);config.allowed_device_uuids=['GPU-original'];save_nodes_config(paths,config)
        with patch('rexp.server.services.node_info',return_value={'gpu_devices':[{'index':0,'uuid':None,'name':'NPU'}]}):
            with self.assertRaises(ValueError): services.node_devices(paths,['0'])
        self.assertEqual(load_nodes_config(paths).allowed_device_uuids,['GPU-original'])

    def test_atomic_reservation_tracks_uuid_instead_of_old_index(self):
        store, scheduler, node, cfg, ids = self._prepare([24576]*2,count=2)
        try:
            self.assertTrue(store.reserve_run(ids[0],os.getpid(),[0],1,1,16,64,device_uuids=['GPU-a']))
            # GPU-a has moved to index 1; same physical device still conflicts.
            self.assertFalse(store.reserve_run(ids[1],os.getpid(),[1],1,1,16,64,device_uuids=['GPU-a']))
            # Index 0 now names a different device, which can be independently reserved.
            self.assertTrue(store.reserve_run(ids[1],os.getpid(),[0],1,1,16,64,device_uuids=['GPU-b']))
        finally:
            self._cleanup(store,scheduler)

    def test_editing_pool_can_retain_a_missing_previously_authorized_card(self):
        paths=Paths(self.root)
        config=load_nodes_config(paths);config.allowed_device_uuids=['GPU-missing'];save_nodes_config(paths,config)
        with patch('rexp.server.services.node_info',return_value={'gpu_devices':[{'index':0,'uuid':'GPU-present','name':'GPU'}]}):
            result=services.node_devices(paths,['GPU-missing','GPU-present'])
            self.assertEqual(result['allowed_device_uuids'],['GPU-missing','GPU-present'])
            self.assertEqual(result['missing_device_uuids'],['GPU-missing'])
            with self.assertRaises(ValueError): services.node_devices(paths,['GPU-never-authorized'])
            self.assertEqual(load_nodes_config(paths).allowed_device_uuids,['GPU-missing','GPU-present'])
