import json
import unittest
from unittest import mock

from rexp.server.resource_snapshot import external_occupancy, number, resource_snapshot


class LabResourceTests(unittest.TestCase):
    def test_measurements_do_not_fabricate_zero_and_accept_musa_units(self):
        self.assertEqual(number('0'), 0)
        self.assertEqual(number('6144 [MiB]'), 6144)
        self.assertIsNone(number('N/A'))

    def test_cuda_keeps_only_visible_devices_and_unsupported_fan_is_unknown(self):
        node = {'accelerator_backend': 'cuda', 'gpu_devices': [{'index': 1, 'uuid': 'GPU-one', 'name': 'test', 'memory_mb': 8192}]}
        text = '0, GPU-other, other, 90, 2048, 8192, 60, 50, 100, 150\n1, GPU-one, test, 0, 1024, 8192, 40, N/A, 20, 150\n'
        with mock.patch('rexp.server.resource_snapshot.detect_local_node', return_value=node), \
                mock.patch('rexp.server.resource_snapshot.command', return_value=text):
            data = resource_snapshot()
        self.assertEqual(len(data['gpus']), 1)
        self.assertEqual(data['gpus'][0]['usedMemory'], 1)
        self.assertEqual(data['gpus'][0]['utilization'], 0)
        self.assertIsNone(data['gpus'][0]['fanPercent'])

    def test_cuda_processes_and_external_occupancy_report_owner_and_vram(self):
        node = {
            'accelerator_backend': 'cuda',
            'gpu_devices': [
                {'index': 0, 'uuid': 'GPU-0', 'name': 'RTX 4090', 'memory_mb': 24576},
                {'index': 1, 'uuid': 'GPU-1', 'name': 'RTX 4090', 'memory_mb': 24576},
                {'index': 2, 'uuid': 'GPU-2', 'name': 'RTX 4090', 'memory_mb': 24576},
            ],
        }
        gpu_csv = (
            '0, GPU-0, RTX 4090, 85, 18432, 24576, 70, 50, 320, 450\n'
            '1, GPU-1, RTX 4090, 0, 2048, 24576, 40, 30, 30, 450\n'
            '2, GPU-2, RTX 4090, 0, 64, 24576, 35, 30, 20, 450\n'
        )
        proc_csv = 'GPU-0, 4321, python3, 18000\nGPU-other, 9999, python3, 1024\n'

        def fake_cmd(args):
            if any('--query-compute-apps' in a for a in args):
                return proc_csv
            return gpu_csv

        with mock.patch('rexp.server.resource_snapshot.command', side_effect=fake_cmd), \
                mock.patch('rexp.server.resource_snapshot.process_username', return_value='bob'):
            snap = resource_snapshot(node=node)
            busy = external_occupancy(node, snapshot=snap)

        self.assertIsNone(snap['processError'])
        self.assertEqual(len(snap['processes']), 1)
        self.assertEqual(snap['processes'][0]['gpuIndex'], 0)
        self.assertEqual(snap['processes'][0]['username'], 'bob')
        self.assertEqual(sorted(busy.keys()), [0, 1])
        self.assertEqual(busy[0]['users'], ['bob'])
        self.assertIn('bob', busy[0]['summary'])
        self.assertIn('18.0/24.0 GiB', busy[0]['summary'])
        # Card 1 has no process PID reported, but VRAM >= 512 MiB still marks it non-idle.
        self.assertEqual(busy[1]['users'], [])
        self.assertEqual(busy[1]['summary'], '2.0/24.0 GiB')
        # Card 2 has 64 MiB and no process -> idle.
        self.assertNotIn(2, busy)

    def test_musa_and_npu_process_parsing_resolves_owners(self):
        musa_node = {
            'accelerator_backend': 'musa',
            'gpu_devices': [{'index': 0, 'uuid': '11111111-2222-3333-4444-555555555555', 'name': 'MTT S4000', 'memory_mb': 49152}],
        }
        musa_json = json.dumps({
            'GPU': [{
                'Index': 0,
                'FB Memory Usage': {'Used': '4096 MiB'},
                'Utilization': {'Gpu': '50 %'},
                'Temperature': {'GPU Current Temp': '60 C'},
                'Power Readings': {'Power Draw ': '235.47W', 'Current Power Limit': 'N/A'},
                'Fan': {'Channel': '3', 'Speed': {'Fan0': '100%', 'Fan1': '100%', 'Fan2': '100%'}},
                'Processes': [{'PID': 7788, 'Process Name': 'python', 'Used GPU Memory': '4096 MiB'}],
            }]
        })
        with mock.patch('rexp.server.resource_snapshot.command', return_value=musa_json), \
                mock.patch('rexp.server.resource_snapshot.process_username', return_value='alice'):
            snap = resource_snapshot(node=musa_node)
        self.assertEqual(snap['gpus'][0]['powerWatts'], 235.47)
        self.assertEqual(snap['gpus'][0]['fanPercent'], 100.0)
        self.assertIsNone(snap['gpus'][0]['powerLimitWatts'])
        self.assertEqual(len(snap['processes']), 1)
        self.assertEqual(snap['processes'][0]['username'], 'alice')
        self.assertEqual(snap['processes'][0]['gpuIndex'], 0)

        npu_node = {
            'accelerator_backend': 'npu',
            'gpu_devices': [{'index': 0, 'card_id': 1, 'chip_id': 0, 'name': 'Ascend 910', 'memory_mb': 65536}],
        }
        npu_text = (
            '| 1   Ascend910       | OK       | 80.5 45               |\n'
            '| 0                   | 0000:01  | 10   0 / 0   10240 / 65536 |\n'
            '| 1     0             | 5566     | python3   | 10240     |\n'
        )
        with mock.patch('rexp.server.resource_snapshot.command', return_value=npu_text), \
                mock.patch('rexp.server.resource_snapshot.process_username', return_value='carol'):
            snap = resource_snapshot(node=npu_node)
        self.assertEqual(len(snap['processes']), 1)
        self.assertEqual(snap['processes'][0]['username'], 'carol')
        self.assertEqual(snap['processes'][0]['gpuIndex'], 0)
        self.assertEqual(snap['processes'][0]['usedMemory'], 10.0)

        # Ascend 910B/A3 dual-die output (npu-smi 26.2+ with Chip Phy-ID column & ~3 GiB idle CANN HBM).
        a3_node = {
            'accelerator_backend': 'npu',
            'gpu_devices': [
                {'index': 0, 'card_id': 7, 'chip_id': 0, 'name': 'Ascend910', 'memory_mb': 65536},
                {'index': 1, 'card_id': 7, 'chip_id': 1, 'name': 'Ascend910', 'memory_mb': 65536},
            ],
        }
        a3_text = (
            '| 7     Ascend910           | OK            | 157.7                37                      0    / 0                |\n'
            '| 0     14                  | 0000:81:00.0  | 0                    0    / 0                3157 / 65536            |\n'
            '| 7     Ascend910           | OK            | -                    36                      0    / 0                |\n'
            '| 1     15                  | 0000:83:00.0  | 0                    0    / 0                2878 / 65536            |\n'
            '| No running processes found in NPU 7                                                                              |\n'
        )
        with mock.patch('rexp.server.resource_snapshot.command', return_value=a3_text):
            a3_snap = resource_snapshot(node=a3_node)
            self.assertEqual(a3_snap['gpus'][0]['utilization'], 0.0)
            self.assertEqual(a3_snap['gpus'][0]['temperature'], 37.0)
            self.assertEqual(a3_snap['gpus'][0]['powerWatts'], 157.7)
            self.assertAlmostEqual(a3_snap['gpus'][0]['usedMemory'], 3157 / 1024, places=3)
            self.assertEqual(a3_snap['gpus'][1]['utilization'], 0.0)
            self.assertEqual(a3_snap['gpus'][1]['temperature'], 36.0)
            self.assertIsNone(a3_snap['gpus'][1]['powerWatts'])
            self.assertAlmostEqual(a3_snap['gpus'][1]['usedMemory'], 2878 / 1024, places=3)
            # Idle ~3.1 GiB CANN firmware HBM without processes must NOT be flagged as externally occupied!
            self.assertEqual(external_occupancy(a3_node, snapshot=a3_snap), {})

    def test_cleanup_tmp_dir_retains_fresh_files_and_deletes_older_than_7_days(self):
        import os
        import tempfile
        import time
        from rexp.core.paths import Paths
        from rexp.server.lab import cleanup_tmp_dir

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = Paths(tmpdir)
            tdir = paths.tmp_dir()
            tdir.mkdir(parents=True, exist_ok=True)
            fresh = tdir / "fresh.tar.gz"
            stale = tdir / "stale.tar.gz"
            fresh.write_bytes(b"new")
            stale.write_bytes(b"old")
            old_ts = time.time() - 8 * 86400
            os.utime(stale, (old_ts, old_ts))

            removed = cleanup_tmp_dir(paths)
            self.assertEqual(removed, ["stale.tar.gz"])
            self.assertTrue(fresh.exists())
            self.assertFalse(stale.exists())
            self.assertTrue((tdir / "README.txt").exists())
