import unittest
from unittest import mock
from rexp.server.resource_snapshot import number,resource_snapshot

class LabResourceTests(unittest.TestCase):
    def test_measurements_do_not_fabricate_zero_and_accept_musa_units(self):
        self.assertEqual(number('0'),0)
        self.assertEqual(number('6144 [MiB]'),6144)
        self.assertIsNone(number('N/A'))
    def test_cuda_keeps_only_visible_devices_and_unsupported_fan_is_unknown(self):
        node={'accelerator_backend':'cuda','gpu_devices':[{'index':1,'uuid':'GPU-one','name':'test','memory_mb':8192}]}
        text='0, GPU-other, other, 90, 2048, 8192, 60, 50, 100, 150\n1, GPU-one, test, 0, 1024, 8192, 40, N/A, 20, 150\n'
        with mock.patch('rexp.server.resource_snapshot.detect_local_node',return_value=node),mock.patch('rexp.server.resource_snapshot.command',return_value=text):
            data=resource_snapshot()
        self.assertEqual(len(data['gpus']),1)
        self.assertEqual(data['gpus'][0]['usedMemory'],1)
        self.assertEqual(data['gpus'][0]['utilization'],0)
        self.assertIsNone(data['gpus'][0]['fanPercent'])
