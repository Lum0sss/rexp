"""Regressions found on the fresh Ascend server; no cloud or driver dependency."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock

from rexp.core.accelerators import ascend_runtime_environment
from rexp.core.paths import Paths
from rexp.server import environments, node, services
from rexp.server.scheduler import Scheduler
from rexp.server.tuning import search_details, search_list
from tests.helpers import PlatformTestCase


class TestGlobalEntry(TestCase):
    def test_real_global_entry_runs_without_environment_activation(self):
        with tempfile.TemporaryDirectory(prefix="rexp user's ") as tmp:
            result = environments.register_command(sys.executable, Path(tmp) / 'bin', update_path=False)
            output = subprocess.check_output([result['path'], 'version'], text=True)
            from rexp.version import __version__
            self.assertIn(__version__, output)
            environments.register_command(sys.executable, Path(tmp) / 'bin', update_path=False)
            Path(result['path']).write_text('unrelated tool')
            with self.assertRaisesRegex(ValueError, 'not overwritten'):
                environments.register_command(sys.executable, Path(tmp) / 'bin', update_path=False)
            self.assertEqual(Path(result['path']).read_text(), 'unrelated tool')

    def test_npu_environment_keeps_user_paths_and_masks(self):
        original = {'PATH': '/custom', 'LD_LIBRARY_PATH': '/existing', 'ASCEND_RT_VISIBLE_DEVICES': '1'}
        with mock.patch.object(Path, 'is_dir', return_value=True):
            result = ascend_runtime_environment(original)
        self.assertTrue(result['LD_LIBRARY_PATH'].startswith('/existing:'))
        self.assertIn('/usr/local/Ascend/driver/lib64/common', result['LD_LIBRARY_PATH'])
        self.assertEqual(result['ASCEND_RT_VISIBLE_DEVICES'], '1')
        self.assertEqual(original['PATH'], '/custom')
        self.assertIn('/usr/local/Ascend/cann/lib64', result['LD_LIBRARY_PATH'])
        self.assertEqual(result['ASCEND_HOME_PATH'], '/usr/local/Ascend/cann')

    def test_npu_environment_respects_explicit_toolkit(self):
        with mock.patch.object(Path, 'is_dir', return_value=True):
            result = ascend_runtime_environment({'ASCEND_HOME_PATH': '/custom/cann'})
        self.assertIn('/custom/cann/lib64', result['LD_LIBRARY_PATH'])
        self.assertNotIn('/usr/local/Ascend/cann/lib64', result['LD_LIBRARY_PATH'])

    def test_probe_preserves_first_torch_import_failure(self):
        from rexp.core.provenance import ENV_PROBE
        import builtins
        original = builtins.__import__
        imports = []
        def fake_import(name, *args, **kwargs):
            if name in ('torch', 'torch_npu'):
                imports.append(name)
                raise ImportError('libhccl.so: missing')
            return original(name, *args, **kwargs)
        with mock.patch('builtins.__import__', side_effect=fake_import), mock.patch('builtins.print'):
            namespace = {}
            exec(ENV_PROBE, namespace)
        self.assertEqual(imports, ['torch'])
        self.assertIn('libhccl.so', namespace['out']['npu_error'])

    def test_npu_failure_is_diagnostic_not_silent_zero(self):
        def query(argv, **kwargs):
            if argv[0] == 'nvidia-smi':
                raise FileNotFoundError()
            return SimpleNamespace(returncode=1, stdout='', stderr='libc_sec.so: missing')
        with mock.patch.object(node.subprocess, 'run', side_effect=query):
            result = node.public_hardware(node.detect_local_node())
        self.assertIn('libc_sec.so', result['accelerator_probe_error'])
        self.assertEqual(result['gpu_count'], 0)


class TestLifecycleRegressions(PlatformTestCase):
    def test_cancelled_search_does_not_report_dead_trials_running(self):
        self.create_project()
        (self.root / 'research/p1/v1/experiment/trainable.py').write_text('def trainable(config): return {"score": 0}')
        cfg = self.write_config(**{'experiment.tune': {'num_samples': 1, 'max_concurrent_trials': 1,
            'gpus_per_trial': 0, 'metrics': {'score': 'max'}, 'space': {'x': {'type': 'grid', 'values': [1, 2]}}}})
        run_id = self.submit(config_path=cfg)
        path = self.root / 'runs/p1/v1' / run_id / 'metadata/tune.json'
        data = json.loads(path.read_text());data['trials'] = [{'trial_id': 'a', 'status': 'RUNNING', 'metrics': {} }, {'trial_id': 'b', 'status': 'PENDING', 'metrics': {} }]
        data['counts'] = {'RUNNING': 1, 'PENDING': 1};path.write_text(json.dumps(data))
        path.with_name('tune-summary.json').write_text(json.dumps({k:v for k,v in data.items() if k != 'trials'}))
        services.cancel_run(Paths(self.root), run_id)
        with mock.patch('rexp.core.process.is_process_group_alive', return_value=False):
            detail = search_details(Paths(self.root), run_id)
            listing = search_list(Paths(self.root))['searches'][0]
        self.assertEqual(detail['counts']['RUNNING'], 0)
        self.assertEqual(detail['counts']['CANCELLED'], 2)
        self.assertEqual(listing['counts']['RUNNING'], 0)
        store = self.store()
        try:
            self.assertIsNotNone(store.get_run(run_id)['finished_at'])
            store.update_run(run_id, pid=os.getpid())
        finally:
            store.close()
        with mock.patch('rexp.core.process.is_process_group_alive', return_value=True):
            self.assertEqual(search_details(Paths(self.root), run_id)['counts']['RUNNING'], 1)

    def test_stop_still_evaluates_already_completed_work(self):
        self.create_project()
        run_id = self.submit()
        store = self.store()
        try:
            store.update_run(run_id, status='COMPLETED')
            scheduler = Scheduler(Paths(self.root), store)
            scheduler._stop_flag.set()
            with mock.patch("rexp.server.scheduler.run_evaluations", return_value={"summarize": {"samples": 5}}):
                scheduler._loop()
            result = store.get_run(run_id)
            self.assertIsNotNone(result['evaluation_results'])
            self.assertIn('summarize', json.loads(result['evaluation_results']))
        finally:
            store.close()
