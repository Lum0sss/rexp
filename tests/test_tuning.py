"""Declarative search validation and real optional Ray execution, entirely local."""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError
from rexp.core.schemas import ExperimentConfig
from rexp.core.tuning import TuneConfig, SearchParameter
from rexp.core.paths import Paths
from rexp.server.tuning import pareto_ids, search_details, search_list
from tests.helpers import PlatformTestCase, REPO


class TestTuneSchema(unittest.TestCase):
    def test_budgets_and_objectives(self):
        cfg = TuneConfig(space={'x': {'type': 'grid', 'values': [1, 2, 3]}}, num_samples=2)
        self.assertEqual(cfg.trial_count, 6)
        for patch in ({'num_samples': 10000}, {'search_algorithm': 'optuna'},
                      {'scheduler': 'asha', 'metrics': {'a': 'min', 'b': 'max'}}):
            with self.assertRaises(ValidationError):
                TuneConfig.model_validate({**cfg.model_dump(), **patch})
        for parameter in ({'type': 'choice', 'values': [float('nan')]},
                          {'type': 'uniform', 'low': 2, 'high': 1},
                          {'type': 'randint', 'low': 0.5, 'high': 2},
                          {'type': 'loguniform', 'low': 0, 'high': 1}):
            with self.assertRaises(ValidationError):
                SearchParameter.model_validate(parameter)
        with self.assertRaises(ValidationError):
            ExperimentConfig(name='x', resources={'gpu_count': 0}, tune=cfg)

    def test_pareto_directions_and_missing_results(self):
        rows = [{'trial_id': str(i), 'status': 'TERMINATED', 'metrics': metrics}
                for i, metrics in enumerate([{'acc': 1, 'cost': 2}, {'acc': .8, 'cost': 1},
                                              {'acc': .7, 'cost': 3}, {'acc': 1}])]
        self.assertEqual(pareto_ids(rows, {'acc': 'max', 'cost': 'min'}), ['0', '1'])


class TestTuneQueries(PlatformTestCase):
    def prepare(self, count=3, algorithm='random'):
        self.create_project()
        entry = self.root / 'research/p1/v1/experiment/trainable.py'
        entry.write_text('''from pathlib import Path
from ray import tune
import json, time

def trainable(config):
    artifact = Path(config['_rexp']['artifact_dir'])
    with (artifact / 'starts.txt').open('a') as f:
        f.write('start\\n')
    checkpoint = tune.get_checkpoint()
    start = 0
    if checkpoint:
        with checkpoint.as_directory() as d:
            start = json.loads((Path(d) / 'state.json').read_text())['step']
    steps = config.get('steps', 2) if not config.get('short_first') or config['x'] != 0 else 2
    for step in range(start, steps):
        time.sleep(config.get('delay', .05))
        state = artifact / 'staging'
        state.mkdir(exist_ok=True)
        (state / 'state.json').write_text(json.dumps({'step': step + 1}))
        tune.report({'score': -(config['x'] - 2)**2, 'cost': config['x'] + 1, 'steps': step + 1},
                    checkpoint=tune.Checkpoint.from_directory(str(state)))
    (artifact / 'result.json').write_text(json.dumps({'x': config['x'], 'resumed_step': start}))
''', encoding='utf-8')
        tune = dict(num_samples=1 if algorithm == 'random' else count, gpus_per_trial=0,
                    cpus_per_trial=1, max_concurrent_trials=2, search_algorithm=algorithm,
                    metrics={'score': 'max'},
                    space={'x': {'type': 'grid', 'values': list(range(count))} if algorithm == 'random'
                           else {'type': 'uniform', 'low': 0, 'high': 4}})
        path = self.write_config(**{'experiment.tune': tune, 'experiment.resources.cpu_cores': 2, 'experiment.resources.ram_gb': 2})
        return self.submit(config_path=path)

    def test_summary_reconciles_requests_by_trial_without_double_counting(self):
        from unittest import mock
        from rexp.core.storage import read_json, write_json
        from rexp.server.tuning import SearchSnapshot
        paths = Paths(self.root)
        run_id = self.prepare()
        store = self.store()
        store.update_run(run_id, status='RUNNING', pid=os.getpid())
        for trial, state in [('waiting', 'REQUESTED'), ('running', 'GRANTED')]:
            store.request_trial(trial, run_id, trial, os.getpid(), os.getpid(), {'gpu_count': 0})
            store.update_trial_lease(trial, status=state)
        store.close()
        directory = paths.run_dir('p1', 'v1', run_id)
        for waiting_status in ['PENDING', 'RUNNING']:
            snapshot = SearchSnapshot(paths.root, directory, run_id)
            snapshot.data['trials'] = [
                {'trial_id': trial, 'status': status, 'metrics': {}, 'parameters': {}, 'history': []}
                for trial, status in [('waiting', waiting_status), ('running', 'RUNNING'), ('done', 'TERMINATED')]]
            snapshot.flush()
            full = search_details(paths, run_id)
            # Current summaries use only their compact internal index.
            def sidecar_only(file):
                self.assertNotEqual(file.name, 'tune.json')
                return read_json(file)
            with mock.patch('rexp.server.tuning.read_json', side_effect=sidecar_only):
                summary = search_details(paths, run_id, include_trials=False)
            self.assertEqual(summary['counts']['RUNNING'], 1)
            self.assertEqual(summary['counts']['PENDING'], 1)
            self.assertEqual(summary['waiting_trials'], 1)
            self.assertNotIn('_trial_states', summary)
            self.assertNotIn('trials', summary)
            for status, count in full['counts'].items():
                self.assertEqual(summary['counts'].get(status, 0), count)
            # Existing installations without the index use a node-local fallback.
            file = directory / 'metadata/tune-summary.json'
            old = read_json(file); old.pop('_trial_states'); write_json(file, old)
            legacy = search_details(paths, run_id, include_trials=False)
            self.assertEqual(legacy['counts'], summary['counts'])

    def test_submission_query_and_missing_entry(self):
        self.assertEqual(search_list(Paths(self.root))['searches'], [])
        run_id = self.prepare()
        detail = search_details(Paths(self.root), run_id)
        self.assertEqual(detail['total_trials'], 3)
        self.assertEqual(detail['status'], 'PENDING')
        self.assertEqual(detail['trials'], [])
        self.assertEqual(json.loads(self.run_cli('tune', 'show', run_id, '--json').stdout)['run_id'], run_id)
        from rexp.server.services import retry_run
        retry = retry_run(Paths(self.root), run_id)
        self.assertEqual(retry['run_kind'], 'tune')
        self.assertEqual(retry['total_samples'], 3)
        self.assertEqual(search_details(Paths(self.root), retry['run_id'])['trials'], [])
        (self.root / 'research/p1/v1/experiment/trainable.py').unlink()
        result = self.run_cli('submit', 'p1', 'v1', '--config', str(self.root / 'research/p1/v1/configs/smoke.yaml'), check=False)
        self.assertNotEqual(result.returncode, 0)
        store = self.store()
        try:
            self.assertEqual(len(store.list_runs()), 2)
        finally:
            store.close()

    def runner(self, run_id, resume=False):
        store = self.store()
        store.update_run(run_id, status='RUNNING')
        store.close()
        output = (self.root / f'runner-{run_id}-{resume}.log').open('w')
        process = subprocess.Popen([sys.executable, '-m', 'rexp.server.runner', '--root', str(self.root),
                                    '--run-id', run_id, *(['--resume'] if resume else [])],
                                   cwd=REPO, env={**os.environ, 'PLATFORM_ROOT': str(self.root),
                                                  'REXP_HOME': str(self.root / 'test-user')},
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        output.close()
        store = self.store()
        store.finish_run_launch(run_id, process.pid, sys.executable)
        store.close()
        if not self.sched:
            self.start_scheduler()
        self.addCleanup(self.stop_runner, process)
        return process

    @staticmethod
    def stop_runner(process):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(10)

    def assert_completed(self, process, run_id):
        self.assertEqual(process.wait(120), 0, (self.root / f'runner-{run_id}-False.log').read_text()[-12000:])
        self.assertEqual(self.wait_status(run_id, {'COMPLETED', 'FAILED'}, timeout=5)['status'], 'COMPLETED')
        detail = search_details(Paths(self.root), run_id)
        self.assertEqual(detail['counts']['TERMINATED'], detail['total_trials'])
        self.assertTrue(detail['pareto_trial_ids'])
        for trial in detail['trials']:
            self.assertIn('score', trial['metrics'])
            self.assertTrue((self.root / 'runs/p1/v1' / run_id / 'artifacts/tune' / trial['trial_id'] / 'result.json').exists())
        return detail

    @unittest.skipUnless(importlib.util.find_spec('ray'), 'optional Ray not installed')
    def test_real_cpu_grid(self):
        run_id = self.prepare()
        detail = self.assert_completed(self.runner(run_id), run_id)
        best = next(t for t in detail['trials'] if t['trial_id'] in detail['pareto_trial_ids'])
        self.assertEqual(best['parameters']['x'], 2)
        from rexp.server.run_cleanup import clean_run
        result = clean_run(Paths(self.root), run_id, confirm=True)
        self.assertFalse(result['dry_run'])
        self.assertEqual(search_details(Paths(self.root), run_id)['trials'], detail['trials'])

    @unittest.skipUnless(importlib.util.find_spec('ray') and importlib.util.find_spec('optuna'), 'optional Ray/Optuna not installed')
    def test_real_cpu_optuna(self):
        run_id = self.prepare(count=2, algorithm='optuna')
        self.assert_completed(self.runner(run_id), run_id)

    @unittest.skipUnless(importlib.util.find_spec('ray'), 'optional Ray not installed')
    def test_pause_restore_retains_completed_trials_and_trial_checkpoints(self):
        run_id = self.prepare(count=4)
        # Keep two trials in flight long enough to interrupt after their first report.
        store = self.store()
        config = ExperimentConfig.from_yaml_text(store.get_run(run_id)['config_snapshot'])
        config.tune.space['steps'] = SearchParameter(type='choice', values=[60])
        config.tune.space['short_first'] = SearchParameter(type='choice', values=[True])
        config.tune.space['delay'] = SearchParameter(type='choice', values=[.1])
        store.update_run(run_id, config_snapshot=config.to_yaml_text())
        store.close()
        process = self.runner(run_id)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            detail = search_details(Paths(self.root), run_id)
            if detail['counts'].get('TERMINATED', 0) and any(t['status'] == 'RUNNING' and t['history'] for t in detail['trials']):
                break
            if process.poll() is not None:
                self.fail((self.root / f'runner-{run_id}-False.log').read_text()[-10000:])
            time.sleep(.1)
        else:
            self.fail('No trial report before pause deadline')
        pause = self.root / 'runs/p1/v1' / run_id / 'logs/pause.request'
        pause.write_text('pause')
        self.assertEqual(process.wait(60), 0, (self.root / f'runner-{run_id}-False.log').read_text()[-10000:])
        self.assertEqual(self.wait_status(run_id, {'PAUSED', 'FAILED'}, timeout=5)['status'], 'PAUSED')
        before = search_details(Paths(self.root), run_id)
        completed = {t['trial_id'] for t in before['trials'] if t['status'] == 'TERMINATED'}
        self.assertTrue(completed, before)
        self.assertTrue(any(t['status'] == 'PAUSED' for t in before['trials']), before)
        pause.unlink()
        resumed = self.runner(run_id, resume=True)
        self.assertEqual(resumed.wait(120), 0, (self.root / f'runner-{run_id}-True.log').read_text()[-10000:])
        after = search_details(Paths(self.root), run_id)
        self.assertEqual(after['counts']['TERMINATED'], 4)
        self.assertEqual(after['status'], 'COMPLETED')
        artifacts = self.root / 'runs/p1/v1' / run_id / 'artifacts/tune'
        for trial in completed:
            self.assertEqual((artifacts / trial / 'starts.txt').read_text().count('start'), 1)
        results = [json.loads(file.read_text()) for file in artifacts.glob('*/result.json')]
        self.assertTrue(any(r['resumed_step'] > 0 for r in results), {'results': results, 'before': before})

    @unittest.skipUnless(importlib.util.find_spec('ray'), 'optional Ray not installed')
    def test_real_cpu_search_yields_to_normal_then_continues(self):
        from rexp.server import node as node_local
        from unittest import mock
        from rexp.server.services import submit_run
        run_id = self.prepare(count=6)
        store = self.store()
        config = ExperimentConfig.from_yaml_text(store.get_run(run_id)['config_snapshot'])
        config.tune.yield_to_normal = True
        config.tune.space['steps'] = SearchParameter(type='choice', values=[25])
        config.tune.space['delay'] = SearchParameter(type='choice', values=[.1])
        store.update_run(run_id, config_snapshot=config.to_yaml_text(), tune_yield=1)
        store.close()
        hardware = node_local.detect_local_node('test')
        hardware.update(cpu_cores=2, ram_gb=8)
        with mock.patch.object(node_local, 'detect_local_node', return_value=hardware):
            process = self.runner(run_id)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                detail = search_details(Paths(self.root), run_id)
                if any(t['history'] for t in detail['trials']):
                    break
                if process.poll() is not None:
                    self.fail((self.root / f'runner-{run_id}-False.log').read_text()[-10000:])
                time.sleep(.1)
            else:
                self.fail('No real trial started')
            normal_config = self.write_config(name='ordinary', **{'experiment.generation.total_samples': 2})
            normal_id = submit_run(Paths(self.root), 'p1', 'v1', str(normal_config))['run_id']
            self.wait_status(normal_id, {'COMPLETED'}, timeout=45)
            self.assertEqual(search_details(Paths(self.root), run_id)['status'], 'RUNNING')
            self.assert_completed(process, run_id)
            db = self.store()
            self.assertEqual(len(db.list_runs()), 2)
            db.close()

    @unittest.skipUnless(importlib.util.find_spec('ray'), 'optional Ray not installed')
    def test_unlimited_search_uses_time_budget_without_fake_total(self):
        from rexp.server.tuning import initialize_search
        run_id = self.prepare(count=2)
        store = self.store()
        config = ExperimentConfig.from_yaml_text(store.get_run(run_id)['config_snapshot'])
        config.tune.num_samples = -1
        config.tune.time_budget_seconds = 8
        config.tune.yield_to_normal = True
        config.tune.space['steps'] = SearchParameter(type='choice', values=[5])
        config.tune.space['delay'] = SearchParameter(type='choice', values=[.1])
        store.update_run(run_id, config_snapshot=config.to_yaml_text(), total_samples=None, tune_yield=1)
        initialize_search(Paths(self.root), store.get_run(run_id), config)
        store.close()
        process = self.runner(run_id)
        if os.environ.get('REXP_TUNE_UI_FIXTURE'):
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and process.poll() is None:
                detail = search_details(Paths(self.root), run_id)
                if any(t['history'] for t in detail['trials']):
                    Path(os.environ['REXP_TUNE_UI_FIXTURE']).write_text(json.dumps(detail, ensure_ascii=False))
                    break
                time.sleep(.1)
        self.assertEqual(process.wait(90), 0, (self.root / f'runner-{run_id}-False.log').read_text()[-10000:])
        detail = search_details(Paths(self.root), run_id)
        self.assertIsNone(detail['total_trials'])
        self.assertGreater(detail['counts']['TERMINATED'], 0)
        self.assertEqual(detail['status'], 'COMPLETED')

    def test_search_controller_reserves_nothing_and_limit_applies_per_trial(self):
        from rexp.core.config import load_nodes_config, load_platform_config
        from rexp.server.scheduler import Scheduler
        run_id = self.prepare()
        paths = Paths(self.root)
        store = self.store()
        try:
            node = load_nodes_config(paths)
            node.max_gpus_per_run = 1
            cfg = load_platform_config(paths)
            search = store.get_run(run_id)
            exp = ExperimentConfig.from_yaml_text(search['config_snapshot'])
            exp.resources.gpu_count = 2
            exp.tune.gpus_per_trial = 1
            search['config_snapshot'] = exp.to_yaml_text()
            search['resources'] = json.dumps(exp.resources.model_dump())
            hw = {'gpu_count': 2, 'gpu_vram_mb': 11264, 'cpu_cores': 16, 'ram_gb': 32, 'accelerator_backend': 'cuda'}
            scheduler = Scheduler(paths, store)
            decision, devices = scheduler._check_can_start(search, node, hw, cfg, [])
            self.assertIsNone(decision)
            self.assertEqual(devices, [])
            # Ordinary jobs cannot use a GPU already reserved by a search parent.
            ordinary = dict(search)
            exp.tune = None
            exp.resources.gpu_count = 1
            ordinary['config_snapshot'] = exp.to_yaml_text()
            holder = {**search, 'allocated_gpu_ids': '[0,1]'}
            decision, _ = scheduler._check_can_start(ordinary, node, hw, cfg, [holder])
            self.assertIn('reserved by', decision[1])
            decision, _ = scheduler._check_can_start(search, node, {**hw, 'accelerator_backend': 'npu'}, cfg, [])
            self.assertIn('logical IDs', decision[1])
            hw = {**hw, 'accelerator_backend': 'npu', 'gpu_devices': json.dumps([{'index': i, 'memory_mb': 65536} for i in (2, 5)])}
            store.set_env_cache('default', python=sys.executable, npu_available=1, npu_device_count=2)
            decision, devices = scheduler._check_can_start(search, node, hw, cfg, [])
            self.assertIsNone(decision)
            self.assertEqual(devices, [])
        finally:
            store.close()

    @unittest.skipUnless(importlib.util.find_spec('ray'), 'optional Ray not installed')
    def test_failed_trial_surfaces_in_search_and_parent(self):
        run_id = self.prepare(count=2)
        (self.root / 'research/p1/v1/experiment/trainable.py').write_text("def trainable(config):\n    raise ValueError('intentional trial failure')\n")
        process = self.runner(run_id)
        self.assertEqual(process.wait(90), 1)
        result = search_details(Paths(self.root), run_id)
        self.assertEqual(result['status'], 'FAILED')
        self.assertEqual(result['counts']['ERROR'], 2)
        self.assertTrue(all(row['error'] for row in result['trials']))

    @unittest.skipUnless(importlib.util.find_spec('ray') and importlib.util.find_spec('optuna'), 'optional Ray/Optuna not installed')
    def test_real_multiobjective_and_asha(self):
        run_id = self.prepare(count=4, algorithm='optuna')
        store = self.store()
        config = ExperimentConfig.from_yaml_text(store.get_run(run_id)['config_snapshot'])
        config.tune.metrics = {'score': 'max', 'cost': 'min'}
        store.update_run(run_id, config_snapshot=config.to_yaml_text())
        from rexp.server.tuning import initialize_search
        initialize_search(Paths(self.root), store.get_run(run_id), config)
        store.close()
        detail = self.assert_completed(self.runner(run_id), run_id)
        self.assertTrue(all('cost' in t['metrics'] for t in detail['trials']))
        if os.environ.get('REXP_TUNE_UI_FIXTURE'):
            Path(os.environ['REXP_TUNE_UI_FIXTURE']).write_text(json.dumps(detail, ensure_ascii=False))
        # A second fresh search uses the same entry with the scalar ASHA scheduler.
        config.tune.metrics = {'score': 'max'}
        config.tune.scheduler = 'asha'
        config.tune.asha_max_t = 2
        config_path = self.root / 'research/p1/v1/configs/asha.yaml'
        config_path.write_text(config.to_yaml_text())
        from rexp.server.services import submit_run
        second = submit_run(Paths(self.root), 'p1', 'v1', str(config_path))['run_id']
        process = self.runner(second)
        self.assertEqual(process.wait(120), 0, (self.root / f'runner-{second}-False.log').read_text()[-10000:])
        self.assertEqual(search_details(Paths(self.root), second)['counts']['TERMINATED'], 4)
