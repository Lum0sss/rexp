"""Research organization and trial labels do not change execution identity."""
import json
from types import SimpleNamespace
import unittest
from pydantic import ValidationError
from rexp.core.paths import Paths
from rexp.core.schemas import ExperimentConfig
from rexp.core.tuning import TuneConfig
from rexp.core.storage import read_json, write_json
from rexp.server.services import retry_run
from rexp.server.tuning import search_details, SearchSnapshot, trial_presentation, trial_tracking
from tests.helpers import PlatformTestCase


class TestPresentation(unittest.TestCase):
    def test_trial_labels_use_exact_parameters_and_preserve_precision(self):
        row = {'parameters': {'lr': .000123456789, 'layer': 16, 'flag': True, '_rexp': {'private': True}}}
        search = {'space': {'layer': {}, 'lr': {}, 'flag': {}}, 'parameter_labels': {'layer': '层位', 'lr': '学习率'}, 'trial_description': '比较第 {layer} 层，学习率 {lr}'}
        result = trial_presentation(row, search, 7)
        self.assertEqual(result['display_name'], '尝试 0007')
        self.assertEqual(result['description'], '比较第 16 层，学习率 0.000123457')
        self.assertIn('层位=16', result['parameter_summary'])
        self.assertNotIn('_rexp', result['parameter_summary'])
        self.assertEqual(row['parameters']['lr'], .000123456789)
        fallback = trial_presentation(row, {'space': {'lr': {}}}, 1)
        self.assertIn('lr=', fallback['description'])
        self.assertIn('layer=16', fallback['description'])

    def test_metric_labels_validate_without_changing_objectives(self):
        kwargs = dict(space={'x': {'type': 'grid', 'values': [1]}}, metrics={'strict_accuracy': 'max'})
        config = TuneConfig(**kwargs, metric_labels={'strict_accuracy': '  严格准确率  '})
        self.assertEqual(config.metric_labels, {'strict_accuracy': '严格准确率'})
        self.assertEqual(config.metrics, {'strict_accuracy': 'max'})
        for labels in ({'unknown': '未知'}, {'strict_accuracy': '  '}, {'strict_accuracy': '长'*31}):
            with self.subTest(labels=labels), self.assertRaises(ValidationError):
                TuneConfig(**kwargs, metric_labels=labels)
        self.assertEqual(TuneConfig(**kwargs).metric_labels, {})

    def test_trial_sample_progress_is_explicit_and_creation_time_is_not_execution_time(self):
        row = {'started_at': '2026-10-31T00:00:00Z', 'execution_started_at': '2026-10-31T01:00:00Z',
               'status': 'TERMINATED', 'metrics': {'samples_completed': 8, 'training_iteration': 99}}
        result = trial_tracking(row, 32)
        self.assertEqual(result, {'submitted_at': row['started_at'], 'progress': 8, 'total_samples': 32, 'progress_unit': 'samples'})
        self.assertNotIn('submitted_at', row)  # legacy enrichment is read-only
        self.assertIsNone(trial_tracking({'metrics': {'training_iteration': 32}}, 32)['progress'])
        self.assertEqual(trial_tracking({'metrics': {'samples': 0, 'total_samples': 16}}, 32)['total_samples'], 16)
        self.assertEqual(trial_tracking({'metrics': {'samples': 0}}, 32)['progress'], 0)
        for value in (-1, float('nan'), float('inf'), True):
            with self.subTest(value=value):
                self.assertIsNone(trial_tracking({'metrics': {'samples_completed': value}}, None)['progress'])

    def test_template_validation_and_legacy_snapshot_fallback(self):
        for template in ('{missing}', '{x.real}', '{x[0]}', '{x!r}', '{x:.2f}', '{'):
            with self.subTest(template=template), self.assertRaises((ValidationError, ValueError)):
                TuneConfig(space={'x': {'type': 'grid', 'values': [1]}}, trial_description=template)
        with self.assertRaises(ValidationError):
            TuneConfig(space={'x': {'type': 'grid', 'values': [1]}}, parameter_labels={'other': '别名'})
        result = trial_presentation({'parameters': {'x': 2}}, {'trial_description': '{missing}'}, 1)
        self.assertEqual(result['description'], 'x=2')
        config = ExperimentConfig(name='x', research_topic='  缓存 唤醒  ', study='多步判稳', stage='smoke')
        self.assertEqual(config.research_topic, '缓存 唤醒')


class TestResearchCatalog(PlatformTestCase):
    def test_submission_search_filters_and_retry_keep_catalog_fields(self):
        self.create_project()
        path = self.write_config(**{'experiment.research_topic': '缓存唤醒', 'experiment.study': '第16层判稳', 'experiment.stage': 'smoke'})
        run_id = self.submit(config_path=path)
        rows = json.loads(self.run_cli('runs', '--json', '--search', '第16层 缓存', '--topic', '缓存唤醒', '--stage', 'smoke', '--limit', '1').stdout)['runs']
        self.assertEqual([r['run_id'] for r in rows], [run_id])
        self.assertEqual(rows[0]['study'], '第16层判稳')
        self.assertEqual(json.loads(self.run_cli('runs', '--json', '--search', '%_').stdout)['runs'], [])
        retry = retry_run(Paths(self.root), run_id)
        self.assertEqual((retry['research_topic'], retry['study'], retry['stage']), ('缓存唤醒', '第16层判稳', 'smoke'))
        self.assertEqual(json.loads(self.run_cli('run', 'show', retry['run_id'], '--json').stdout)['research_topic'], '缓存唤醒')

    def test_old_snapshots_get_stable_numbers_before_metric_sort_and_record_timing(self):
        self.create_project()
        config = self.write_config(**{'experiment.total_samples': 32, 'experiment.tune': {'space': {'x': {'type': 'grid', 'values': [1, 2]}}, 'gpus_per_trial': 0, 'max_concurrent_trials': 1, 'num_samples': 1, 'parameter_labels': {'x': '阈值'}, 'metric_labels': {'score': '评分'}}})
        (self.root / "research/p1/v1/experiment/trainable.py").write_text("def trainable(config): return dict(score=config['x'])\n")
        run_id = self.submit(config_path=config)
        run_dir = self.root / f'runs/p1/v1/{run_id}'
        snapshot = SearchSnapshot(self.root, run_dir, run_id)
        a = SimpleNamespace(trial_id='abc', config={'x': 1}, status='TERMINATED', last_result={'score': 1}, error_msg=None)
        b = SimpleNamespace(trial_id='xyz', config={'x': 2}, status='TERMINATED', last_result={'score': 9, 'time_total_s': 7, 'samples_completed': 8}, error_msg=None)
        snapshot.record(a)
        snapshot.record(b)
        snapshot.flush()
        detail = search_details(Paths(self.root), run_id)
        self.assertEqual([r['trial_id'] for r in detail['trials']], ['xyz', 'abc'])
        self.assertEqual([r['number'] for r in detail['trials']], [2, 1])
        self.assertEqual(detail['trials'][0]['description'], '阈值=2')
        self.assertEqual(detail['search']['metric_labels'], {'score': '评分'})
        self.assertEqual(detail['trials'][0]['duration_seconds'], 7)
        self.assertTrue(detail['trials'][0]['finished_at'])
        self.assertEqual(detail['trials'][0]['progress'], 8)
        self.assertEqual(detail['trials'][0]['total_samples'], 32)
        self.assertEqual(detail['trials'][0]['submitted_at'], detail['trials'][0]['started_at'])
        self.assertEqual(search_details(Paths(self.root), run_id)['trials'][0]['number'], 2)
        stored = read_json(run_dir / 'metadata/tune.json')
        self.assertNotIn('number', stored['trials'][0])  # presentation is read-only
