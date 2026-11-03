"""Paged Tune reads must bound wire payloads without changing global ordering/statistics."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from rexp.core.paths import Paths
from rexp.core.storage import read_json, write_json
from rexp.server import tune_queries as queries
from tests.helpers import PlatformTestCase


def snapshot(count=1000):
    rows = [{'trial_id': f't{i:04}', 'number': i+1, 'display_name': f'尝试 {i+1:04}',
             'description': f'比较参数 {i}', 'submitted_at': f'2026-11-01T{i//60:02}:{i%60:02}:00+00:00',
             'status': 'RUNNING' if i>=count-2 else 'TERMINATED',
             'parameters': {'x': i, 'note': '中文参数'*100}, 'metrics': {'score': i},
             'history': [{'iteration': n, 'metrics': {'score': n}} for n in range(100)]}
            for i in range(count)]
    return {'schema_version': 1, 'run_id': 'run_476', 'status': 'RUNNING', 'updated_at': 'now',
            'search': {'metrics': {'score': 'max'}, 'space': {'x': {}}},
            'counts': {'RUNNING': 2, 'TERMINATED': count-2}, 'pareto_trial_ids': [f't{count-3:04}'],
            'trials': list(reversed(rows))}


class TestBoundedTuneViews(unittest.TestCase):
    def setUp(self):
        self.data = snapshot()
        self.original = copy.deepcopy(self.data)
        self.patch = patch.object(queries, 'search_details', side_effect=lambda *a, **k: copy.deepcopy(self.data))
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_page_boundaries_global_sort_filters_and_active_are_disjoint(self):
        a=queries.trial_page(None,'run_476',page=1,page_size=30)
        b=queries.trial_page(None,'run_476',page=2,page_size=30)
        self.assertEqual(a['total'],998)
        self.assertEqual(a['trials'][0]['trial_id'],'t0997')
        self.assertFalse({r['trial_id'] for r in a['trials']} & {r['trial_id'] for r in b['trials']})
        self.assertTrue(all(r['history']==[] and r['parameters']=={} for r in a['trials']))
        self.assertLess(len(json.dumps(a).encode()),30000)
        old=queries.trial_page(None,'run_476',sort='time:oldest',page_size=10)
        self.assertEqual(old['trials'][0]['trial_id'],'t0000')
        new=queries.trial_page(None,'run_476',sort='time:newest',page_size=10)
        self.assertEqual(new['trials'][0]['trial_id'],'t0997')
        query=queries.trial_page(None,'run_476',query='中文参数 t0713')
        self.assertEqual([r['trial_id'] for r in query['trials']],['t0713'])
        self.assertEqual(queries.trial_page(None,'run_476',status='pareto')['total'],1)
        active=queries.trial_page(None,'run_476',active=True,page_size=100)
        self.assertEqual({r['trial_id'] for r in active['trials']},{'t0998','t0999'})
        self.assertEqual(queries.trial_page(None,'run_476',page=1000,page_size=100)['page'],10)
        self.assertEqual(queries.trial_page(None,'run_476',query='missing')['total'],0)
        self.assertEqual(self.data,self.original)

    def test_explicit_metric_sort_uses_all_rows_and_missing_values_are_last(self):
        row=self.data['trials'][500];row['metrics']={};row['submitted_at']=None
        self.assertEqual(queries.trial_page(None,'run_476',sort='metric:score')['trials'][0]['trial_id'],'t0997')
        last=queries.trial_page(None,'run_476',sort='metric:score',page=1000,page_size=100)['trials'][-1]
        self.assertEqual(last['trial_id'],row['trial_id'])
        last=queries.trial_page(None,'run_476',sort='time:newest',page=1000,page_size=100)['trials'][-1]
        self.assertEqual(last['trial_id'],row['trial_id'])
        for kwargs in ({'page':0},{'page_size':101},{'sort':'metric:missing'},{'query':'x'*501},{'status':'INVALID'}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                queries.trial_page(None,'run_476',**kwargs)

    def test_single_trial_and_chart_aggregates_do_not_download_every_history(self):
        trial=queries.trial_detail(None,'run_476','t0713')['trial']
        self.assertEqual(len(trial['history']),100)
        with self.assertRaises(ValueError):queries.trial_detail(None,'run_476','missing')
        chart=queries.analytics(None,'run_476','score')
        self.assertLessEqual(len(chart['trials']),320)
        self.assertLessEqual(len(chart['analytics']['optimization']),350)
        self.assertEqual(sum(b['count'] for b in chart['analytics']['histogram']),998)
        self.assertEqual(chart['analytics']['best']['trial_id'],'t0997')
        self.assertEqual(chart['analytics']['optimization'][-1]['best'],997)
        self.assertTrue(all(r['history']==[] for r in chart['trials']))
        with self.assertRaises(ValueError):queries.analytics(None,'run_476','missing')
        summary=queries.summary(None,'run_476')
        self.assertNotIn('trials',summary)
        self.assertEqual(summary['query_version'],1)


class TestTuneQueryCLI(PlatformTestCase):
    def test_cli_pages_summary_single_and_charts_on_real_snapshot(self):
        self.create_project()
        (self.root/'research/p1/v1/experiment/trainable.py').write_text('def trainable(config): return {"score":1}\n')
        config=self.write_config(**{'experiment.tune':{'space':{'x':{'type':'grid','values':[1,2]}},'gpus_per_trial':0,'max_concurrent_trials':1,'num_samples':1}})
        run_id=self.submit(config_path=config)
        file=self.root/f'runs/p1/v1/{run_id}/metadata/tune.json'
        data=read_json(file); fixture=snapshot(80)
        data.update({k:fixture[k] for k in ('trials','counts','pareto_trial_ids')})
        write_json(file,data)
        # The summary sidecar remains a separate bounded document.
        summary=read_json(file.with_name('tune-summary.json'));summary.update({k:data[k] for k in ('counts','pareto_trial_ids')});write_json(file.with_name('tune-summary.json'),summary)
        before=file.read_bytes()
        meta=json.loads(self.run_cli('tune','show',run_id,'--summary','--json').stdout)
        self.assertNotIn('trials',meta)
        page=json.loads(self.run_cli('tune','trials',run_id,'--page','2','--page-size','10','--json').stdout)
        self.assertEqual(page['page'],2);self.assertEqual(len(page['trials']),10)
        row=json.loads(self.run_cli('tune','trial',run_id,'t0012','--json').stdout)
        self.assertEqual(len(row['trial']['history']),100)
        chart=json.loads(self.run_cli('tune','charts',run_id,'--metric','score','--json').stdout)
        self.assertIn('analytics',chart)
        self.assertEqual(file.read_bytes(),before)
        self.assertNotEqual(self.run_cli('tune','trials',run_id,'--page-size','101',check=False).returncode,0)
