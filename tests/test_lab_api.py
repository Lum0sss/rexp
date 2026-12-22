"""Local-only lab API/broker tests. No SSH or accelerator hardware required."""
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from rexp.core.config import init_platform, load_nodes_config, load_platform_config
from rexp.core.state_store import StateStore
from rexp.server import lab, lab_client, lab_queue, services
from rexp.core.storage import save_checkpoint
from rexp.server.http_api import NodeApi
from rexp.server.http_api import make_server
from rexp.server.scheduler import Scheduler

CONFIG = 'name: test\ndescription: 验证实验室权限与本机调度\ntotal_samples: 4\nresources:\n  gpu_count: 0\n  cpu_cores: 1\n  ram_gb: 1\n'
SOURCE = 'class Experiment:\n def __init__(self,c,ctx): pass\n def setup(self,ctx): pass\n def run(self,ctx): ctx.report_progress(4)\n'


@unittest.skipUnless(hasattr(socket,'AF_UNIX') and hasattr(os,'getuid'),'requires POSIX')
class LabApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.paths = init_platform(Path(self.temp.name)/'root')
        self.socket = str(Path(self.temp.name)/'node.sock')
        self.registration = lab.initialize(self.paths,self.socket)
        self.uid = os.getuid()
        self.run = lab.submit_sources(self.paths,self.uid,{'project':'example','config':CONFIG,
            'files':{'experiment/experiment.py':base64.b64encode(SOURCE.encode()).decode()}})
    def store(self):
        store=StateStore(self.paths);self.addCleanup(store.close);return store
    def test_owner_comes_from_peer_identity_not_client_claim(self):
        self.assertEqual(self.run['owner_uid'],self.uid)
        with self.assertRaises(PermissionError):
            lab.owned_run(self.paths,self.run['run_id'],self.uid+1)
        with self.assertRaises(PermissionError):
            lab.local_call(self.paths,self.uid+1,{'operation':'run','run_id':self.run['run_id'],'action':'cancel','uid':self.uid,'body':{'confirmRunId':self.run['run_id']}})
    def test_no_priority_or_foreign_mutation_over_member_broker(self):
        for op in ('priority','set_priority','sql'):
            with self.assertRaises(PermissionError):
                lab.local_call(self.paths,self.uid,{'operation':op})
        with self.assertRaises(PermissionError):
            lab.manage_run(self.paths,self.run['run_id'],'priority',{'priority':-10},self.uid)
        self.assertEqual(self.store().get_run(self.run['run_id'])['priority'],0)
    def test_priority_admin_api_and_scheduler_order(self):
        store=self.store();lab.set_priority(self.paths,self.run['run_id'],-5)
        second={**self.run,'run_id':'run_002','priority':-10};store.add_run(second)
        store.set_platform_status('RUNNING',scheduler_pid=os.getpid())
        cfg=load_nodes_config(self.paths);store.upsert_node(node_id=cfg.node_id,cpu_cores=8,ram_gb=32,gpu_count=0)
        store.set_env_cache('default',python=sys.executable,cuda_available=0)
        scheduler=Scheduler(self.paths,store);order=[]
        with mock.patch.object(scheduler,'_start_run',side_effect=lambda run,*_:order.append(run['run_id'])):
            scheduler._dispatch(cfg,load_platform_config(self.paths))
        self.assertEqual(order,['run_002'])
    def test_source_snapshot_and_retry_preserve_owner_and_priority(self):
        record=self.store().get_run(self.run['run_id'])
        protected=self.paths.internal_dir()/'sources'/record['run_id']/'experiment/experiment.py'
        runtime=Path(record['source_directory'])/'experiment/experiment.py'
        self.assertEqual(protected.read_text(),runtime.read_text())
        runtime.chmod(0o644);runtime.write_text('changed during execution')
        self.assertEqual(protected.read_text(),SOURCE)
        self.store().update_run(record['run_id'],status='FAILED',priority=-3)
        with mock.patch('rexp.server.services.environment_snapshot',return_value={}):
            result=lab.manage_run(self.paths,record['run_id'],'retry',{},self.uid)
        self.assertEqual(result['owner_uid'],self.uid)
        self.assertEqual(result['priority'],-3)
        self.assertEqual((Path(result['source_directory'])/'experiment/experiment.py').read_text(),SOURCE)
    def test_rejects_source_traversal(self):
        for name in ('../escape.py','/tmp/escape.py','a\\b.py'):
            with self.assertRaises(ValueError):
                lab.submit_sources(self.paths,self.uid,{'project':'x','config':CONFIG,'files':{'experiment/experiment.py':'',name:''}})
    def test_cancellation_requires_confirmation_even_for_owner(self):
        with self.assertRaises(ValueError):lab.manage_run(self.paths,self.run['run_id'],'cancel',{},self.uid)
        result=lab.manage_run(self.paths,self.run['run_id'],'cancel',{'confirmRunId':self.run['run_id']},self.uid)
        self.assertEqual(result['status'],'CANCELLED')
    def test_yield_intent_rolls_back_if_pause_is_rejected(self):
        with self.assertRaises(ValueError):lab.manage_run(self.paths,self.run['run_id'],'yield',{},self.uid)
        self.assertEqual(self.store().get_run(self.run['run_id'])['yield_resume'],0)
    def test_manual_pause_not_automatically_resumed(self):
        store=self.store();store.update_run(self.run['run_id'],status='PAUSED',yield_resume=0)
        with mock.patch('rexp.server.services.resume_run') as resume:
            lab.resume_yielded(self.paths)
        resume.assert_not_called()
        directory = self.paths.run_dir_for(self.run)
        save_checkpoint(directory, 2, {"n": 2})
        original_order=store.get_run(self.run['run_id'])['queue_order']
        store.update_run(self.run['run_id'],yield_resume=1)
        self.assertTrue(lab.resume_yielded(self.paths))
        run = store.get_run(self.run['run_id'])
        self.assertEqual((run['status'], run['yield_resume'], run['queue_order']), ('PENDING', 0, original_order))

    def gpu_node(self, store, cards=2):
        cfg = load_nodes_config(self.paths)
        devices = [{"index": n, "memory_mb": 11000, "uuid": f"GPU-test-{n}"} for n in range(cards)]
        store.upsert_node(node_id=cfg.node_id, cpu_cores=8, ram_gb=32, gpu_count=cards,
                          gpu_name="NVIDIA", gpu_devices=json.dumps(devices))
        store.set_env_cache('default', python=sys.executable, cuda_available=1)
        store.set_platform_status('RUNNING', scheduler_pid=os.getpid())
        return cfg, load_platform_config(self.paths)

    def gpu_run(self, store, index, count, priority, *, ids=None, gpu_model=None, **fields):
        snapshot = CONFIG.replace('gpu_count: 0', f'gpu_count: {count}')
        if ids:
            snapshot += f'  gpu_ids: {ids}\n'
        if gpu_model:
            snapshot += f'  gpu_model: "{gpu_model}"\n'
        run_id = f'run_{index:03d}'
        store.add_run({**self.run, 'run_id': run_id, 'priority': priority,
                       'config_snapshot': snapshot, 'resources': json.dumps(
                           {"gpu_count": count, "gpu_ids": ids, "gpu_model": gpu_model, "cpu_cores": 1, "ram_gb": 1}), **fields})
        return run_id

    def test_large_run_reserves_compatible_fragment_and_backfills_other_cards(self):
        store = self.store()
        cfg, pcfg = self.gpu_node(store, 3)
        store.update_run(self.run['run_id'], status='COMPLETED')
        holder = self.gpu_run(store, 2, 1, 0, status='RUNNING', allocated_gpu_ids='[1]')
        dual = self.gpu_run(store, 3, 2, -1, ids=[0, 1])
        impossible = self.gpu_run(store, 4, 2, -2, ids=[1, 9])
        lower = self.gpu_run(store, 5, 1, 0)
        scheduler = Scheduler(self.paths, store)
        with mock.patch.object(scheduler,'_start_run') as start:
            scheduler._dispatch(cfg, pcfg)
            (run, _, _, _, devices), _ = start.call_args
            self.assertEqual((run['run_id'], devices), (lower, [2]))
            page = lab_queue.queue_page(store, page_size=2)
            self.assertEqual([(row['run_id'], row['reserved_gpu_ids']) for row in page['runs']],
                             [(impossible, []), (dual, [0])])
            self.assertEqual(page['total'], 3)
            store.update_run(holder, status='COMPLETED')
            scheduler._dispatch(cfg, pcfg)
            self.assertEqual((start.call_args.args[0]['run_id'],start.call_args.args[-1]), (dual, [0, 1]))

    def test_confirmed_target_waits_then_cancel_requeues_displaced_run_in_original_order(self):
        store = self.store()
        cfg, pcfg = self.gpu_node(store)
        holder = self.gpu_run(store, 2, 1, 0, status='RUNNING', pid=os.getpid(), allocated_gpu_ids='[1]')
        later = self.gpu_run(store, 3, 1, 0)
        target = self.gpu_run(store, 4, 2, -2)
        store.update_run(self.run['run_id'], status='COMPLETED')
        directory = self.paths.run_dir(self.run["project"], self.run["version"], holder, owner_name=self.run["owner_name"])
        (directory / 'logs').mkdir(parents=True)
        save_checkpoint(directory, 2, {"n": 2})
        original_order = store.get_run(holder)['queue_order']
        preview = lab_queue.priority_run(self.paths, target)
        self.assertEqual(preview['gpu_ids'], [0, 1])
        self.assertEqual(preview['pause'], [{'run_id': holder, 'pid': os.getpid()}])
        self.assertEqual(store.get_run(holder)['status'], 'RUNNING')
        with self.assertRaises(ValueError):
            lab_queue.priority_run(self.paths, target, {**preview,'gpu_ids':[0]})
        lab_queue.priority_run(self.paths, target, preview)
        scheduler = Scheduler(self.paths, store)
        with mock.patch.object(scheduler,'_start_run') as start:
            scheduler._dispatch(cfg, pcfg)
            start.assert_not_called()
            self.assertTrue((directory/'logs'/'pause.request').exists())
            self.assertEqual(store.get_run(holder)['status'], 'PAUSING')
            self.assertEqual(store.lab_dispatch_state()[1], {target:[0]})
            store.update_run(holder, status='PAUSED', pid=None)
            with self.assertRaisesRegex(ValueError, 'priority experiment'):
                services.resume_run(self.paths, holder)
            scheduler._dispatch(cfg, pcfg)
            self.assertEqual(start.call_args.args[0]['run_id'], target)
            (self.paths.run_dir(self.run['project'],self.run['version'],target,owner_name=self.run['owner_name']) / 'logs').mkdir(parents=True)
            store.update_run(target,status='RUNNING')
            services.cancel_run(self.paths, target)
            scheduler._dispatch(cfg, pcfg)
            self.assertEqual(start.call_args.args[0]['run_id'], holder)
            resumed = store.get_run(holder)
            self.assertEqual((resumed['status'], resumed['queue_order'], resumed['progress']), ('PENDING', original_order, 2))
            self.assertEqual(store.get_run(later)['status'], 'PENDING')
            self.assertIsNone(store.lab_dispatch_state()[0])

    def test_external_gpu_occupancy_skips_busy_cards_and_blocks_priority_preemption(self):
        store = self.store()
        cfg, pcfg = self.gpu_node(store, 2)
        store.update_run(self.run['run_id'], status='COMPLETED')
        job1 = self.gpu_run(store, 2, 1, 0)
        job2 = self.gpu_run(store, 3, 2, -1)
        scheduler = Scheduler(self.paths, store)
        external = {0: {'index': 0, 'users': ['bob'], 'summary': 'bob, 18.0/24.0 GiB'}}
        with mock.patch.object(scheduler, '_external_occupancy', return_value=external), \
                mock.patch.object(scheduler, '_start_run') as start:
            scheduler._dispatch(cfg, pcfg)
            # job2 needs 2 GPUs, GPU 0 is externally occupied -> job2 waits and reserves GPU 1,
            # so job1 also cannot steal GPU 1 while job2 is higher priority.
            start.assert_not_called()
            w2 = store.get_run(job2)
            self.assertEqual(w2['status'], 'WAITING_FOR_RESOURCE')
            self.assertIn('externally occupied: GPU 0 (bob, 18.0/24.0 GiB)', w2['wait_reason'])
            # Member view preserves external occupancy while hiding other platform run IDs.
            sanitized = lab.member_run({
                'wait_reason': 'need 2 free GPU(s); reserved by GPU 1: run_099; externally occupied: GPU 0 (bob, 18.0/24.0 GiB)'
            })
            self.assertNotIn('run_099', sanitized['wait_reason'])
            self.assertIn('externally occupied: GPU 0 (bob, 18.0/24.0 GiB)', sanitized['wait_reason'])
        # When job2 is cancelled, job1 can run on the genuinely idle GPU 1, skipping GPU 0.
        store.update_run(job2, status='CANCELLED')
        with mock.patch.object(scheduler, '_external_occupancy', return_value=external), \
                mock.patch.object(scheduler, '_start_run') as start:
            scheduler._dispatch(cfg, pcfg)
            self.assertEqual((start.call_args.args[0]['run_id'], start.call_args.args[-1]), (job1, [1]))
        # Priority preview must refuse to preempt externally occupied GPU 0 for a 2-GPU job.
        job3 = self.gpu_run(store, 4, 2, -2)
        with mock.patch('rexp.server.scheduler.Scheduler._external_occupancy', return_value=external):
            with self.assertRaisesRegex(ValueError, 'external processes'):
                lab_queue.priority_run(self.paths, job3)

    def test_gpu_model_matching_heterogeneous_reservation_and_backfill(self):
        from rexp.core.device_policy import device_matches_model
        self.assertTrue(device_matches_model({'name': 'NVIDIA GeForce RTX 4090'}, 'RTX 4090'))
        self.assertFalse(device_matches_model({'name': 'NVIDIA GeForce RTX 4090D'}, 'RTX 4090'))
        self.assertTrue(device_matches_model({'name': 'NVIDIA A100-SXM4-80GB'}, 'A100'))

        store = self.store()
        cfg = load_nodes_config(self.paths)
        devices = [
            {"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_mb": 24576, "uuid": "GPU-4090-0"},
            {"index": 1, "name": "NVIDIA GeForce RTX 4090", "memory_mb": 24576, "uuid": "GPU-4090-1"},
            {"index": 2, "name": "NVIDIA GeForce RTX 3090", "memory_mb": 24576, "uuid": "GPU-3090-2"},
            {"index": 3, "name": "NVIDIA GeForce RTX 3090", "memory_mb": 24576, "uuid": "GPU-3090-3"},
        ]
        store.upsert_node(node_id=cfg.node_id, cpu_cores=16, ram_gb=64, gpu_count=4,
                          gpu_name="NVIDIA GeForce RTX 4090", gpu_devices=json.dumps(devices))
        store.set_env_cache('default', python=sys.executable, cuda_available=1)
        store.set_platform_status('RUNNING', scheduler_pid=os.getpid())
        pcfg = load_platform_config(self.paths)
        store.update_run(self.run['run_id'], status='COMPLETED')

        # Card 0 (4090) is running; dual-4090 waits and reserves card 1; single-3090 backfills card 2; H100 waits without reserving.
        holder = self.gpu_run(store, 2, 1, 0, status='RUNNING', pid=os.getpid(), allocated_gpu_ids='[0]')
        dual_4090 = self.gpu_run(store, 3, 2, -1, gpu_model='RTX 4090')
        missing_h100 = self.gpu_run(store, 4, 1, -2, gpu_model='H100')
        single_3090 = self.gpu_run(store, 5, 1, 0, gpu_model='RTX 3090')

        scheduler = Scheduler(self.paths, store)
        with mock.patch.object(scheduler, '_start_run') as start:
            scheduler._dispatch(cfg, pcfg)
            self.assertEqual((start.call_args.args[0]['run_id'], start.call_args.args[-1]), (single_3090, [2]))

        page = lab_queue.queue_page(store, page_size=10)
        by_id = {row['run_id']: row for row in page['runs']}
        self.assertEqual(by_id[missing_h100]['requested_gpu_model'], 'H100')
        self.assertEqual(by_id[missing_h100]['reserved_gpu_ids'], [])
        self.assertIn("matching 'H100'", by_id[missing_h100]['wait_reason'])
        self.assertEqual(by_id[dual_4090]['requested_gpu_model'], 'RTX 4090')
        self.assertEqual(by_id[dual_4090]['reserved_gpu_ids'], [1])

        # Priority preview for dual_4090 targets only 4090 cards [0, 1] and pauses holder on card 0.
        directory = self.paths.run_dir(self.run["project"], self.run["version"], holder, owner_name=self.run["owner_name"])
        (directory / 'logs').mkdir(parents=True)
        save_checkpoint(directory, 1, {"n": 1})
        preview = lab_queue.priority_run(self.paths, dual_4090)
        self.assertEqual(sorted(preview['gpu_ids']), [0, 1])
        self.assertEqual(preview['pause'], [{'run_id': holder, 'pid': os.getpid()}])

    def test_member_scope_applies_to_history_queue_counts_and_detail(self):
        store = self.store()
        name = self.run['owner_name']
        store.update_run(self.run['run_id'], wait_reason='need 1 free GPUs; reserved by GPU 0: run_002')
        store.add_run({**self.run, 'run_id':'run_002', 'owner_name':'replaced-account', 'priority':-5})
        api = NodeApi(self.paths)
        query = {'owner_uid':str(self.uid), 'owner_name':name}
        broker = lab.local_call(self.paths,self.uid,{'operation':'runs'})
        self.assertEqual(broker['total'], 1)
        for endpoint in ('runs', 'queue'):
            data = api.dispatch('GET', '/api/v1/'+endpoint, query, {})
            self.assertEqual(data['total'], 1)
            self.assertEqual(data['runs'][0]['wait_reason'], 'need 1 free GPUs')
        detail=api.dispatch('GET', '/api/v1/runs/'+self.run['run_id'], query, {})
        self.assertNotIn('run_002', detail['wait_reason'])
        summary=api.dispatch('GET', '/api/v1/status', query, {})
        self.assertEqual(sum(summary['runs_by_status'].values()), 1)
        for path in ('runs/run_002','runs/run_002/logs','runs/run_002/storage','tune/run_002/charts'):
            with self.assertRaisesRegex(Exception,'Only your own'):
                api.dispatch('GET','/api/v1/'+path,query,{})

    def test_worker_cannot_escalate_or_touch_other_runs(self):
        store=self.store();store._execute('INSERT INTO lab_workers VALUES(?,?,?)',(self.run['run_id'],hashlib.sha256(b'worker').hexdigest(),self.uid))
        for method,args,kwargs in [('update_run',[self.run['run_id']],{'priority':-50}),('get_run',['run_999'],{}),('set_tune_yield',[self.run['run_id'],False],{})]:
            with self.assertRaises(PermissionError):lab.worker_call(self.paths,self.uid,{'token':'worker','method':method,'args':args,'kwargs':kwargs})
        lab.worker_call(self.paths,self.uid,{'token':'worker','method':'update_run','args':[self.run['run_id']],'kwargs':{'progress':2}})
        self.assertEqual(store.get_run(self.run['run_id'])['progress'],2)
        with self.assertRaises(PermissionError):lab.worker_call(self.paths,self.uid+1,{'token':'worker','method':'get_run','args':[self.run['run_id']]})
    def test_trial_lease_rejects_forged_process_and_terminal_worker_cannot_resurrect(self):
        store=self.store()
        store._execute('INSERT INTO lab_workers VALUES(?,?,?)',(self.run['run_id'],hashlib.sha256(b'worker').hexdigest(),self.uid))
        store.update_run(self.run['run_id'],status='RUNNING',pid=os.getpid())
        value={'token':'worker','method':'request_trial','args':['lease',self.run['run_id'],'trial',123456,os.getpid(),{}]}
        with self.assertRaisesRegex(PermissionError,'PID'):
            lab.worker_call(self.paths,self.uid,value,peer_pid=os.getpid())
        store.update_run(self.run['run_id'],status='COMPLETED')
        lab.worker_call(self.paths,self.uid,{'token':'worker','method':'update_run','args':[self.run['run_id']],'kwargs':{'status':'RUNNING'}})
        self.assertEqual(store.get_run(self.run['run_id'])['status'],'COMPLETED')

    @unittest.skipUnless(sys.platform == 'darwin' or hasattr(socket,'SO_PEERCRED'),'peer credentials required')
    def test_unix_socket_auth_and_worker_store(self):
        broker=lab.start_broker(self.paths)
        self.addCleanup(broker.server_close);self.addCleanup(broker.shutdown)
        self.assertEqual(lab_client.request(self.socket,'identity')['uid'],self.uid)
        with self.assertRaises(RuntimeError):lab_client.request(self.socket,'priority',uid=0)
        env={};lab.execution_options(self.paths,self.run,env)
        script = """from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.lab_client import WorkerStore
import sys
proxy=StateStore(Paths(sys.argv[1]))
assert isinstance(proxy,WorkerStore)
assert proxy.get_run(sys.argv[2])['owner_uid']==int(sys.argv[3])
proxy.update_run(sys.argv[2],progress=3)
"""
        subprocess.run([sys.executable,'-c',script,str(self.paths.root),self.run['run_id'],str(self.uid)],
                       env={**os.environ,**env},check=True,timeout=10)
        self.assertEqual(self.store().get_run(self.run['run_id'])['progress'],3)

        # Verify direct top-level `rexp <cmd>` (no `lab` prefix) routes over the local socket.
        from typer.testing import CliRunner
        from rexp.cli.main import app as cli_app
        runner = CliRunner()
        help_res = runner.invoke(cli_app, ['--help'])
        self.assertEqual(help_res.exit_code, 0)
        self.assertIn('connect', help_res.stdout)
        self.assertNotIn('│ lab ', help_res.stdout)

        proj_dir = Path(self.temp.name) / 'top_cli_demo'
        (proj_dir / 'experiment').mkdir(parents=True)
        (proj_dir / 'configs').mkdir(parents=True)
        (proj_dir / 'experiment' / 'experiment.py').write_text('class Experiment:\n    pass\n', encoding='utf-8')
        cfg_path = proj_dir / 'configs' / 'smoke.yaml'
        cfg_path.write_text(CONFIG, encoding='utf-8')

        with mock.patch.dict(os.environ, {'REXP_LAB_SOCKET': self.socket}):
            info_out = json.loads(runner.invoke(cli_app, ['info']).stdout)
            self.assertEqual(info_out['node_instance_id'], lab.settings(self.paths)['node_instance_id'])
            sub_out = json.loads(runner.invoke(cli_app, ['submit', '--project-dir', str(proj_dir), '--config', str(cfg_path)]).stdout)
            self.assertEqual(sub_out['project'], 'top_cli_demo')
            runs_out = json.loads(runner.invoke(cli_app, ['runs']).stdout)
            self.assertGreaterEqual(runs_out['total'], 2)
            queue_out = json.loads(runner.invoke(cli_app, ['queue']).stdout)
            self.assertGreaterEqual(queue_out['total'], 1)
            show_out = json.loads(runner.invoke(cli_app, ['run', 'show', sub_out['run_id']]).stdout)
            self.assertEqual(show_out['run_id'], sub_out['run_id'])
            cancel_out = json.loads(runner.invoke(cli_app, ['run', 'cancel', sub_out['run_id'], '--yes']).stdout)
            self.assertEqual(cancel_out['status'], 'CANCELLED')

    def test_worker_store_retries_transient_disconnect_but_not_permission_error(self):
        attempts = {'count': 0}

        def flaky_request(sock, op, **kwargs):
            attempts['count'] += 1
            if attempts['count'] < 3:
                raise ConnectionRefusedError('broker restarting')
            return {'run_id': self.run['run_id']}

        with mock.patch.dict(os.environ, {'REXP_LAB_WORKER_SOCKET': self.socket, 'REXP_LAB_WORKER_TOKEN': 'secret'}), \
                mock.patch('rexp.server.lab_client.request', side_effect=flaky_request):
            worker = lab_client.WorkerStore(self.paths, max_wait_seconds=2.0, initial_delay=0.01, max_delay=0.02)
            self.assertEqual(worker.get_run(self.run['run_id'])['run_id'], self.run['run_id'])
        self.assertEqual(attempts['count'], 3)

        attempts['count'] = 0

        def denied_request(sock, op, **kwargs):
            attempts['count'] += 1
            raise RuntimeError('Worker cannot change allocation, owner or priority')

        with mock.patch.dict(os.environ, {'REXP_LAB_WORKER_SOCKET': self.socket, 'REXP_LAB_WORKER_TOKEN': 'secret'}), \
                mock.patch('rexp.server.lab_client.request', side_effect=denied_request):
            worker = lab_client.WorkerStore(self.paths, max_wait_seconds=2.0, initial_delay=0.01)
            with self.assertRaises(RuntimeError):
                worker.update_run(self.run['run_id'], priority=-10)
        self.assertEqual(attempts['count'], 1)

    def test_embedded_scheduler_controller_runs_in_daemon_and_stops_cleanly(self):
        self.store().update_run(self.run['run_id'], status='COMPLETED')
        controller = lab.EmbeddedSchedulerController(self.paths)
        api = NodeApi(self.paths, scheduler_controller=controller)
        try:
            info = api.dispatch('GET', '/api/v1/info', {}, {})
            self.assertEqual(info['daemon_mode'], 'single-daemon')
            self.assertIn('embedded-scheduler', info['capabilities'])

            started = api.dispatch('POST', '/api/v1/scheduler', {}, {'action': 'start'})
            self.assertEqual(started['mode'], 'embedded')
            self.assertEqual(started['pid'], os.getpid())
            deadline = time.time() + 5
            while time.time() < deadline:
                state = api.dispatch('GET', '/api/v1/scheduler', {}, {})
                if state['alive'] and state.get('embedded'):
                    break
                time.sleep(0.05)
            self.assertTrue(state['alive'])
            self.assertTrue(state['embedded'])

            stopped = api.dispatch('POST', '/api/v1/scheduler', {}, {
                'action': 'stop',
                'confirmNodeId': lab.settings(self.paths)['node_instance_id'],
            })
            self.assertEqual(stopped['requested'], 'stop')
            self.assertEqual(stopped['mode'], 'embedded')
            controller.shutdown(timeout=10.0)
            final = api.dispatch('GET', '/api/v1/scheduler', {}, {})
            self.assertFalse(final['embedded'])
            self.assertFalse(final['alive'])
            self.assertIsNone(final['pid'])
            self.assertEqual(final['status'], 'OFF')

            # Restarting the embedded scheduler after a clean stop must actually start a new thread.
            restarted = api.dispatch('POST', '/api/v1/scheduler', {}, {'action': 'start'})
            self.assertEqual(restarted['mode'], 'embedded')
            self.assertEqual(restarted['requested'], 'start')
            deadline = time.time() + 5
            while time.time() < deadline:
                state2 = api.dispatch('GET', '/api/v1/scheduler', {}, {})
                if state2['alive'] and state2.get('embedded'):
                    break
                time.sleep(0.05)
            self.assertTrue(state2['alive'])
            self.assertTrue(state2['embedded'])
        finally:
            controller.shutdown(timeout=10.0)

    def test_storage_roots_member_broker_views_and_versioned_submit(self):
        nas_dir = Path(self.temp.name) / 'nas_models'
        nas_dir.mkdir()
        storage = lab.set_shared_root(self.paths, 'nas_models', str(nas_dir))
        self.assertEqual(len(storage['shared_roots']), 1)
        self.assertEqual(storage['shared_roots'][0]['name'], 'nas_models')
        self.assertEqual(storage['shared_roots'][0]['path'], str(nas_dir))
        self.assertTrue(storage['shared_roots'][0]['exists'])
        self.assertIn('disk', storage['shared_roots'][0])

        api = NodeApi(self.paths)
        info = api.dispatch('GET', '/api/v1/info', {}, {})
        self.assertEqual(info['storage']['shared_roots'][0]['name'], 'nas_models')
        assets_http = api.dispatch('GET', '/api/v1/assets', {}, {})
        self.assertEqual(assets_http['storage']['shared_roots'][0]['path'], str(nas_dir))

        facts = lab.local_call(self.paths, self.uid, {'operation': 'facts'})
        self.assertEqual(facts['storage']['shared_roots'][0]['name'], 'nas_models')
        assets_member = lab.local_call(self.paths, self.uid, {'operation': 'assets'})
        self.assertIn('models', assets_member)
        self.assertIn('datasets', assets_member)
        queue_member = lab.local_call(self.paths, self.uid, {'operation': 'queue'})
        self.assertEqual(queue_member['total'], 1)
        tune_member = lab.local_call(self.paths, self.uid, {'operation': 'tune'})
        self.assertIn('searches', tune_member)
        with mock.patch('rexp.server.resource_snapshot.resource_snapshot', return_value={'gpus': [], 'processes': []}):
            res_member = lab.local_call(self.paths, self.uid, {'operation': 'resources'})
            self.assertEqual(res_member['gpus'], [])

        # Submit with explicit version v2 instead of hardcoded v1 and verify per-user run directory layout.
        rec = lab.local_call(self.paths, self.uid, {
            'operation': 'submit',
            'project': 'demo',
            'version': 'v2',
            'config': CONFIG,
            'files': {'experiment/experiment.py': base64.b64encode(b'pass').decode()},
        })
        self.assertEqual(rec['version'], 'v2')
        expected_dir = self.paths.runs_dir() / rec['owner_name'] / 'demo' / 'v2' / rec['run_id']
        self.assertEqual(self.paths.run_dir_for(rec), expected_dir)
        self.assertTrue((expected_dir / 'metadata' / 'source' / 'experiment' / 'experiment.py').is_file())
        # Legacy flat run directories without owner subdir still resolve cleanly for backwards compatibility.
        legacy_run = {**rec, 'run_id': 'run_999'}
        legacy_dir = self.paths.runs_dir() / 'demo' / 'v2' / 'run_999'
        legacy_dir.mkdir(parents=True)
        self.assertEqual(self.paths.run_dir_for(legacy_run), legacy_dir)

        # Remove shared root cleanly.
        after = lab.remove_shared_root(self.paths, 'nas_models')
        self.assertEqual(after['shared_roots'], [])

    def test_shared_environment_promote_failure_tail_and_run_results_file(self):
        # 1. Member registers u<UID>_llada, admin promotes it to shared 'llada'.
        res = lab.local_call(self.paths, self.uid, {
            'operation': 'environment',
            'name': 'llada',
            'python': sys.executable,
            'description': 'LLaDA env',
        })
        self.assertEqual(res['name'], f'u{self.uid}_llada')
        promoted = lab.promote_environment(self.paths, res['name'])
        self.assertEqual(promoted['name'], 'llada')
        self.assertTrue(promoted['shared'])
        self.assertIsNone(lab.environment_owner(self.paths, 'llada'))

        # Another member (different UID) can now see 'llada' in facts.
        facts_other = lab.local_call(self.paths, self.uid + 99, {'operation': 'facts'})
        names = [e['name'] for e in facts_other['environments']]
        self.assertIn('llada', names)
        self.assertNotIn(res['name'], names)

        # 2. Failure tail extraction captures runner.err when process dies unexpectedly.
        run_dir = self.paths.run_dir_for(self.run)
        (run_dir / 'logs').mkdir(parents=True, exist_ok=True)
        (run_dir / 'logs' / 'runner.err').write_text('RuntimeError: CUDA out of memory\n', encoding='utf-8')
        store = self.store()
        store.update_run(self.run['run_id'], status='RUNNING', pid=999999)
        sched = Scheduler(self.paths, store)
        with mock.patch('rexp.server.scheduler.is_process_alive', return_value=False):
            sched._monitor_running(load_platform_config(self.paths))
        failed = store.get_run(self.run['run_id'])
        self.assertEqual(failed['status'], 'FAILED')
        self.assertIn('CUDA out of memory', failed['error_message'])

        # 3. run_results & run_read_file read structured evaluation/analysis outputs safely and block traversal.
        (run_dir / 'evaluation').mkdir(parents=True, exist_ok=True)
        (run_dir / 'analysis').mkdir(parents=True, exist_ok=True)
        (run_dir / 'artifacts').mkdir(parents=True, exist_ok=True)
        (run_dir / 'evaluation' / 'metrics.json').write_text('{"strict_acc": 0.75}', encoding='utf-8')
        (run_dir / 'analysis' / 'summary.md').write_text('# Summary\nGood run.\n', encoding='utf-8')
        (run_dir / 'artifacts' / 'pred.bin').write_bytes(b'\x00\x01\x02')

        results = services.run_results(self.paths, self.run['run_id'])
        self.assertEqual(results['evaluation_results'], {'strict_acc': 0.75})
        self.assertIn('analysis/summary.md', results['analysis_summaries'])
        self.assertIn('artifacts/pred.bin', [f['path'] for f in results['files']])

        read_md = services.run_read_file(self.paths, self.run['run_id'], 'analysis/summary.md')
        self.assertIn('Good run.', read_md['text'])
        with self.assertRaises(ValueError):
            services.run_read_file(self.paths, self.run['run_id'], '../escape.txt')
        with self.assertRaises(ValueError):
            services.run_read_file(self.paths, self.run['run_id'], 'artifacts/pred.bin')

    def test_tar_gz_source_snapshot_weight_rejection_disk_stats_and_low_disk_guard(self):
        from collections import namedtuple
        DiskUsage = namedtuple('DiskUsage', ['total', 'used', 'free'])

        # 1. tar.gz packing supports larger tokenizer/calibration files (>8 MiB) while rejecting model weights.
        proj = Path(self.temp.name) / 'tar_proj'
        (proj / 'experiment').mkdir(parents=True)
        (proj / 'configs').mkdir(parents=True)
        (proj / 'experiment' / 'experiment.py').write_text('class Experiment:\n    pass\n', encoding='utf-8')
        # 10 MiB compressible calibration JSON (> old 8 MiB single-file limit, within new 32 MiB limit)
        (proj / 'experiment' / 'calib.json').write_bytes(b'{"x": 1}\n' * (1200 * 1024))
        cfg_file = proj / 'configs' / 'smoke.yaml'
        cfg_file.write_text(CONFIG, encoding='utf-8')

        packed = lab_client.pack_project_sources(proj, cfg_file)
        self.assertIn('archive_tar_gz', packed)
        rec = lab.submit_sources(self.paths, self.uid, packed)
        self.assertTrue((self.paths.run_dir_for(rec) / 'metadata' / 'source' / 'experiment' / 'calib.json').is_file())

        # Weight files (.safetensors / .pt) are rejected immediately during packing.
        (proj / 'experiment' / 'weights.safetensors').write_bytes(b'fake')
        with self.assertRaisesRegex(ValueError, 'weight'):
            lab_client.pack_project_sources(proj, cfg_file)

        # 2. Storage info reports disk free/total and per-user run usage ranking.
        st = lab.storage_info(self.paths, include_user_usage=True)
        self.assertIn('disk', st)
        self.assertGreater(st['disk']['total_gb'], 0)
        self.assertTrue(any(u['owner'] == rec['owner_name'] for u in st['user_usage']))

        # 3. Scheduler pauses new dispatch when free disk drops below min_free_disk_gb.
        store = self.store()
        cfg, pcfg = self.gpu_node(store, cards=0)
        cfg.min_free_disk_gb = 10.0
        sched = Scheduler(self.paths, store)
        low_usage = DiskUsage(100 * 1024 ** 3, 98 * 1024 ** 3, 2 * 1024 ** 3)
        with mock.patch('rexp.server.scheduler.shutil.disk_usage', return_value=low_usage), \
                mock.patch.object(sched, '_resolve_python', return_value=sys.executable):
            decision, _ = sched._check_can_start(rec, cfg, {'cpu_cores': 8, 'ram_gb': 32, 'gpu_count': 0}, pcfg, [])
        self.assertIsNotNone(decision)
        self.assertIn('low disk space', decision[1])

    def test_lab_files_surfaces_stderr_on_failure(self):
        from rexp.server import lab_files
        fake_user = mock.Mock(pw_uid=1001, pw_gid=1001, pw_dir='/tmp', pw_name='alice')
        fake_proc = mock.Mock(returncode=1, stderr='PermissionError: cannot open log\n', stdout='')
        with mock.patch('pwd.getpwuid', return_value=fake_user), \
                mock.patch('os.getuid', return_value=0), \
                mock.patch('os.getgrouplist', return_value=[1001]), \
                mock.patch('subprocess.run', return_value=fake_proc):
            with self.assertRaisesRegex(ValueError, 'PermissionError: cannot open log'):
                lab_files.call(self.paths, {**self.run, 'owner_uid': 1001}, 'logs', lines=50)

    def test_real_local_scheduler_runner_rpc_and_checkpoint_resume(self):
        source = """class Experiment:
 def __init__(self,c,ctx): pass
 def setup(self,ctx): pass
 def run(self,ctx):
  import time
  for n in range(1,101):
   ctx.checkpoint(n,{'n':n})
   time.sleep(.02)
 def resume(self,ctx,checkpoint):
  ctx.report_progress(100)
"""
        run=lab.submit_sources(self.paths,self.uid,{'project':'integration','config':CONFIG.replace('total_samples: 4','total_samples: 100'),
            'files':{'experiment/experiment.py':base64.b64encode(source.encode()).decode()}})
        broker=lab.start_broker(self.paths)
        self.addCleanup(broker.server_close);self.addCleanup(broker.shutdown)
        store=self.store();cfg=load_nodes_config(self.paths);pcfg=load_platform_config(self.paths)
        store.upsert_node(node_id=cfg.node_id,cpu_cores=8,ram_gb=32,gpu_count=0)
        store.set_platform_status('RUNNING',scheduler_pid=os.getpid())
        scheduler=Scheduler(self.paths,store)
        with mock.patch.object(scheduler,'_resolve_python',return_value=sys.executable), \
             mock.patch('rexp.server.scheduler.installed_packages',return_value={}), \
             mock.patch('rexp.server.scheduler.environment_snapshot',return_value={}):
            scheduler._start_run(run,cfg,store.get_node(cfg.node_id),pcfg,[])
            proc=scheduler._procs.get(run['run_id'])
            self.assertIsNotNone(proc,store.get_run(run['run_id']))
            self.addCleanup(lambda:proc.poll() is None and proc.kill())
            deadline=time.monotonic()+8
            while not store.get_run(run['run_id']).get('checkpoint_meta') and time.monotonic()<deadline:time.sleep(.02)
            self.assertTrue(store.get_run(run['run_id']).get('checkpoint_meta'))
            lab.manage_run(self.paths,run['run_id'],'pause',{},self.uid)
            self.assertEqual(proc.wait(timeout=8),0)
            self.assertEqual(store.get_run(run['run_id'])['status'],'PAUSED')
            self.assertEqual(store.get_run(run['run_id'])['yield_resume'],0)
            resumed=lab.manage_run(self.paths,run['run_id'],'resume',{},self.uid)
            scheduler._start_run(resumed,cfg,store.get_node(cfg.node_id),pcfg,[])
            proc2=scheduler._procs[run['run_id']]
            self.addCleanup(lambda:proc2.poll() is None and proc2.kill())
            self.assertEqual(proc2.wait(timeout=8),0)
        final=store.get_run(run['run_id'])
        self.assertEqual(final['status'],'COMPLETED',final.get('error_message'))
        self.assertEqual(final['progress'],100)
        self.assertEqual(final['owner_uid'],self.uid)

    def test_paging_and_filters_are_applied_in_database(self):
        store=self.store()
        for n in range(2,12):store.add_run({**self.run,'run_id':f'run_{n:03d}','owner_uid':self.uid+(n%2)})
        page=store.run_page(page=2,page_size=3,owner_uid=self.uid)
        self.assertEqual(page['total'],6);self.assertEqual(len(page['runs']),3)
        self.assertEqual(len({r['run_id'] for r in page['runs']}),3)
    def test_http_bearer_auth_priority_and_credential_rotation(self):
        server=make_server(self.paths,'127.0.0.1',0)
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        base=f'http://127.0.0.1:{server.server_port}'
        def request(route,token=None,body=None):
            headers={'Authorization':'Bearer '+token} if token else {}
            return urlopen(Request(base+route,data=json.dumps(body).encode() if body is not None else None,headers=headers),timeout=5)
        with self.assertRaises(HTTPError) as error:request('/api/v1/info')
        self.assertEqual(error.exception.code,401)
        token=self.registration['token']
        response=request('/api/v1/info',token)
        self.assertEqual(response.headers['X-REXP-Node'],self.registration['node_instance_id'])
        self.assertEqual(json.load(response)['scheduler_authority'],'node')
        result=json.load(request(f"/api/v1/runs/{self.run['run_id']}/actions/priority",token,{'priority':-2}))
        self.assertEqual(result['priority'],-2)
        lab.rotate_token(self.paths)
        with self.assertRaises(HTTPError) as error:request('/api/v1/info',token)
        self.assertEqual(error.exception.code,401)

    def test_member_home_workspace_auto_create_reuse_symlink_and_tmp_gc(self):
        fake_home = Path(self.temp.name) / 'home_alice'
        fake_home.mkdir(parents=True)
        ws_path = fake_home / 'rexp'
        self.assertFalse(ws_path.exists())

        # Member configures personal workspace (~/rexp inside fake_home) via local broker.
        ws_info = lab.local_call(self.paths, self.uid, {'operation': 'workspace', 'path': str(ws_path)})
        self.assertTrue(ws_info['exists'])
        self.assertTrue((ws_path / 'runs').is_dir())
        self.assertTrue((ws_path / 'tmp' / 'README.txt').is_file())

        # First submission writes outputs under ~/rexp/runs/<project>/<version>/<run_id>.
        rec1 = lab.submit_sources(self.paths, self.uid, {
            'project': 'ws_demo',
            'version': 'v1',
            'config': CONFIG,
            'files': {'experiment/experiment.py': base64.b64encode(SOURCE.encode()).decode()},
        })
        rd1 = self.paths.run_dir_for(rec1)
        self.assertEqual(rd1, ws_path / 'runs' / 'ws_demo' / 'v1' / rec1['run_id'])
        self.assertTrue((rd1 / 'metadata' / 'source' / 'experiment' / 'experiment.py').is_file())

        # Second submission reuses existing ~/rexp without recreating or losing prior runs.
        rec2 = lab.submit_sources(self.paths, self.uid, {
            'project': 'ws_demo',
            'version': 'v1',
            'config': CONFIG,
            'files': {'experiment/experiment.py': base64.b64encode(SOURCE.encode()).decode()},
        })
        self.assertTrue(rd1.is_dir())
        self.assertEqual(self.paths.run_dir_for(rec2), ws_path / 'runs' / 'ws_demo' / 'v1' / rec2['run_id'])

        # Top-level symlink (e.g. ln -s /data/alice/rexp ~/rexp) is followed safely.
        big_disk = Path(self.temp.name) / 'big_data_alice_rexp'
        big_disk.mkdir(parents=True)
        link_entry = fake_home / 'rexp_link'
        link_entry.symlink_to(big_disk)
        lab.local_call(self.paths, self.uid, {'operation': 'workspace', 'path': str(link_entry)})
        rec3 = lab.submit_sources(self.paths, self.uid, {
            'project': 'ws_link',
            'version': 'v1',
            'config': CONFIG,
            'files': {'experiment/experiment.py': base64.b64encode(SOURCE.encode()).decode()},
        })
        self.assertEqual(self.paths.run_dir_for(rec3), big_disk.resolve() / 'runs' / 'ws_link' / 'v1' / rec3['run_id'])

        # 7-day tmp cleanup cleans stale files in member workspace tmp while preserving fresh ones.
        stale_file = big_disk / 'tmp' / 'old_upload.tar.gz'
        fresh_file = big_disk / 'tmp' / 'just_uploaded.tar.gz'
        stale_file.write_bytes(b'old')
        fresh_file.write_bytes(b'new')
        old_ts = time.time() - 8 * 86400
        os.utime(stale_file, (old_ts, old_ts))
        lab.cleanup_tmp_dir(self.paths)
        self.assertFalse(stale_file.exists())
        self.assertTrue(fresh_file.exists())

        # Storage usage aggregates member workspace runs outside PLATFORM_ROOT/runs.
        usage = lab.storage_info(self.paths, include_user_usage=True)['user_usage']
        me_usage = next((u for u in usage if u['owner'] == rec1['owner_name']), None)
        self.assertIsNotNone(me_usage)
        self.assertGreaterEqual(me_usage['runs'], 3)
