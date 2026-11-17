"""MUSA inventory, visibility, environment provenance and real runner admission."""
import contextlib
import io
import json
import os
import sys
import types
from unittest import TestCase, mock

from rexp.core.accelerators import musa_visible_ids, runner_device_environment, search_controller_environment, environment_error
from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.device_policy import device_uuid, policy_snapshot
from rexp.core.paths import Paths
from rexp.core.provenance import ENV_PROBE, environment_snapshot
from rexp.server import node
from rexp.server.scheduler import Scheduler
from tests.helpers import PlatformTestCase

UUID='2784039b-7eb7-ed08-5362-b405783d29a6'
def inventory(index=0, uuid=UUID):
    return {'Index':str(index),'Product Name':'MTT S4000','GPU UUID':uuid,
            'DeviceType':'Physical','FB Memory Usage':{'Total':'49152MiB'}}


class TestMusaDetection(TestCase):
    def probe(self, rows, mask=None):
        payload={'Driver Version':'5.2.0-server','GPU':rows}
        with mock.patch.object(node.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout=json.dumps(payload))), \
             mock.patch.dict(os.environ,{} if mask is None else {'MUSA_VISIBLE_DEVICES':mask},clear=True):
            return node._detect_musa_gpus()

    def test_s4000_inventory_keeps_driver_uuid_memory_and_sparse_indices(self):
        name,count,memory,driver,devices=self.probe([inventory(2),inventory(5,'12345678-1234-1234-1234-123456789abc')])
        self.assertEqual((count,memory,driver),(2,49152,'5.2.0-server'))
        self.assertEqual([d['index'] for d in devices],[2,5])
        self.assertEqual(device_uuid(devices[0]),UUID)
        self.assertIsNone(device_uuid({'uuid':UUID,'backend':'npu'}))
        self.assertIsNone(device_uuid({'uuid':'musa-0','backend':'musa'}))
        self.assertEqual(self.probe([inventory(2),inventory(5)],'5')[-1][0]['index'],5)

    def test_backend_fallback_and_empty_scope_do_not_claim_cuda(self):
        with mock.patch.object(node._platform,'platform',return_value='Linux'), \
             mock.patch.object(node,'_detect_nvidia_gpus',return_value=('',0,0,'',[])), \
             mock.patch.object(node.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout=json.dumps({'GPU':[inventory()]}))), \
             mock.patch.dict(os.environ,{},clear=True):
            self.assertEqual(node.detect_local_node()['accelerator_backend'],'musa')
            with mock.patch.dict(os.environ,{'MUSA_VISIBLE_DEVICES':'-1'}):
                info=node.detect_local_node()
                self.assertEqual(info['accelerator_backend'],'musa');self.assertEqual(info['gpu_count'],0)

    def test_invalid_mask_or_unsupported_partition_never_grants_all_cards(self):
        for mask in ('','-1','all','not-a-device',UUID,'0,0'):
            self.assertEqual(self.probe([inventory()],mask)[1],0,mask)
        row=inventory();row['DeviceType']='MPC'
        self.assertEqual(self.probe([row])[1],0)
        row=inventory();row['FB Memory Usage']['Total']='48GB'
        self.assertEqual(self.probe([row])[1],0)

    def test_environment_probe_distinguishes_musa_from_cuda_and_npu(self):
        torch=types.ModuleType('torch');torch.__version__='2.11.test'
        torch.version=types.SimpleNamespace(cuda=None)
        torch.cuda=types.SimpleNamespace(is_available=lambda:False)
        torch.musa=types.SimpleNamespace(is_available=lambda:True,device_count=lambda:1)
        musa=types.ModuleType('torch_musa');musa.__version__='2.11.test'
        with mock.patch.dict(sys.modules,{'torch':torch,'torch_musa':musa,'torch_npu':None,'transformers':None}):
            direct=environment_snapshot()
            output=io.StringIO()
            with contextlib.redirect_stdout(output):exec(ENV_PROBE,{})
            for info in (direct,json.loads(output.getvalue())):
                self.assertTrue(info['musa_available']);self.assertEqual(info['musa_device_count'],1)
                self.assertFalse(info['cuda_available']);self.assertFalse(info['npu_available'])
                self.assertEqual(info['torch_musa'],'2.11.test')
            torch.musa.is_available=mock.Mock(side_effect=RuntimeError('driver failed'))
            self.assertIn('driver failed',environment_snapshot()['musa_error'])

    def test_masks_are_numeric_and_preserve_container_scope(self):
        hardware={'accelerator_backend':'musa','gpu_devices':[{'index':i,'uuid':UUID} for i in (2,5)]}
        parent={'MUSA_VISIBLE_DEVICES':'5,2','MTHREADS_VISIBLE_DEVICES':'container-id'}
        env=runner_device_environment(hardware,[5],parent)
        self.assertEqual(env['MUSA_VISIBLE_DEVICES'],'5')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'')
        self.assertEqual(env['MTHREADS_VISIBLE_DEVICES'],'container-id')
        self.assertEqual(parent['MUSA_VISIBLE_DEVICES'],'5,2')
        self.assertEqual(runner_device_environment(hardware,[],parent)['MUSA_VISIBLE_DEVICES'],'-1')
        for mask in ('bad',UUID,'','-1','2,2'):
            with self.assertRaises(ValueError):runner_device_environment(hardware,[5],{'MUSA_VISIBLE_DEVICES':mask})
        with self.assertRaises(ValueError):runner_device_environment(hardware,[0],{})
        controller=search_controller_environment(hardware,parent)
        self.assertEqual(controller['MUSA_VISIBLE_DEVICES'],'5,2')
        self.assertEqual(controller['CUDA_VISIBLE_DEVICES'],'')
        self.assertIsNotNone(environment_error({'cuda_available':1},'musa'))
        self.assertIsNone(environment_error({'cuda_available':0,'musa_available':1},'musa'))


class TestMusaPlatform(PlatformTestCase):
    def test_templates_and_cached_capabilities_survive_reopen(self):
        self.run_cli('project','create','musa_check','--template','musa_smoke')
        self.run_cli('project','create','musa_search','--template','ray_tune_musa')
        entry=self.root/'research/musa_search/v1/experiment/trainable.py'
        self.assertIn('torch.musa',entry.read_text())
        store=self.store();self.addCleanup(store.close)
        store.set_env_cache('musa',musa_available=1,musa_device_count=1,torch_musa='2.11.test')
        reopened=self.store()
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.get_env_cache('musa')['musa_device_count'],1)
        payload=json.loads(self.run_cli('tune','list','--json').stdout)
        self.assertIn('musa',payload['accelerator_backends'])

    def test_musa_runner_uses_only_its_allocated_card_and_waits_when_busy(self):
        self.create_project()
        (self.root/'research/p1/v1/experiment/experiment.py').write_text(
            "import os,time\nclass Experiment:\n"
            " def __init__(self,config,ctx):pass\n def setup(self,ctx):pass\n"
            " def run(self,ctx):\n  ctx.artifact('mask.json',{k:os.environ.get(k) for k in ['MUSA_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES']})\n  time.sleep(1)\n")
        cfgpath=self.write_config(**{'experiment.resources.gpu_count':1,'experiment.resources.accelerator_backend':'musa'})
        for _ in range(2):self.run_cli('submit','p1','v1','--config',str(cfgpath))
        store=self.store();self.addCleanup(store.close)
        paths=Paths(self.root);nodes=load_nodes_config(paths);cfg=load_platform_config(paths)
        store.upsert_node(node_id=nodes.node_id,accelerator_backend='musa',gpu_count=1,cpu_cores=8,ram_gb=32,
                          gpu_devices=json.dumps([{'index':2,'uuid':UUID,'backend':'musa','memory_mb':49152}]))
        store.set_env_cache('default',python=sys.executable,cuda_available=0,musa_available=1,musa_device_count=1)
        store.set_platform_status('RUNNING',scheduler_pid=os.getpid())
        scheduler=Scheduler(paths,store)
        def cleanup():
            for proc in scheduler._procs.values():
                if proc.poll() is None:proc.terminate()
                proc.wait(timeout=10)
        self.addCleanup(cleanup)
        scheduler._dispatch(nodes,cfg);scheduler._dispatch(nodes,cfg)
        rows=store.list_runs(newest_first=False)
        self.assertEqual([r['status'] for r in rows],['RUNNING','WAITING_FOR_RESOURCE'])
        self.assertEqual(json.loads(rows[0]['allocated_device_uuids']),[UUID])
        scheduler._procs[rows[0]['run_id']].wait(timeout=15)
        self.assertEqual(json.loads((self.root/'runs/p1/v1'/rows[0]['run_id']/'artifacts/mask.json').read_text()),
                         {'MUSA_VISIBLE_DEVICES':'2','CUDA_VISIBLE_DEVICES':''})
        scheduler._release_finished_allocations()
        for fields in ({'musa_available':0},{'musa_available':1,'musa_device_count':0}):
            store.set_env_cache('default',python=sys.executable,cuda_available=1,**fields)
            scheduler._dispatch(nodes,cfg)
            self.assertEqual(store.get_run(rows[1]['run_id'])['status'],'WAITING_FOR_RESOURCE')
