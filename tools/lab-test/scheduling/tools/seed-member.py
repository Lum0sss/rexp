"""Run as the actual member. Never forge a UID or modify Platform's database."""
import argparse
import json
import os
from pathlib import Path
import pwd
import time
import yaml
from rexp.server.lab_client import request, submit

parser = argparse.ArgumentParser()
parser.add_argument('phase', choices=['smoke', 'long'])
parser.add_argument('--slot', type=int, choices=[1, 2, 3, 4])
args = parser.parse_args()
user = pwd.getpwuid(os.getuid()).pw_name
if user not in ('rexp-test-a', 'rexp-test-b') or os.geteuid() == 0:
    raise SystemExit('Run under a real test member account')
project = Path(__file__).resolve().parents[1]
(project / 'configs').mkdir(exist_ok=True)
socket = '/run/rexp-lab-test/control.sock'
environment = f'u{os.getuid()}_scheduling-test'
request(socket, 'environment', name='scheduling-test',
        python='/opt/rexp-lab-test/gpu-test-env/bin/python',
        description='只读共享测试环境的成员独立登记；真实 CUDA 运算；不修改原实验环境')
manifest_path = project / 'submitted-runs.json'
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

def enqueue(label, gpu_count, gpu_ids=None, seconds=7200):
    if label in manifest:
        record = request(socket, 'run', run_id=manifest[label])
        print(user, label, record['run_id'], record['status'], flush=True)
        return record['run_id']
    resources = {'gpu_count': gpu_count, 'accelerator_backend': 'cuda', 'min_vram_gb': .25,
                 'cpu_cores': 1, 'ram_gb': 2}
    if gpu_ids is not None:
        resources['gpu_ids'] = gpu_ids
    description = f'{user} · {label} · {gpu_count}卡 · 累计{seconds}秒；测试优先级、暂停和断点恢复'
    config = {'experiment': {'name': f'{user}-{label}', 'description': description,
              'research_topic': '实验室平台验收', 'study': '双用户 GPU 优先级与暂停恢复',
              'stage': 'smoke' if seconds == 15 else 'full', 'total_samples': seconds,
              'environment': environment, 'resources': resources,
              'generation': {'expected_user': user, 'matrix_size': 2048},
              'checkpoint': {'enabled': True, 'interval_samples': 30}, 'evaluation': [], 'analysis': []}}
    file = project / 'configs' / f'{label}.yaml'
    file.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    result = submit(socket, project, file)
    manifest[label] = result['run_id']
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(user, label, result['run_id'], result['status'], flush=True)
    return result['run_id']

if args.phase == 'smoke':
    facts = request(socket, 'facts')
    if not facts['scheduler']['alive']:
        raise SystemExit('Start the TEST node scheduler from the Web administrator panel first')
    run_id = enqueue('smoke', 1, seconds=15)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        run = request(socket, 'run', run_id=run_id)
        if run['status'] == 'COMPLETED':
            print(user, run_id, 'GPU_SMOKE_PASS', flush=True)
            break
        if run['status'] in ('FAILED', 'CANCELLED'):
            print(request(socket, 'logs', run_id=run_id, lines=30), flush=True)
            raise SystemExit(f'{run_id} {run["status"]}: {run.get("error_message")}')
        time.sleep(2)
    else:
        raise SystemExit(f'{run_id} smoke did not complete in time; inspect its wait reason before retrying')
else:
    jobs = [('01-单卡自动', 1, None),
            ('02-指定卡', 1, [0 if user.endswith('a') else 1]),
            ('03-双卡等待', 2, None), ('04-单卡候补', 1, None)]
    for index, job in enumerate(jobs, 1):
        if args.slot is None or args.slot == index:
            enqueue(*job)
