"""Vendor CLI telemetry. No Torch imports and no invented zero measurements."""
from __future__ import annotations
import csv
import json
import re
import subprocess
from rexp.core.accelerators import accelerator_runtime_environment
from rexp.core.state_store import now_iso
from rexp.server.node import detect_local_node, public_hardware


def command(args):
    result = subprocess.run(args,capture_output=True,text=True,timeout=15,env=accelerator_runtime_environment())
    if result.returncode:
        raise ValueError('Accelerator probe failed')
    return result.stdout


def number(value):
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(?:%|W|C|MiB|MHz)?\s*', str(value if value is not None else '').replace('[','').replace(']',''))
    return float(match[1]) if match else None


def resource_snapshot():
    node = public_hardware(detect_local_node())
    backend = node.get('accelerator_backend')
    devices = node.get('gpu_devices') or []
    gpus = [{'index':d['index'],'uuid':d.get('uuid') or f"npu-{d.get('card_id')}-{d.get('chip_id')}",
             'name':d['name'],'totalMemory':d.get('memory_mb',0)/1024 or None} for d in devices]
    if backend == 'cuda':
        names = ['index','uuid','name','utilization.gpu','memory.used','memory.total','temperature.gpu','fan.speed','power.draw','power.limit']
        rows = list(csv.reader(command(['nvidia-smi','--query-gpu='+','.join(names),'--format=csv,noheader,nounits']).splitlines()))
        allowed = {d['index'] for d in devices}
        gpus = []
        for row in rows:
            if len(row) < 10 or int(row[0]) not in allowed:
                continue
            values = [number(v) for v in row[3:]]
            gpus.append(dict(index=int(row[0]),uuid=row[1].strip(),name=row[2].strip(),utilization=values[0],
                usedMemory=values[1]/1024 if values[1] is not None else None,
                totalMemory=values[2]/1024 if values[2] is not None else None,
                temperature=values[3],fanPercent=values[4],powerWatts=values[5],powerLimitWatts=values[6]))
    elif backend == 'musa':
        rows = json.loads(command(['mthreads-gmi','-q','--json']))['GPU']
        for gpu in gpus:
            row = next((r for r in rows if int(r['Index']) == gpu['index']),{})
            memory = row.get('FB Memory Usage',{})
            gpu.update(utilization=number(row.get('Utilization',{}).get('Gpu')),
                       usedMemory=(number(memory.get('Used'))/1024 if number(memory.get('Used')) is not None else None),
                       temperature=number(row.get('Temperature',{}).get('GPU Current Temp')))
    elif backend == 'npu':
        text = command(['npu-smi','info'])
        board = None
        for line in text.splitlines():
            cells = [c.strip() for c in line.split('|')[1:-1]]
            if len(cells) < 3:
                continue
            identity = re.fullmatch(r'(\d+)(?:\s+(.+))?',cells[0])
            if not identity:
                continue
            if identity[2] and not identity[2].isdigit():
                board = int(identity[1]); facts = cells[2].split()
                board_values = {'powerWatts':number(facts[0]) if facts else None,'temperature':number(facts[1]) if len(facts)>1 else None}
            elif board is not None:
                device = next((d for d in devices if d.get('card_id') == board and d.get('chip_id') == int(identity[1])),None)
                gpu = next((g for g in gpus if device and g['index'] == device['index']),None)
                facts = re.fullmatch(r'(\S+)\s+\S+\s*/\s*\S+\s+(\d+)\s*/\s*(\d+)',cells[2])
                if gpu:
                    gpu.update(board_values)
                    if facts:
                        gpu.update(utilization=number(facts[1]),usedMemory=int(facts[2])/1024,totalMemory=int(facts[3])/1024)
    return {'acceleratorBackend':backend,'gpus':gpus,'processes':[],
            'processError':'当前节点 HTTP 接口提供卡级资源采样；进程明细请通过 SSH 查看', 'sampledAt':now_iso()}
