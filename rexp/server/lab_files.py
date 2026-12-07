"""Run filesystem access to member-owned outputs with that member's OS identity.

The privileged service sends only a fixed operation and a trusted DB record to a
fresh trusted interpreter. Member interpreters never run with service privileges.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys


def required(paths, run):
    from rexp.server.lab import settings
    data = settings(paths)
    return bool(data and data['multi_user'] and run.get('owner_uid') is not None)


def call(paths, run, operation, **payload):
    import pwd
    user = pwd.getpwuid(run['owner_uid'])
    if os.getuid() != 0 or user.pw_uid == 0:
        raise PermissionError('Member filesystem operations require the Linux node service')
    # Use the service interpreter and trusted package, never a member interpreter.
    package_root = str(Path(__file__).resolve().parents[2])
    script = f'import sys; sys.path.insert(0,{package_root!r}); from rexp.server.lab_files import main; main()'
    result = subprocess.run([sys.executable, '-I', '-c', script],
        input=json.dumps({'root': str(paths.root), 'run': run, 'operation': operation, **payload}),
        capture_output=True, text=True, timeout=120, cwd=package_root,
        env={'PATH':'/usr/bin:/bin','HOME':user.pw_dir,'USER':user.pw_name,'LOGNAME':user.pw_name},
        user=user.pw_uid, group=user.pw_gid, extra_groups=os.getgrouplist(user.pw_name,user.pw_gid), umask=0o077)
    if result.returncode:
        detail = (result.stderr or result.stdout or '').strip()
        if len(detail) > 400:
            detail = '...' + detail[-400:]
        suffix = f': {detail}' if detail else ''
        raise ValueError(
            f'Member file operation {operation!r} failed (exit {result.returncode}); '
            f'check node package access and run directory permissions{suffix}'
        )
    value=json.loads(result.stdout)
    if not value['ok']:
        raise ValueError(value['error'])
    return value.get('data')


def main():
    from rexp.core.paths import Paths
    from rexp.core.storage import create_run_dirs, inspect_latest_checkpoint
    value=json.load(sys.stdin)
    paths=Paths(value['root']);run=value['run'];op=value['operation']
    directory=paths.run_dir(run['project'],run['version'],run['run_id'])
    try:
        if op=='checkpoint':
            result=inspect_latest_checkpoint(directory)
        elif op=='history':
            from rexp.server.run_cleanup import cleanup_history
            result=cleanup_history(directory)
        elif op=='pause':
            from rexp.core.state_store import now_iso
            (directory/'logs/pause.request').write_text(now_iso());result=None
        elif op=='prepare':
            create_run_dirs(paths,run['project'],run['version'],run['run_id'])
            (directory/'logs/pause.request').unlink(missing_ok=True);result=None
        elif op=='provenance':
            from rexp.core.provenance import write_run_provenance
            write_run_provenance(paths,run,value.get('node'),value.get('env_info'),_delegated=True);result=None
        elif op=='clean':
            from rexp.server.run_cleanup import _clean_directory
            result=_clean_directory(paths,run,confirm=value['confirm'])
        elif op=='logs':
            from collections import deque
            log=directory/'logs/experiment.log'
            text=''
            if log.is_file():
                with log.open(encoding='utf-8',errors='replace') as stream:text=''.join(deque(stream,maxlen=value['lines']))
            result={'schema_version':1,'run_id':run['run_id'],'status':run['status'],'path':str(log),'exists':log.is_file(),'text':text}
        elif op=='initialize_search':
            from rexp.core.schemas import ExperimentConfig
            from rexp.server.tuning import initialize_search
            initialize_search(paths,run,ExperimentConfig.from_yaml_text(run['config_snapshot']),_delegated=True);result=None
        elif op=='evaluate':
            from rexp.server.evaluation import _run_evaluations
            result=_run_evaluations(paths,run,value['names'],_delegated=True)
        elif op=='script':
            from rexp.server.script_execution import run_project_script
            result=run_project_script(paths,run,value['category'],value['name'],_delegated=True)
        elif op=='tune_details':
            from rexp.server.tuning import search_details
            result=search_details(paths,run['run_id'],include_trials=value['include_trials'],_records=(run,value['leases']))
        else:
            raise ValueError('Unknown member file operation')
        print(json.dumps({'ok':True,'data':result},allow_nan=False))
    except Exception as exc:
        print(json.dumps({'ok':False,'error':str(exc)}))
