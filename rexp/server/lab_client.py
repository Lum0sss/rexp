"""Unprivileged local submission and run-scoped worker state access."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import socket


def request(socket_path, operation, **parameters):
    payload = json.dumps({'operation': operation, **parameters}).encode() + b'\n'
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(120)
        client.connect(str(socket_path))
        client.sendall(payload)
        with client.makefile('rb') as stream:
            raw = stream.readline(24 * 1024 * 1024)
    result = json.loads(raw)
    if not result.get('ok'):
        raise RuntimeError(result.get('error', 'Node request failed'))
    return result.get('data')


def submit(socket_path, project_dir, config_file):
    directory = Path(project_dir).expanduser().resolve()
    files = {}
    total = 0
    for file in directory.rglob('*'):
        relative = file.relative_to(directory)
        if any(part in {'.git', '__pycache__', '.venv', 'node_modules'} for part in relative.parts):
            continue
        if file.is_symlink():
            raise ValueError(f'Symlinks are not allowed in submitted sources: {relative}')
        if file.is_file():
            if file.stat().st_size > 8 * 1024 * 1024:
                raise ValueError(f'Keep data/model files outside the source snapshot: {relative}')
            blob=file.read_bytes();total+=len(blob)
            if total>16*1024*1024:raise ValueError('Source snapshot exceeds 16 MiB; keep datasets outside project sources')
            files[relative.as_posix()] = base64.b64encode(blob).decode()
    return request(socket_path, 'submit', project=directory.name, files=files,
                   config=Path(config_file).expanduser().read_text(encoding='utf-8'))


class WorkerStore:
    """No SQL or priority/owner APIs are exposed to an experiment process."""
    def __init__(self, paths):
        self.paths = paths
    def close(self):
        pass
    def __getattr__(self, name):
        def call(*args, **kwargs):
            return request(os.environ['REXP_LAB_WORKER_SOCKET'], 'worker',
                           token=os.environ['REXP_LAB_WORKER_TOKEN'], method=name,
                           args=args, kwargs=kwargs)
        return call
