"""Unprivileged local submission and run-scoped worker state access."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import socket
import tarfile
import time

_EXCLUDED_DIRS = {'.git', '__pycache__', '.venv', 'venv', 'node_modules', '.pytest_cache', '.mypy_cache'}
_WEIGHT_SUFFIXES = {'.safetensors', '.gguf', '.ckpt', '.pth', '.pt', '.onnx'}
MAX_SOURCE_FILE_BYTES = 32 * 1024 * 1024
MAX_SOURCE_TOTAL_BYTES = 64 * 1024 * 1024
MAX_SOCKET_LINE_BYTES = 80 * 1024 * 1024

_TRANSIENT_ERRORS = (
    FileNotFoundError,
    ConnectionRefusedError,
    ConnectionResetError,
    BrokenPipeError,
    TimeoutError,
    socket.timeout,
    OSError,
)


def request(socket_path, operation, **parameters):
    payload = json.dumps({'operation': operation, **parameters}).encode() + b'\n'
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(120)
        client.connect(str(socket_path))
        client.sendall(payload)
        with client.makefile('rb') as stream:
            raw = stream.readline(MAX_SOCKET_LINE_BYTES)
    if not raw:
        raise ConnectionResetError('Node broker closed the connection before responding')
    result = json.loads(raw)
    if not result.get('ok'):
        raise RuntimeError(result.get('error', 'Node request failed'))
    return result.get('data')


def pack_project_sources(project_dir, config_file, *, version='v1') -> dict:
    directory = Path(project_dir).expanduser().resolve()
    total = 0
    count = 0
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz', compresslevel=6) as archive:
        for file in sorted(directory.rglob('*')):
            relative = file.relative_to(directory)
            if any(part in _EXCLUDED_DIRS for part in relative.parts):
                continue
            if file.is_symlink():
                raise ValueError(f'Symlinks are not allowed in submitted sources: {relative}')
            if not file.is_file():
                continue
            size = file.stat().st_size
            suffix = file.suffix.lower()
            if suffix in _WEIGHT_SUFFIXES or (suffix == '.bin' and size > 2 * 1024 * 1024):
                raise ValueError(
                    f'Model weight/checkpoint files are not allowed in source snapshots ({relative}); '
                    'store weights in models_store or NAS'
                )
            if size > MAX_SOURCE_FILE_BYTES:
                raise ValueError(f'Individual file exceeds 32 MiB ({relative}); keep datasets/models outside project sources')
            total += size
            count += 1
            if count > 4000:
                raise ValueError('Source snapshot contains too many files (>4000)')
            if total > MAX_SOURCE_TOTAL_BYTES:
                raise ValueError('Source snapshot exceeds 64 MiB uncompressed; keep datasets outside project sources')
            info = tarfile.TarInfo(name=relative.as_posix())
            info.size = size
            info.mode = 0o444
            with file.open('rb') as stream:
                archive.addfile(info, stream)
    return {
        'project': directory.name,
        'version': version,
        'archive_tar_gz': base64.b64encode(buf.getvalue()).decode('ascii'),
        'config': Path(config_file).expanduser().read_text(encoding='utf-8'),
    }


def submit(socket_path, project_dir, config_file, *, version='v1'):
    payload = pack_project_sources(project_dir, config_file, version=version)
    return request(socket_path, 'submit', **payload)


class WorkerStore:
    """No SQL or priority/owner APIs are exposed to an experiment process.

    Retries transient Unix socket transport errors with exponential backoff so
    brief node daemon restarts do not crash long-running experiments.
    """

    def __init__(self, paths, *, max_wait_seconds: float | None = None, initial_delay: float = 0.2, max_delay: float = 2.0):
        self.paths = paths
        if max_wait_seconds is None:
            env_wait = os.environ.get('REXP_LAB_WORKER_RETRY_SECONDS')
            max_wait_seconds = float(env_wait) if env_wait is not None else 30.0
        self.max_wait_seconds = max(0.0, float(max_wait_seconds))
        self.initial_delay = max(0.01, float(initial_delay))
        self.max_delay = max(self.initial_delay, float(max_delay))

    def close(self):
        pass

    def _call_with_retry(self, method: str, args: tuple, kwargs: dict):
        socket_path = os.environ['REXP_LAB_WORKER_SOCKET']
        token = os.environ['REXP_LAB_WORKER_TOKEN']
        deadline = time.monotonic() + self.max_wait_seconds
        delay = self.initial_delay
        while True:
            try:
                return request(socket_path, 'worker', token=token, method=method, args=args, kwargs=kwargs)
            except _TRANSIENT_ERRORS:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2.0, self.max_delay)

    def __getattr__(self, name):
        def call(*args, **kwargs):
            return self._call_with_retry(name, args, kwargs)
        return call
