"""Platform resource leases for Ray function trials; Ray never owns physical GPU/NPU devices."""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore


@contextmanager
def trial_allocation(root, run_id, trial_id, controller_pid, experiment):
    # Give user subprocesses the same lifetime/accounting boundary as this
    # trial. Ray still addresses its worker by PID through its control socket.
    if os.name != 'nt':
        os.setpgid(0, 0)
    store = StateStore(Paths(root))
    lease_id = uuid.uuid4().hex
    tune = experiment['tune']
    resources = {**experiment['resources'], 'gpu_count': tune['gpus_per_trial'],
                 'cpu_cores': tune['cpus_per_trial'], 'ram_gb': tune['ram_gb_per_trial']}
    store.request_trial(lease_id, run_id, trial_id, os.getpid(), controller_pid, resources)
    try:
        while True:
            lease = store.get_trial_lease(lease_id)
            if lease['status'] == 'GRANTED':
                break
            if lease['status'] == 'RELEASED':
                raise RuntimeError('Trial allocation was released before execution')
            time.sleep(.2)
        devices = json.loads(lease['allocated_gpu_ids'] or '[]')
        # This happens before importing user code, torch or another accelerator runtime.
        from rexp.core.config import load_nodes_config
        from rexp.core.accelerators import runner_device_environment, node_backend
        node = store.get_node(load_nodes_config(Paths(root)).node_id) or {}
        if lease.get('allocated_device_uuids') is not None and node_backend(node) == 'musa':
            from rexp.core.device_policy import devices_from_node, device_uuid
            current = {device_uuid(d): d['index'] for d in devices_from_node(node) if device_uuid(d)}
            pinned = json.loads(lease['allocated_device_uuids'])
            if any(value not in current for value in pinned):
                raise RuntimeError('Allocated MUSA GPU is no longer present; refusing index substitution')
            devices = [current[value] for value in pinned]
        masked = runner_device_environment(node, devices, dict(os.environ))
        if lease.get('allocated_device_uuids') is not None and node_backend(node) == 'cuda':
            masked['CUDA_VISIBLE_DEVICES'] = ','.join(json.loads(lease['allocated_device_uuids']))
        for key in ("CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "MUSA_VISIBLE_DEVICES", "REXP_ACCELERATOR_BACKEND"):
            if key in masked:
                os.environ[key] = masked[key]
        os.environ['OMP_NUM_THREADS'] = str(tune['cpus_per_trial'])
        yield devices
    finally:
        # A returned function can still own a live device context. Keep its lease
        # until Ray destroys this non-reused actor and its process has exited.
        store.update_trial_lease(lease_id, status='RELEASING')
        store.close()
