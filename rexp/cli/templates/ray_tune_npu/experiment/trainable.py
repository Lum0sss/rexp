"""Small Ascend objective; replace the math with your NPU-compatible workload."""
import json
import time
from pathlib import Path

from ray import tune


def trainable(config):
    # Platform grants the lease/mask before importing this module. Never set a
    # physical ID here: the assigned logical NPU is local npu:0 in this worker.
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available() and torch.npu.device_count() == 1
    artifact = Path(config['_rexp']['artifact_dir'])
    start = 0
    checkpoint = tune.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as directory:
            start = json.loads((Path(directory) / 'state.json').read_text())['step']
    x = float(config['x'])
    steps = int(config.get('steps', 6))
    interval = max(1, int(config.get('checkpoint_interval', 3)))
    for step in range(start, steps):
        value = torch.tensor(x, device='npu:0', requires_grad=True)
        loss = (value - 2).square()
        loss.backward()
        torch.npu.synchronize()
        assert abs(value.grad.item() - 2 * (x - 2)) < 1e-4
        score = -loss.item()
        time.sleep(float(config.get('delay', 0)))
        metrics = {'score': score, 'samples_completed': step + 1, 'total_samples': steps}
        if (step + 1) % interval == 0 or step + 1 == steps:
            # Save real model/optimizer/RNG state here for a training experiment.
            state = artifact / 'checkpoint-staging'
            state.mkdir(exist_ok=True)
            (state / 'state.json').write_text(json.dumps({'step': step + 1}))
            tune.report(metrics, checkpoint=tune.Checkpoint.from_directory(str(state)))
        else:
            tune.report(metrics)
    (artifact / 'result.json').write_text(json.dumps({'x': x, 'score': score, 'resumed_step': start,
        'backend': config['_rexp']['accelerator_backend'], 'device_count': torch.npu.device_count()}))
