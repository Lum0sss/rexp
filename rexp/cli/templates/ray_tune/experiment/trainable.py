"""Minimal function trainable; replace the objective with your experiment."""
import json
from pathlib import Path

from ray import tune


def trainable(config):
    artifacts = Path(config['_rexp']['artifact_dir'])
    # Native Ray trial checkpoints are required to resume compute, not just the search.
    checkpoint = tune.get_checkpoint()
    start = 0
    if checkpoint:
        with checkpoint.as_directory() as directory:
            start = json.loads((Path(directory) / 'state.json').read_text())['step']
    for step in range(start, 4):
        score = -(config['x'] - 2) ** 2
        # This toy example is tiny. For real workloads choose a checkpoint interval
        # based on cost/recovery time, rather than saving on every sample.
        state = artifacts / 'checkpoint-staging'
        state.mkdir(exist_ok=True)
        (state / 'state.json').write_text(json.dumps({'step': step + 1}))
        metrics = {'score': score, 'samples_completed': step + 1}
        if step + 1 == 4:
            tune.report(metrics, checkpoint=tune.Checkpoint.from_directory(str(state)))
        else:
            tune.report(metrics)
    (artifacts / 'result.json').write_text(json.dumps({'x': config['x'], 'score': score}))
