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
        tune.report({'score': score, 'samples_completed': step + 1},
                    checkpoint=tune.Checkpoint.from_directory(str(state)))
    (artifacts / 'result.json').write_text(json.dumps({'x': config['x'], 'score': score}))
