"""Toy experiment template.

Every experiment must implement the Experiment class with these lifecycle hooks:
    setup(ctx) / run(ctx) / resume(ctx, checkpoint) / finalize(ctx) / cleanup(ctx)

ctx (rexp.server.runner.ExperimentContext) provides:
    ctx.logger            -> logger (also written to logs/experiment.log)
    ctx.heartbeat()       -> platform liveness signal
    ctx.report_progress(progress)    -> update display without saving a checkpoint
    ctx.checkpoint(progress, payload) -> atomic checkpoint + optional graceful pause
    ctx.artifact(name, data)          -> save to run artifacts/
    ctx.latest_checkpoint()           -> latest valid checkpoint
"""

import time

from experiment_helpers import sample_record


class Experiment:
    def __init__(self, config, ctx):
        self.config = config
        self.ctx = ctx
        self.total = int(config.total_samples or config.generation.get("total_samples", 50))
        self.sleep = float(config.generation.get("sleep_seconds", 0.02))
        self.fail_after = config.generation.get("fail_after")  # optional failure injection

    def setup(self, ctx):
        ctx.logger.info("setup: project={{project}} version={{version}}")
        ctx.artifact("setup.txt", "ready")

    def run(self, ctx):
        self._loop(ctx, start=0)

    def resume(self, ctx, checkpoint):
        start = checkpoint.get("progress", 0) if isinstance(checkpoint, dict) else 0
        ctx.logger.info("resuming from progress=%s", start)
        self._loop(ctx, start=int(start))

    def _loop(self, ctx, start):
        interval = max(1, self.config.checkpoint.interval_samples)
        for i in range(start, self.total):
            if self.fail_after and i >= int(self.fail_after):
                raise RuntimeError("intentional failure (fail_after)")
            time.sleep(self.sleep)
            ctx.report_progress(i + 1)
            if (i + 1) % 5 == 0:
                ctx.artifact(f"sample_{i + 1:04d}.json", sample_record(i + 1, self.config.name))
            if self.config.checkpoint.enabled and (
                (i + 1) % interval == 0 or i + 1 == self.total or ctx.should_pause()
            ):
                ctx.checkpoint(i + 1, {"sample": i + 1, "experiment": self.config.name})

    def finalize(self, ctx):
        ctx.logger.info("finalize")
        ctx.artifact("final.json", {"samples": self.total, "experiment": self.config.name})

    def cleanup(self, ctx):
        ctx.logger.info("cleanup")

