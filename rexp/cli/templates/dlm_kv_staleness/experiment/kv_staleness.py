"""DLM KV staleness demo — skeleton.

Requires: a CUDA-capable environment + a locally cached LLaDA (or other DLM)
checkpoint. Run smoke config first, then full.

The KV capture itself must be implemented through the model adapter / plugin;
`rexp.models.llada.LLaDAAdapter` currently marks `kv` capability as unsupported
until the official LLaDA repo hooks are plugged in (see docs/architecture.md).
"""


class Experiment:
    def __init__(self, config, ctx):
        self.config = config
        self.ctx = ctx
        self.adapter = None

    def setup(self, ctx):
        from rexp.models.base import check_capability, get_model_adapter

        provider = self.config.model.provider
        check_capability(provider, "kv")
        self.adapter = get_model_adapter(provider)().load(self.config.model.checkpoint)
        ctx.logger.info("loaded %s from %s", provider, self.config.model.checkpoint)

    def run(self, ctx):
        self._loop(ctx, start=0)

    def _loop(self, ctx, start):
        steps = int(self.config.generation.get("steps", 20))
        samples = int(self.config.total_samples or 1)
        layers = self.config.save.kv.layers or [0]
        mode = self.config.save.kv.mode
        interval = max(1, self.config.checkpoint.interval_samples)
        for sample in range(start, samples):
            # TODO: process one sample and capture KV at selected layers/steps/tokens,
            # then save according to save.kv (none/summary/selected/full).
            ctx.report_progress(sample + 1)
            ctx.artifact(f"kv_sample_{sample:03d}.json", {"sample": sample + 1, "steps": steps, "layers": layers, "mode": mode})
            if self.config.checkpoint.enabled and (
                (sample + 1) % interval == 0 or sample + 1 == samples or ctx.should_pause()
            ):
                ctx.checkpoint(sample + 1, {"sample": sample + 1, "steps": steps, "mode": mode})
        ctx.logger.info("KV staleness demo completed (skeleton)")

    def resume(self, ctx, checkpoint):
        start = int(checkpoint.get("progress", 0))
        ctx.logger.info("resuming KV demo from sample %s", start)
        self._loop(ctx, start=start)

    def finalize(self, ctx):
        ctx.artifact("final.json", {"project": "{{project}}", "version": "{{version}}"})

    def cleanup(self, ctx):
        pass

