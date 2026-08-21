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
        steps = int(self.config.generation.get("steps", 20))
        layers = self.config.save.kv.layers or [0]
        mode = self.config.save.kv.mode
        for step in range(steps):
            ctx.heartbeat()
            # TODO: sample batch, capture KV at selected layers/steps/tokens
            # and save with ctx.artifact(...) according to save.kv (none/summary/selected/full).
            ctx.checkpoint(step + 1, {"step": step + 1, "steps": steps, "mode": mode})
            ctx.artifact(f"kv_step_{step:03d}.json", {"step": step + 1, "layers": layers, "mode": mode})
        ctx.logger.info("KV staleness demo completed (skeleton)")

    def resume(self, ctx, checkpoint):
        start = int(checkpoint.get("progress", 0))
        ctx.logger.info("resuming KV demo from step %s", start)
        self.run(ctx)

    def finalize(self, ctx):
        ctx.artifact("final.json", {"project": "{{project}}", "version": "{{version}}"})

    def cleanup(self, ctx):
        pass

