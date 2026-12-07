"""Finite GPU scheduling playground: live progress and small resumable checkpoints."""
import math
import os
import pwd
import time


class Experiment:
    def __init__(self, config, ctx):
        self.config = config
        self.total = int(config.total_samples)
        self.blocks = []

    def setup(self, ctx):
        import torch
        expected = self.config.generation['expected_user']
        actual = pwd.getpwuid(os.getuid()).pw_name
        if os.geteuid() == 0 or actual != expected:
            raise RuntimeError(f'Incorrect experiment identity: expected {expected}, got {actual}, euid={os.geteuid()}')
        count = self.config.resources.gpu_count
        if not torch.cuda.is_available() or torch.cuda.device_count() != count:
            raise RuntimeError(f'Expected exactly {count} visible CUDA devices, got {torch.cuda.device_count()}')
        self.torch = torch
        torch.set_num_threads(1)
        size = int(self.config.generation.get('matrix_size', 2048))
        for index in range(count):
            device = f'cuda:{index}'
            left = torch.randn((size, size), device=device)
            right = torch.randn((size, size), device=device)
            self.blocks.append((left, right, torch.empty_like(left)))
        identity = {'user': actual, 'uid': os.getuid(), 'euid': os.geteuid(),
                    'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                    'gpu_names': [torch.cuda.get_device_name(i) for i in range(count)],
                    'planned_seconds': self.total}
        ctx.artifact('identity.json', identity)
        ctx.logger.info('Verified unprivileged GPU identity: %s', identity)

    def work(self):
        with self.torch.no_grad():
            for left, right, output in self.blocks:
                self.torch.mm(left, right, out=output)
        for index in range(len(self.blocks)):
            self.torch.cuda.synchronize(index)

    def run(self, ctx):
        self._loop(ctx, 0)

    def resume(self, ctx, checkpoint):
        self.setup(ctx)
        progress = int(checkpoint['progress'])
        ctx.logger.info('Resume from %s/%s accumulated active seconds; paused time is excluded', progress, self.total)
        self._loop(ctx, progress)

    def _loop(self, ctx, start):
        active_start = time.monotonic()
        progress = last_report = last_saved = int(start)
        interval = max(1, int(self.config.checkpoint.interval_samples))
        while progress < self.total:
            cycle = time.monotonic()
            # Real CUDA matrix multiplication, paced to avoid a needless full-power stress test.
            while time.monotonic() - cycle < .35:
                self.work()
            time.sleep(max(0, 1 - (time.monotonic() - cycle)))
            progress = min(self.total, start + int(time.monotonic() - active_start))
            if progress - last_report >= 2 or progress == self.total:
                ctx.report_progress(progress)
                last_report = progress
            if progress - last_saved >= interval or progress == self.total or ctx.should_pause():
                ctx.checkpoint(progress, {'active_seconds': progress, 'planned_seconds': self.total})
                last_saved = progress
            if progress // 30 > (progress - 1) // 30:
                ctx.logger.info('GPU work progress: %s/%s seconds', progress, self.total)

    def finalize(self, ctx):
        checksums = [float(output[0, 0].item()) for _, _, output in self.blocks]
        if not all(math.isfinite(value) for value in checksums):
            raise RuntimeError('Non-finite CUDA result')
        ctx.artifact('result.json', {'active_seconds': self.total, 'checksums': checksums})

    def cleanup(self, ctx):
        self.blocks.clear()
        if hasattr(self, 'torch'):
            self.torch.cuda.empty_cache()
