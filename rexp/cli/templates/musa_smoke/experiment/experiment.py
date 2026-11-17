"""Small, real Moore Threads MUSA computation. Never silently fall back to CPU."""

import os


class Experiment:
    def __init__(self, config, ctx):
        pass

    def setup(self, ctx):
        import torch
        import torch_musa

        if not torch.musa.is_available():
            raise RuntimeError("Moore Threads MUSA runtime is not available in this experiment environment")
        if torch.musa.device_count() != 1:
            raise RuntimeError("Single-card smoke must see exactly one allocated MUSA GPU")
        torch.musa.set_device(0)
        self.torch = torch
        ctx.artifact("runtime.json", {
            "torch": torch.__version__, "torch_musa": torch_musa.__version__,
            "device": str(torch.musa.get_device_name(0)),
            "visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
            "device_count": torch.musa.device_count(),
        })

    def run(self, ctx):
        torch = self.torch
        a = (torch.arange(256, dtype=torch.float32).reshape(16, 16) / 256).requires_grad_()
        b = torch.eye(16, dtype=torch.float32, requires_grad=True)
        reference = a @ b
        reference.sum().backward()
        x = a.detach().to("musa:0").requires_grad_()
        w = b.detach().to("musa:0").requires_grad_()
        result = x @ w
        if result.device.type != "musa":
            raise RuntimeError("Computation did not run on MUSA GPU")
        result.sum().backward()
        torch.musa.synchronize()
        for actual, expected in ((result, reference), (x.grad, a.grad), (w.grad, b.grad)):
            torch.testing.assert_close(actual.detach().cpu(), expected.detach(), rtol=1e-3, atol=1e-3)
        ctx.artifact("result.json", {"passed": True, "device": str(result.device),
                                    "checks": ["matmul", "input_gradient", "weight_gradient"]})
        ctx.report_progress(1)

    def finalize(self, ctx):
        pass

    def cleanup(self, ctx):
        pass
