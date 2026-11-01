"""LLaDA model adapter — Initial Research Support (see prompt §55).

Best-effort loader for locally-cached LLaDA checkpoints. If your LLaDA build needs
the official GSAI-ML/LLaDA repository code, provide it as a Model Plugin instead of
touching platform core.
"""

from __future__ import annotations

from rexp.models.base import ModelAdapter, register_model


@register_model("llada")
class LLaDAAdapter(ModelAdapter):
    name = "llada"
    capabilities = {"logits": True, "hidden_states": False, "attention": False, "kv": False}

    def load(self, checkpoint: str, **kwargs):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "LLaDA requires a CUDA-capable PyTorch. Run `rexp doctor` and select a CUDA "
                "environment (cu128 wheels) with `rexp node env add`."
            )
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            raise RuntimeError("transformers is not installed in the experiment environment")
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True
        )
        load_kwargs = dict(kwargs)
        load_kwargs.setdefault("trust_remote_code", True)
        load_kwargs.setdefault("local_files_only", True)
        load_kwargs.setdefault("attn_implementation", "eager")
        load_kwargs.setdefault("low_cpu_mem_usage", True)
        if torch.cuda.is_available() and "dtype" not in load_kwargs and "torch_dtype" not in load_kwargs:
            import transformers as _transformers

            if int(_transformers.__version__.split(".")[0]) >= 5:
                load_kwargs.setdefault("dtype", torch.bfloat16)
            else:
                load_kwargs.setdefault("torch_dtype", torch.bfloat16)
        if "device_map" not in load_kwargs and torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
            if "max_memory" not in load_kwargs:
                _total_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
                _gpu_gb = max(1, int((_total_mb * 0.9) / 1024))
                load_kwargs["max_memory"] = {0: f"{_gpu_gb}GiB"}
        self.model = AutoModel.from_pretrained(checkpoint, **load_kwargs).eval()
        return self

    def get_logits(self, input_ids, **kwargs):
        return self.model(input_ids, return_logits=True, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

