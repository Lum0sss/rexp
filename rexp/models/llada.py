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
                "LLaDA requires a CUDA-capable PyTorch. Run `lab doctor` and select a CUDA "
                "environment (cu128 wheels) with `lab node env add`."
            )
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            raise RuntimeError("transformers is not installed in the experiment environment")
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True
        ).to("cuda")
        return self

    def get_logits(self, input_ids, **kwargs):
        return self.model(input_ids, return_logits=True, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

