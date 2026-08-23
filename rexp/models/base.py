"""Model provider interface. All model-specific code must live in adapters/plugins,
never in platform core."""

from __future__ import annotations

from typing import Any


class ModelAdapter:
    name: str = "base"
    capabilities: dict[str, bool] = {
        "logits": False,
        "hidden_states": False,
        "attention": False,
        "kv": False,
    }

    def load(self, checkpoint: str, **kwargs):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def generate(self, *args, **kwargs):
        raise NotImplementedError

    def get_logits(self, *args, **kwargs):
        raise NotImplementedError

    def get_hidden_states(self, *args, **kwargs):
        raise NotImplementedError

    def get_attention(self, *args, **kwargs):
        raise NotImplementedError

    def get_kv(self, *args, **kwargs):
        raise NotImplementedError


_MODEL_REGISTRY: dict[str, type[ModelAdapter]] = {}


def register_model(provider: str):
    def deco(cls):
        _MODEL_REGISTRY[provider] = cls
        return cls

    return deco


def get_model_adapter(provider: str) -> type[ModelAdapter]:
    if provider not in _MODEL_REGISTRY:
        if provider == "llada":
            from rexp.models import llada  # noqa: F401
        elif provider == "dream":
            from rexp.models import dream  # noqa: F401
    if provider not in _MODEL_REGISTRY:
        raise KeyError(
            f"model provider '{provider}' is not registered. Available: {sorted(_MODEL_REGISTRY) or 'none'}. "
            "Add a Model Plugin under PLATFORM_ROOT/plugins/."
        )
    return _MODEL_REGISTRY[provider]


def check_capability(provider: str, capability: str) -> None:
    cls = get_model_adapter(provider)
    if not cls.capabilities.get(capability):
        raise RuntimeError(f"model provider '{provider}' does not support capability '{capability}'")

