"""Dream model adapter — placeholder. Awaiting model source/checkpoint."""

from __future__ import annotations

from rexp.models.base import ModelAdapter, register_model


@register_model("dream")
class DreamAdapter(ModelAdapter):
    name = "dream"

    def load(self, checkpoint: str, **kwargs):
        raise NotImplementedError(
            "Dream adapter is not implemented yet. Provide the Dream model source/checkpoint, "
            "then implement it as a Model Plugin (see docs/architecture.md)."
        )

