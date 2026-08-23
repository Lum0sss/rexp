"""Model adapter registry (research-direction-agnostic)."""

from rexp.models import dream as _dream  # noqa: F401  (registers provider)
from rexp.models import llada as _llada  # noqa: F401  (registers provider)
from rexp.models.base import (
    ModelAdapter,
    check_capability,
    get_model_adapter,
    register_model,
)

__all__ = ["ModelAdapter", "check_capability", "get_model_adapter", "register_model"]

