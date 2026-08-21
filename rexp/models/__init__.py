"""Model adapter registry (research-direction-agnostic)."""

from rexp.models.base import (
    ModelAdapter,
    check_capability,
    get_model_adapter,
    register_model,
)

__all__ = ["ModelAdapter", "check_capability", "get_model_adapter", "register_model"]

