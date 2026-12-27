"""Per-GPU preemption state machine enforcing strict transition invariants."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from rexp.preempt.models import GpuPreemptState


class InvalidPreemptTransitionError(ValueError):
    """Raised when an invalid per-GPU preemption state transition is attempted."""


VALID_GPU_TRANSITIONS: Final[dict[GpuPreemptState, frozenset[GpuPreemptState]]] = {
    GpuPreemptState.IDLE_FREE: frozenset(
        {
            GpuPreemptState.IDLE_FREE,
            GpuPreemptState.OWNER_ACTIVE,
            GpuPreemptState.BORROWED_FROM_FREE,
            GpuPreemptState.DISABLED,
        }
    ),
    GpuPreemptState.OWNER_ACTIVE: frozenset(
        {
            GpuPreemptState.OWNER_ACTIVE,
            GpuPreemptState.IDLE_FREE,
            GpuPreemptState.BORROWED_FROM_OWNER,
            GpuPreemptState.DISABLED,
        }
    ),
    GpuPreemptState.BORROWED_FROM_FREE: frozenset(
        {
            GpuPreemptState.BORROWED_FROM_FREE,
            GpuPreemptState.RECLAIMING,
            GpuPreemptState.IDLE_FREE,
        }
    ),
    GpuPreemptState.BORROWED_FROM_OWNER: frozenset(
        {
            GpuPreemptState.BORROWED_FROM_OWNER,
            GpuPreemptState.RECLAIMING,
        }
    ),
    GpuPreemptState.RECLAIMING: frozenset(
        {
            GpuPreemptState.RECLAIMING,
            GpuPreemptState.OWNER_ACTIVE,
            GpuPreemptState.BORROWED_FROM_OWNER,
            GpuPreemptState.IDLE_FREE,
            GpuPreemptState.DISABLED,
        }
    ),
    GpuPreemptState.DISABLED: frozenset(
        {
            GpuPreemptState.DISABLED,
            GpuPreemptState.IDLE_FREE,
        }
    ),
}


@dataclass
class GpuPreemptStateMachine:
    """Explicit single-GPU state machine guarding against illegal lending/reclaim jumps."""

    gpu_index: int
    state: GpuPreemptState = GpuPreemptState.IDLE_FREE
    disabled_reason: str | None = None
    last_transition_reason: str = ""

    def can_transition(self, target: GpuPreemptState) -> bool:
        return target in VALID_GPU_TRANSITIONS[self.state]

    def transition(
        self,
        target: GpuPreemptState,
        *,
        reason: str = "",
        disabled_reason: str | None = None,
    ) -> GpuPreemptState:
        if not self.can_transition(target):
            raise InvalidPreemptTransitionError(
                f"GPU {self.gpu_index}: illegal transition {self.state.value} -> {target.value} (reason={reason!r})"
            )
        self.state = target
        self.last_transition_reason = reason
        if target == GpuPreemptState.DISABLED:
            self.disabled_reason = disabled_reason or reason or "disabled"
        else:
            self.disabled_reason = None
        return self.state

    @property
    def is_borrowed(self) -> bool:
        return self.state in (GpuPreemptState.BORROWED_FROM_FREE, GpuPreemptState.BORROWED_FROM_OWNER)
