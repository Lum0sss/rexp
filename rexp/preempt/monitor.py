"""Cycle-aware continuous idle monitor (STRICTLY lending-side; NEVER triggers proactive return)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import statistics


@dataclass(frozen=True)
class IdleDecision:
    """Deterministic lending-side evaluation for a single GPU sample."""

    should_lend: bool
    idle_streak_s: float
    est_swap_s: float
    base_threshold_s: float
    effective_threshold_s: float
    predicted_idle_s: float | None
    cooldown_remaining_s: float
    is_idle_sample: bool


class IdleCycleTracker:
    """Track continuous GPU idle streaks & periodic idle cycles to avoid DataLoader thrashing.

    Design invariant:
    - Computes ONLY whether an Owner GPU has been idle long enough to LEND safely.
    - NEVER computes or triggers proactive/predictive early return! Return is strictly
      event-driven (Owner CUDA call through `librexp_gpu_gate.so`, Slurm Prolog, or manual reclaim).
    """

    def __init__(
        self,
        *,
        min_idle_s: float = 60.0,
        idle_util_threshold: float = 5.0,
        swap_amortization_factor: float = 4.0,
        reclaim_cooldown_s: float = 30.0,
        max_windows: int = 12,
        min_recorded_window_s: float = 3.0,
    ) -> None:
        self.min_idle_s = max(1.0, float(min_idle_s))
        self.idle_util_threshold = max(0.0, float(idle_util_threshold))
        self.swap_amortization_factor = max(1.0, float(swap_amortization_factor))
        self.reclaim_cooldown_s = max(0.0, float(reclaim_cooldown_s))
        self.max_windows = max(2, int(max_windows))
        self.min_recorded_window_s = max(0.5, float(min_recorded_window_s))

        self._owner_pid: int | None = None
        self._in_idle: bool = False
        self._window_start_s: float | None = None
        self._last_sample_s: float | None = None
        self._idle_streak_s: float = 0.0
        self._last_reclaim_at_s: float | None = None
        self.recent_idle_windows: deque[float] = deque(maxlen=self.max_windows)
        self.recent_busy_windows: deque[float] = deque(maxlen=self.max_windows)

    @property
    def idle_streak_s(self) -> float:
        return self._idle_streak_s

    @property
    def last_reclaim_at_s(self) -> float | None:
        return self._last_reclaim_at_s

    def reset(self, *, owner_pid: int | None = None) -> None:
        self._owner_pid = owner_pid
        self._in_idle = False
        self._window_start_s = None
        self._last_sample_s = None
        self._idle_streak_s = 0.0
        self.recent_idle_windows.clear()
        self.recent_busy_windows.clear()

    def record_reclaim(self, now_s: float) -> None:
        """Record an event-driven reclaim, closing any in-progress idle window and starting cooldown."""
        ts = float(now_s)
        if self._in_idle and self._window_start_s is not None:
            idle_dur = max(0.0, ts - self._window_start_s)
            if idle_dur >= self.min_recorded_window_s:
                self.recent_idle_windows.append(idle_dur)
        self._last_reclaim_at_s = ts
        self._in_idle = False
        self._window_start_s = ts
        self._idle_streak_s = 0.0
        self._last_sample_s = ts

    @staticmethod
    def estimate_swap_seconds(vram_mib: float) -> float:
        """Empirical PCIe checkpoint (~1.6 GiB/s) + restore (~3.0 GiB/s) + lock/unlock overhead."""
        vram = max(0.0, float(vram_mib))
        return (vram / 1024.0) * (1.0 / 1.6 + 1.0 / 3.0) + 1.5

    def _compute_thresholds(self, vram_mib: float) -> tuple[float, float, float, float | None]:
        """Compute lending thresholds with strict anti-thrashing floor.

        When `min_idle_s >= 15.0`, `effective_threshold_s` is strictly bounded below by:
            `max(15.0, min(self.min_idle_s, 0.25 * predicted_idle_s), 2.0 * est_swap_s)`.
        For short test configurations (`min_idle_s < 15.0`), the safety floor scales down
        to `max(2.0 * est_swap_s, 0.5 * self.min_idle_s)`.
        """
        est_swap_s = self.estimate_swap_seconds(vram_mib)
        base_threshold_s = max(self.min_idle_s, self.swap_amortization_factor * est_swap_s)

        long_floor = max(30.0, self.swap_amortization_factor * est_swap_s)
        long_windows = [w for w in self.recent_idle_windows if w >= long_floor]

        predicted_idle_s: float | None = None
        effective_threshold_s = base_threshold_s
        if len(long_windows) >= 2:
            mean = sum(long_windows) / len(long_windows)
            if mean > 0.0:
                variance = sum((x - mean) ** 2 for x in long_windows) / len(long_windows)
                cv = math.sqrt(variance) / mean
                if cv <= 0.35:
                    predicted_idle_s = float(statistics.median(long_windows))
                    if self.min_idle_s >= 15.0:
                        floor_s = max(15.0, min(self.min_idle_s, 0.25 * predicted_idle_s), 2.0 * est_swap_s)
                    else:
                        floor_s = max(2.0 * est_swap_s, 0.5 * self.min_idle_s, min(self.min_idle_s, 0.25 * predicted_idle_s))
                    effective_threshold_s = max(floor_s, min(base_threshold_s, floor_s))

        return est_swap_s, base_threshold_s, effective_threshold_s, predicted_idle_s

    def update(
        self,
        now_s: float,
        util_pct: float,
        vram_mib: float,
        owner_pid: int | None = None,
    ) -> IdleDecision:
        """Feed one live telemetry sample and return the lending-side decision."""
        ts = float(now_s)
        util = float(util_pct)
        vram = max(0.0, float(vram_mib))

        if owner_pid != self._owner_pid:
            self.reset(owner_pid=owner_pid)

        is_idle = util <= self.idle_util_threshold

        if self._window_start_s is None:
            self._in_idle = is_idle
            self._window_start_s = ts
            self._idle_streak_s = 0.0
        elif is_idle:
            if self._in_idle:
                self._idle_streak_s = max(0.0, ts - self._window_start_s)
            else:
                busy_dur = max(0.0, ts - self._window_start_s)
                if busy_dur >= self.min_recorded_window_s:
                    self.recent_busy_windows.append(busy_dur)
                self._in_idle = True
                self._window_start_s = ts
                self._idle_streak_s = 0.0
        else:
            if self._in_idle:
                idle_dur = max(0.0, ts - self._window_start_s)
                if idle_dur >= self.min_recorded_window_s:
                    self.recent_idle_windows.append(idle_dur)
                self._in_idle = False
                self._window_start_s = ts
                self._idle_streak_s = 0.0
            else:
                self._idle_streak_s = 0.0

        self._last_sample_s = ts

        est_swap_s, base_threshold_s, effective_threshold_s, predicted_idle_s = self._compute_thresholds(vram)

        if self._last_reclaim_at_s is None:
            cooldown_rem = 0.0
        else:
            cooldown_rem = max(0.0, self.reclaim_cooldown_s - max(0.0, ts - self._last_reclaim_at_s))

        should_lend = bool(
            is_idle and self._idle_streak_s >= effective_threshold_s and cooldown_rem <= 0.0
        )

        return IdleDecision(
            should_lend=should_lend,
            idle_streak_s=round(self._idle_streak_s, 3),
            est_swap_s=round(est_swap_s, 3),
            base_threshold_s=round(base_threshold_s, 3),
            effective_threshold_s=round(effective_threshold_s, 3),
            predicted_idle_s=round(predicted_idle_s, 3) if predicted_idle_s is not None else None,
            cooldown_remaining_s=round(cooldown_rem, 3),
            is_idle_sample=is_idle,
        )
