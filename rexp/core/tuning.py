"""Validated, declarative parameter searches. Importing this never imports Ray."""
from __future__ import annotations

import math
import json
from string import Formatter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SearchParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["choice", "grid", "uniform", "loguniform", "randint"]
    values: list[Any] | None = None
    low: float | None = None
    high: float | None = None

    @model_validator(mode="after")
    def valid_range(self):
        if self.type in {"choice", "grid"}:
            if not self.values or self.low is not None or self.high is not None:
                raise ValueError("choice/grid requires nonempty values and no numeric bounds")
            try:
                json.dumps(self.values, allow_nan=False)
            except (ValueError, TypeError) as exc:
                raise ValueError("choice/grid values must be finite JSON values") from exc
        else:
            if (self.values is not None or self.low is None or self.high is None
                    or not math.isfinite(self.low) or not math.isfinite(self.high) or self.low >= self.high):
                raise ValueError("numeric search requires finite low < high and no values")
            if self.type == "loguniform" and self.low <= 0:
                raise ValueError("loguniform requires low > 0")
            if self.type == "randint" and (not self.low.is_integer() or not self.high.is_integer()):
                raise ValueError("randint requires integer bounds (high exclusive)")
        return self


class TuneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    num_samples: int = Field(default=20, ge=-1, le=10000)
    yield_to_normal: bool = False
    metric_labels: dict[str, str] = Field(default_factory=dict)
    parameter_labels: dict[str, str] = Field(default_factory=dict)
    trial_description: str | None = Field(default=None, max_length=300)
    ram_gb_per_trial: float = Field(default=1, ge=0, allow_inf_nan=False)
    max_concurrent_trials: int = Field(default=2, ge=1)
    gpus_per_trial: int = Field(default=1, ge=0)
    cpus_per_trial: int = Field(default=1, ge=1)
    metrics: dict[str, Literal["min", "max"]] = Field(default_factory=lambda: {"score": "max"})
    search_algorithm: Literal["random", "optuna"] = "random"
    scheduler: Literal["fifo", "asha"] = "fifo"
    space: dict[str, SearchParameter]
    time_budget_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_failures: int = Field(default=0, ge=0, le=10)
    asha_max_t: int = Field(default=100, ge=1)
    asha_grace_period: int = Field(default=1, ge=1)
    asha_reduction_factor: float = Field(default=3, gt=1, allow_inf_nan=False)

    @property
    def trial_count(self) -> int | None:
        if self.num_samples == -1:
            return None
        return self.num_samples * math.prod(len(p.values) for p in self.space.values() if p.type == "grid")

    @model_validator(mode="after")
    def compatible(self):
        if any(key not in self.space or not label.strip() or len(label) > 60 for key, label in self.parameter_labels.items()):
            raise ValueError("parameter_labels must name search parameters with nonempty labels up to 60 characters")
        if any(key not in self.metrics or not label.strip() or len(label) > 30 for key, label in self.metric_labels.items()):
            raise ValueError("metric_labels must name objective metrics with nonempty labels up to 30 characters")
        self.metric_labels = {key: label.strip() for key, label in self.metric_labels.items()}
        if self.trial_description:
            for _, field, spec, conversion in Formatter().parse(self.trial_description):
                if field is not None and (field not in self.space or spec or conversion):
                    raise ValueError("trial_description placeholders must be exact search parameter names without format/conversion")
        if not self.metrics or not self.space:
            raise ValueError("tune.metrics and tune.space must be nonempty")
        if "_rexp" in self.space or any(not key.strip() for key in (*self.metrics, *self.space)):
            raise ValueError("parameter/metric names must be nonempty; _rexp is reserved")
        if self.search_algorithm == "optuna" and any(p.type == "grid" for p in self.space.values()):
            raise ValueError("Optuna searches cannot contain grid dimensions")
        if self.scheduler == "asha" and (len(self.metrics) != 1 or self.asha_grace_period > self.asha_max_t):
            raise ValueError("ASHA requires one objective and grace_period <= max_t")
        if self.num_samples == 0:
            raise ValueError("num_samples must be -1 (unlimited) or positive")
        if self.trial_count is not None and self.trial_count > 10000:
            raise ValueError("search budget exceeds 10000 trials (including grid combinations)")
        return self
