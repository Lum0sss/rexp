"""Pydantic schemas for platform config, node config and experiment config."""

from __future__ import annotations

from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rexp.core.tuning import TuneConfig

from rexp.core.states import ExperimentStatus


class Resources(BaseModel):
    model_config = ConfigDict(extra="allow")

    gpu_count: int = Field(default=1, ge=0)
    gpu_ids: Optional[list[int]] = None
    gpu_model: Optional[str] = Field(default=None, max_length=120)

    @field_validator("gpu_model")
    @classmethod
    def normalize_gpu_model(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = " ".join(value.split())
        return cleaned or None

    @model_validator(mode="after")
    def validate_affinity(self):
        if self.gpu_ids is not None and (len(set(self.gpu_ids)) != len(self.gpu_ids) or
                any(i < 0 for i in self.gpu_ids) or len(self.gpu_ids) < self.gpu_count):
            raise ValueError("gpu_ids must contain distinct nonnegative IDs sufficient for gpu_count")
        return self

    accelerator_backend: Literal["auto", "cuda", "npu", "musa"] = "auto"
    min_vram_gb: float = Field(default=0.0, ge=0)
    cpu_cores: int = Field(default=1, ge=0)
    ram_gb: float = Field(default=1.0, ge=0)
    estimated_minutes: Optional[float] = None


class TargetConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    node: str = "auto"


class ModelRef(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str = "local"
    name: str = ""
    checkpoint: Optional[str] = None
    revision: Optional[str] = None


class DatasetRef(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str = "local_jsonl"
    path: str = ""
    split: Optional[str] = None
    max_samples: Optional[int] = None


class CheckpointConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    interval_samples: int = 10
    interval_batches: Optional[int] = None
    interval_seconds: Optional[float] = None


class SaveKVConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    mode: str = "none"  # none | summary | selected | full
    layers: list[int] = Field(default_factory=list)
    steps: str = "all"


class SaveConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    kv: SaveKVConfig = Field(default_factory=SaveKVConfig)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    description: Optional[str] = Field(default=None, max_length=500)
    research_topic: Optional[str] = Field(default=None, max_length=120)
    study: Optional[str] = Field(default=None, max_length=200)
    stage: Optional[Literal["smoke", "small", "full", "analysis", "search"]] = None
    total_samples: Optional[int] = Field(default=None, ge=1, strict=True)
    version: int = 1
    seed: int = 42
    domain: list[str] = Field(default_factory=list)
    environment: Optional[str] = None
    estimated_minutes: Optional[float] = None
    target: TargetConfig = Field(default_factory=TargetConfig)
    model: Optional[ModelRef] = None
    dataset: Optional[DatasetRef] = None
    resources: Resources = Field(default_factory=Resources)
    generation: dict[str, Any] = Field(default_factory=dict)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    save: SaveConfig = Field(default_factory=SaveConfig)
    evaluation: list[str] = Field(default_factory=list)
    analysis: list[str] = Field(default_factory=list)
    tune: Optional[TuneConfig] = None

    @model_validator(mode="after")
    def validate_tune_resources(self):
        if self.tune:
            if self.tune.gpus_per_trial > self.resources.gpu_count:
                raise ValueError("gpus_per_trial exceeds the search resource pool's GPU limit")
            if self.tune.ram_gb_per_trial > self.resources.ram_gb:
                raise ValueError("ram_gb_per_trial exceeds the search resource pool RAM limit")
            if self.tune.cpus_per_trial > self.resources.cpu_cores:
                raise ValueError("cpus_per_trial exceeds the search resource pool's CPU limit")
        return self

    @field_validator("description", "research_topic", "study")
    @classmethod
    def normalize_description(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return " ".join(value.split()) or None

    def require_submission_metadata(self) -> None:
        if not self.description:
            raise ValueError("experiment.description is required; briefly state what this run tests")
        if self.total_samples is None and not self.tune:
            raise ValueError("experiment.total_samples is required; enter the planned number of samples")

    @classmethod
    def from_yaml_text(cls, text: str) -> "ExperimentConfig":
        data = yaml.safe_load(text) or {}
        if isinstance(data, dict) and "experiment" in data:
            data = data["experiment"]
        return cls.model_validate(data)

    def to_yaml_text(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)

    def estimate_minutes(self, default: float) -> float:
        return self.estimated_minutes or self.resources.estimated_minutes or default


class ScheduleConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    timezone: str = "Asia/Shanghai"
    latest_run_time: Optional[str] = None  # "HH:MM"
    pause_before_minutes: int = 5


class EnvironmentManager(BaseModel):
    kind: Literal["conda", "uv", "venv"]
    executable: Optional[str] = None
    runtime_python: Optional[str] = None


class NodeEnvironment(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    conda_env: Optional[str] = None
    manager: Optional[Literal["conda", "uv", "venv"]] = None
    python: Optional[str] = None
    description: Optional[str] = None


class NodeConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    node_id: str
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    allowed_device_uuids: Optional[list[str]] = None
    max_gpus_per_run: Optional[int] = Field(default=None, ge=1)
    min_free_disk_gb: float = Field(default=5.0, ge=0.0)
    environment_manager: Optional[EnvironmentManager] = None
    environments: dict[str, NodeEnvironment] = Field(default_factory=dict)
    shared_roots: dict[str, str] = Field(default_factory=dict)


class PlatformConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    platform_root: str
    node_id: str = "local"
    timezone: str = "Asia/Shanghai"
    poll_interval_seconds: float = 2.0
    heartbeat_timeout_seconds: float = 30.0
    stop_timeout_seconds: float = 120.0
    default_estimate_minutes: float = 30.0
    auto_evaluate: bool = True
    platform_version: str = ""
    git_commit: Optional[str] = None


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str
    project: str
    version: str
    experiment_name: str = ""
    description: Optional[str] = None
    research_topic: Optional[str] = None
    study: Optional[str] = None
    stage: Optional[str] = None
    total_samples: Optional[int] = None
    status: ExperimentStatus = ExperimentStatus.PENDING
    target_node: str = "auto"
    environment: Optional[str] = None
    seed: int = 42
    config_snapshot: str = ""
    resources: dict[str, Any] = Field(default_factory=dict)
    submitted_at: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    pid: Optional[int] = None
    exit_code: Optional[int] = None
    error_message: Optional[str] = None
    wait_reason: Optional[str] = None
    git_commit: Optional[str] = None
    prev_run_id: Optional[str] = None
    progress: Optional[float] = None
    checkpoint_meta: Optional[str] = None
    heartbeat_at: Optional[str] = None
    python_executable: Optional[str] = None
    evaluation_results: Optional[str] = None
    resume_requested: int = 0
