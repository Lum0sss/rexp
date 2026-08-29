"""Pydantic schemas for platform config, node config and experiment config."""

from __future__ import annotations

from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from rexp.core.states import ExperimentStatus


class Resources(BaseModel):
    model_config = ConfigDict(extra="allow")

    gpu_count: int = 1
    min_vram_gb: float = 0.0
    cpu_cores: int = 1
    ram_gb: float = 1.0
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


class NodeEnvironment(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    conda_env: Optional[str] = None
    python: Optional[str] = None
    description: Optional[str] = None


class NodeConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    node_id: str
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    environments: dict[str, NodeEnvironment] = Field(default_factory=dict)


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    host: str = "127.0.0.1"
    port: int = 8765


class PlatformConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    platform_root: str
    node_id: str = "local"
    timezone: str = "Asia/Shanghai"
    server: ServerConfig = Field(default_factory=ServerConfig)
    poll_interval_seconds: float = 2.0
    heartbeat_timeout_seconds: float = 30.0
    stop_timeout_seconds: float = 120.0
    default_estimate_minutes: float = 30.0
    auto_evaluate: bool = True
    platform_version: str = ""
    git_commit: Optional[str] = None
    platform_repo: str = ""


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str
    project: str
    version: str
    experiment_name: str = ""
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

