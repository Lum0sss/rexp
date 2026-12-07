"""Platform and experiment state machines (must stay decoupled)."""

from __future__ import annotations

from enum import Enum


class PlatformStatus(str, Enum):
    OFF = "OFF"
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    SCHEDULE_BLOCKED = "SCHEDULE_BLOCKED"
    ERROR = "ERROR"


class ExperimentStatus(str, Enum):
    PENDING = "PENDING"
    WAITING_FOR_NODE = "WAITING_FOR_NODE"
    WAITING_FOR_RESOURCE = "WAITING_FOR_RESOURCE"
    WAITING_FOR_SCHEDULE = "WAITING_FOR_SCHEDULE"
    RUNNING = "RUNNING"
    PAUSING = "PAUSING"
    PAUSED = "PAUSED"
    RECOVERABLE = "RECOVERABLE"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


ACTIVE_RUN_STATUSES = (ExperimentStatus.RUNNING, ExperimentStatus.PAUSING)
QUEUED_STATUSES = (
    ExperimentStatus.PENDING,
    ExperimentStatus.WAITING_FOR_NODE,
    ExperimentStatus.WAITING_FOR_RESOURCE,
    ExperimentStatus.WAITING_FOR_SCHEDULE,
)


QUEUED_VALUES = tuple(status.value for status in QUEUED_STATUSES)
