"""Open plugin protocols for the REXP Hub micro-kernel.

Five first-class extension points (+ reserved PreemptionHook):
1. AuthPlugin      — request authentication (default: `none`; extensible to ForwardAuth/OIDC)
2. SchedulerPlugin — job scheduling & single-GPU Drain/Resume (default: `slurm` 26.11)
3. ProviderPlugin  — compute node & cloud instance discovery (static-ssh, slurm-nodes, mock, cloud)
4. CollectorPlugin — zero-agent on-demand telemetry & health probing
5. ModulePlugin    — REST/SSE routes & optional MCP tool registration
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from rexp.hub.kernel.contracts import AuthContext, SubmitJobSpec


@runtime_checkable
class AuthPlugin(Protocol):
    id: str
    name: str
    version: str
    description: str

    def authenticate(
        self,
        headers: Mapping[str, str],
        *,
        remote_addr: str | None = None,
    ) -> AuthContext | None:
        """Inspect request headers and peer address and return AuthContext if authorized, else None."""
        ...


@runtime_checkable
class PreemptionHook(Protocol):
    """Reserved extension protocol for transparent single-GPU VRAM checkpoint/freeze.

    Intended for future `cuda-checkpoint` host-RAM freeze integration with mandatory
    host `MemAvailable` safety checks. Not invoked by default in Stage 2a.
    """

    id: str

    def check_memory_headroom(self, node: str, required_mb: int) -> dict[str, Any]:
        """Verify node host `MemAvailable` exceeds `required_mb` + safety margin."""
        ...

    def freeze_job_gpu(
        self,
        job_id: str,
        node: str,
        gpu_index: int,
        *,
        min_mem_available_mb: int = 0,
    ) -> dict[str, Any]:
        """Freeze a running job's GPU state into host memory after `MemAvailable` validation."""
        ...

    def restore_job_gpu(self, job_id: str, node: str, gpu_index: int) -> dict[str, Any]:
        """Restore a previously frozen job back onto the target GPU."""
        ...


@runtime_checkable
class SchedulerPlugin(Protocol):
    id: str
    name: str
    version: str
    description: str

    def is_available(self) -> bool:
        """Return True when the underlying scheduler CLI/service is reachable."""
        ...

    def status(self) -> dict[str, Any]:
        """Return structured availability and cluster metadata."""
        ...

    def list_nodes(self) -> list[dict[str, Any]]:
        """Return normalized scheduler node inventory including GRES/features/drained_tres."""
        ...

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return currently queued/running jobs mapped to canonical JOB_STATES."""
        ...

    def job_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent finished/accounting jobs."""
        ...

    def submit_job(self, spec: SubmitJobSpec) -> dict[str, Any]:
        """Submit a command/experiment/interactive job."""
        ...

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancel an active job by ID."""
        ...

    def drain_gpu(self, node: str, gpu_index: int, reason: str) -> dict[str, Any]:
        """Exclude a single GPU on `node` with a structured reason."""
        ...

    def resume_gpu(self, node: str, gpu_index: int) -> dict[str, Any]:
        """Return a drained single GPU back to scheduling."""
        ...

    def create_interactive(self, spec: SubmitJobSpec) -> dict[str, Any]:
        """Reserve an interactive GPU/CPU session and return VS Code/SSH attach info."""
        ...


@runtime_checkable
class ProviderPlugin(Protocol):
    id: str
    name: str
    version: str
    description: str
    capabilities: dict[str, bool]

    def start(self, ctx: Any) -> None:
        ...

    def stop(self) -> None:
        ...

    def refresh(self, ctx: Any) -> None:
        ...


@runtime_checkable
class CollectorPlugin(Protocol):
    id: str
    name: str
    version: str
    channel: str
    description: str

    def supports(self, node: dict[str, Any]) -> bool:
        ...

    def attach(self, node: dict[str, Any], ctx: Any) -> Any:
        """Attach to a node and return a handle with `.stop()`."""
        ...


@runtime_checkable
class ModulePlugin(Protocol):
    id: str
    name: str
    version: str
    description: str

    def register_routes(self, router: Any, ctx: Any) -> None:
        ...
