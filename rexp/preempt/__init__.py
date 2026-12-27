"""Event-driven transparent GPU borrowing & preemption subsystem for REXP."""
from rexp.preempt.gate_build import compile_gate_library, find_gate_library, gate_source_path
from rexp.preempt.guard import (
    check_cuda_checkpoint_binary,
    check_memory_headroom,
    check_platform_eligibility,
    is_wsl2,
    parse_proc_meminfo,
    read_mem_available_mib,
)
from rexp.preempt.models import (
    BorrowJobRecord,
    BorrowJobState,
    GpuPreemptState,
    OwnerRecord,
    PreemptConfig,
    PreemptEvent,
)
from rexp.preempt.monitor import IdleCycleTracker, IdleDecision
from rexp.preempt.shm import (
    REXP_GATE_SHM_MAGIC,
    REXP_GATE_SHM_SIZE,
    REXP_GATE_SHM_VERSION,
    REXP_STATE_ACTIVE,
    REXP_STATE_FROZEN_BORROWER,
    REXP_STATE_LENT_OWNER,
    create_shm_file,
    pack_gate_shm,
    read_shm,
    remove_shm,
    unpack_gate_shm,
    write_shm_state,
)
from rexp.preempt.state_machine import (
    GpuPreemptStateMachine,
    InvalidPreemptTransitionError,
    VALID_GPU_TRANSITIONS,
)

__all__ = [
    "BorrowJobRecord",
    "BorrowJobState",
    "GpuPreemptState",
    "GpuPreemptStateMachine",
    "IdleCycleTracker",
    "IdleDecision",
    "InvalidPreemptTransitionError",
    "OwnerRecord",
    "PreemptConfig",
    "PreemptEvent",
    "REXP_GATE_SHM_MAGIC",
    "REXP_GATE_SHM_SIZE",
    "REXP_GATE_SHM_VERSION",
    "REXP_STATE_ACTIVE",
    "REXP_STATE_FROZEN_BORROWER",
    "REXP_STATE_LENT_OWNER",
    "VALID_GPU_TRANSITIONS",
    "check_cuda_checkpoint_binary",
    "check_memory_headroom",
    "check_platform_eligibility",
    "compile_gate_library",
    "create_shm_file",
    "find_gate_library",
    "gate_source_path",
    "is_wsl2",
    "pack_gate_shm",
    "parse_proc_meminfo",
    "read_mem_available_mib",
    "read_shm",
    "remove_shm",
    "unpack_gate_shm",
    "write_shm_state",
]
