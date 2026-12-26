"""Binary 64-byte `RexpGateShm` shared-memory helpers.

Layout (little-endian, exact match with `rexp/preempt/c/librexp_gpu_gate.c`):
  offset  0: uint8  state        (0=ACTIVE, 1=LENT_OWNER, 2=FROZEN_BORROWER)
  offset  1: uint8  version      (1)
  offset  2: uint8  checkpointed (0=not checkpointed [State A], 1=checkpointed [State B])
  offset  3: uint8  reserved0    (0)
  offset  4: uint32 magic        (0x50584552 == "REXP")
  offset  8: uint32 owner_pid
  offset 12: uint32 generation
  offset 16: 48B    zero padding
Total: 64 bytes.

IMPORTANT: State flips MUST update the existing inode IN-PLACE (via `pwrite` on POSIX)
and NEVER unlink/rename over an active shm file, so processes that have already `mmap()`ed
the file read-only immediately observe state transitions.
"""
from __future__ import annotations

import os
from pathlib import Path
import struct

REXP_GATE_SHM_SIZE = 64
REXP_GATE_SHM_MAGIC = 0x50584552
REXP_GATE_SHM_VERSION = 1

REXP_STATE_ACTIVE = 0
REXP_STATE_LENT_OWNER = 1
REXP_STATE_FROZEN_BORROWER = 2

VALID_SHM_STATES = (
    REXP_STATE_ACTIVE,
    REXP_STATE_LENT_OWNER,
    REXP_STATE_FROZEN_BORROWER,
)

_SHM_STRUCT = struct.Struct("<BBBBIII48s")
assert _SHM_STRUCT.size == REXP_GATE_SHM_SIZE


def pack_gate_shm(
    state: int = REXP_STATE_ACTIVE,
    *,
    checkpointed: bool | int = False,
    owner_pid: int = 0,
    generation: int = 1,
    version: int = REXP_GATE_SHM_VERSION,
    magic: int = REXP_GATE_SHM_MAGIC,
) -> bytes:
    """Pack a 64-byte `RexpGateShm` binary record."""
    if state not in VALID_SHM_STATES:
        raise ValueError(f"Invalid gate shm state: {state!r}")
    if owner_pid < 0 or owner_pid > 0xFFFFFFFF:
        raise ValueError(f"Invalid owner_pid: {owner_pid!r}")
    if generation < 0 or generation > 0xFFFFFFFF:
        raise ValueError(f"Invalid generation: {generation!r}")
    ckpt_byte = 1 if bool(checkpointed) else 0
    return _SHM_STRUCT.pack(
        int(state),
        int(version) & 0xFF,
        ckpt_byte,
        0,
        int(magic) & 0xFFFFFFFF,
        int(owner_pid) & 0xFFFFFFFF,
        int(generation) & 0xFFFFFFFF,
        b"\x00" * 48,
    )


def unpack_gate_shm(data: bytes) -> dict[str, int]:
    """Unpack and validate a 64-byte `RexpGateShm` binary buffer."""
    if len(data) != REXP_GATE_SHM_SIZE:
        raise ValueError(f"Expected {REXP_GATE_SHM_SIZE} bytes for RexpGateShm, got {len(data)}")
    state, version, checkpointed, reserved0, magic, owner_pid, generation, _pad = _SHM_STRUCT.unpack(data)
    if magic != REXP_GATE_SHM_MAGIC:
        raise ValueError(f"Invalid RexpGateShm magic: 0x{magic:08x}")
    if version != REXP_GATE_SHM_VERSION:
        raise ValueError(f"Unsupported RexpGateShm version: {version}")
    return {
        "state": int(state),
        "version": int(version),
        "checkpointed": int(checkpointed),
        "reserved0": int(reserved0),
        "magic": int(magic),
        "owner_pid": int(owner_pid),
        "generation": int(generation),
    }


def create_shm_file(
    path: str | Path,
    *,
    state: int = REXP_STATE_ACTIVE,
    checkpointed: bool | int = False,
    owner_pid: int = 0,
    generation: int = 1,
    mode: int = 0o644,
) -> Path:
    """Create or initialize a 64-byte shm file with daemon-writable / job-readable permissions."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = pack_gate_shm(
        state=state,
        checkpointed=checkpointed,
        owner_pid=owner_pid,
        generation=generation,
    )
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(p), flags, mode)
    try:
        if hasattr(os, "pwrite"):
            os.pwrite(fd, raw, 0)
            os.ftruncate(fd, REXP_GATE_SHM_SIZE)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, raw)
            os.ftruncate(fd, REXP_GATE_SHM_SIZE)
        if hasattr(os, "fchmod"):
            try:
                os.fchmod(fd, mode)
            except OSError:
                pass
    finally:
        os.close(fd)
    if not hasattr(os, "fchmod"):
        try:
            os.chmod(str(p), mode)
        except OSError:
            pass
    return p


def write_shm_state(
    path: str | Path,
    state: int,
    *,
    checkpointed: bool | None = None,
    owner_pid: int | None = None,
    generation: int | None = None,
) -> None:
    """Atomically update `state` (and optional `checkpointed` / header fields) in-place on the mapped shm inode."""
    if state not in VALID_SHM_STATES:
        raise ValueError(f"Invalid gate shm state: {state!r}")
    p = Path(path)
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(p), flags)
    try:
        if owner_pid is not None or generation is not None:
            if hasattr(os, "pread"):
                cur_raw = os.pread(fd, REXP_GATE_SHM_SIZE, 0)
            else:
                os.lseek(fd, 0, os.SEEK_SET)
                cur_raw = os.read(fd, REXP_GATE_SHM_SIZE)
            cur = unpack_gate_shm(cur_raw)
            new_pid = cur["owner_pid"] if owner_pid is None else int(owner_pid)
            new_gen = cur["generation"] if generation is None else int(generation)
            # Update metadata bytes 8..15 first, then checkpointed byte 2, then state byte 0 last.
            meta_bytes = struct.pack("<II", new_pid & 0xFFFFFFFF, new_gen & 0xFFFFFFFF)
            if hasattr(os, "pwrite"):
                os.pwrite(fd, meta_bytes, 8)
            else:
                os.lseek(fd, 8, os.SEEK_SET)
                os.write(fd, meta_bytes)

        if checkpointed is not None:
            ckpt_b = bytes([1 if bool(checkpointed) else 0])
            if hasattr(os, "pwrite"):
                os.pwrite(fd, ckpt_b, 2)
            else:
                os.lseek(fd, 2, os.SEEK_SET)
                os.write(fd, ckpt_b)

        state_b = bytes([int(state)])
        if hasattr(os, "pwrite"):
            os.pwrite(fd, state_b, 0)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, state_b)
    finally:
        os.close(fd)


def read_shm(path: str | Path) -> dict[str, int]:
    """Read and decode a 64-byte `RexpGateShm` file."""
    data = Path(path).read_bytes()
    return unpack_gate_shm(data)


def remove_shm(path: str | Path | None) -> None:
    """Remove an shm file if present."""
    if not path:
        return
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def shm_state_name(state: int) -> str:
    return {
        REXP_STATE_ACTIVE: "ACTIVE",
        REXP_STATE_LENT_OWNER: "LENT_OWNER",
        REXP_STATE_FROZEN_BORROWER: "FROZEN_BORROWER",
    }.get(int(state), f"UNKNOWN({state})")
