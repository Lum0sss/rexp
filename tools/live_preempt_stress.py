#!/usr/bin/env python3
"""Real-Hardware PyTorch/CUDA 10-Scenario Stress Runner for REXP Transparent GPU Borrowing.

Runs real PyTorch workloads (AMP/FP16 Transformer + AdamW, DataLoader fork/spawn + pin_memory,
multi-stream + multi-thread barrier wakeup, State A 0-MiB pure-CPU -> first .cuda(), large-VRAM
checkpoint/restore pressure, Slurm hooks, unsupported API & external process fuses, NVIDIA #53
suspend-before-kill, lock-timeout eviction, SIGKILL crash recovery, and multi-GPU fairness) on
explicitly specified FREE NVIDIA GPUs ONLY.

HARD SAFETY INVARIANT:
  At startup, probes `nvidia-smi` for every requested GPU in `--gpus`. If ANY requested GPU
  already has active compute processes or > 200 MiB VRAM used, the script REFUSES to run so
  production workloads on other GPUs are NEVER touched.

Example:
  python tools/live_preempt_stress.py \
      --python /path/to/venv/bin/python \
      --gpus 0,1 \
      --gate-lib /usr/local/lib/rexp/librexp_gpu_gate.so \
      --cuda-checkpoint /usr/local/bin/cuda-checkpoint \
      --scenarios all \
      --json-report /tmp/live_preempt_report.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_slurm_preempt_dir() -> Path:
    candidates = [
        REPO_ROOT / "tools" / "slurm-preempt",
        Path(__file__).parent / "slurm-preempt",
        Path(__file__).resolve().parent / "slurm-preempt",
    ]
    for cand in candidates:
        if (cand / "prolog.sh").is_file():
            return cand
    return candidates[0]

from rexp.preempt.daemon import PreemptDaemon, control_request
from rexp.preempt.models import BorrowJobState, GpuPreemptState, PreemptConfig
from rexp.preempt.shm import (
    REXP_STATE_ACTIVE,
    REXP_STATE_LENT_OWNER,
    create_shm_file,
    read_shm,
    write_shm_state,
)


# ---------------------------------------------------------------------------
# Real PyTorch Workload Subscripts (written to temporary files per run)
# ---------------------------------------------------------------------------

_PYTORCH_WORKLOADS_SCRIPT = r'''
import ctypes
import json
import os
import signal
import sys
import threading
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

USR1_COUNT = 0
def _on_usr1(_sig, _frame):
    global USR1_COUNT
    USR1_COUNT += 1
signal.signal(signal.SIGUSR1, _on_usr1)

def wait_usr1(n: int) -> None:
    while USR1_COUNT < n:
        time.sleep(0.02)

def emit(msg: str) -> None:
    print(msg, flush=True)

def build_model(d_model: int = 256, nhead: int = 8) -> nn.Module:
    torch.manual_seed(42)
    layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=512, batch_first=True)
    return nn.Sequential(layer, nn.Linear(d_model, 64))

def _run_main() -> None:
    mode = sys.argv[1]

    if mode == "s1_owner":
        epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        baseline_only = (len(sys.argv) > 3 and sys.argv[3] == "baseline")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        model = build_model().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        x = torch.randn(32, 32, 256, device="cuda")
        target = torch.randn(32, 32, 64, device="cuda")
        losses = []
        for ep in range(1, epochs + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = ((out - target) ** 2).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            losses.append(round(float(loss.item()), 6))
            if not baseline_only:
                emit(f"OWNER_IDLE {ep} loss={losses[-1]}")
                # Heavy pure-CPU work while waiting for SIGUSR1 to simulate CPU eval/checkpointing
                cpu_a = torch.randn(384, 384)
                cpu_ticks = 0
                while USR1_COUNT < ep:
                    _ = cpu_a @ cpu_a
                    cpu_ticks += 1
                    time.sleep(0.02)
                emit(f"OWNER_WAKE {ep} cpu_ticks={cpu_ticks}")
        w_sum = round(float(sum(p.detach().float().sum().item() for p in model.parameters())), 5)
        emit(f"OWNER_DONE losses={json.dumps(losses)} w_sum={w_sum}")

    elif mode == "s1_borrower":
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 18
        torch.manual_seed(99)
        torch.cuda.manual_seed_all(99)
        mat = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
        acc = torch.zeros(1024, 1024, device="cuda", dtype=torch.float32)
        emit(f"BORR_READY pid={os.getpid()}")
        for s in range(1, steps + 1):
            acc = acc * 0.9 + (mat @ mat) * 1e-4
            torch.cuda.synchronize()
            emit(f"BORR_STEP {s}")
            time.sleep(0.25)
        val = round(float(acc.sum().item()), 4)
        emit(f"BORR_DONE sum={val}")

    elif mode == "s2_noisy_owner":
        batches = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        a = torch.randn(4096, 4096, device="cuda")
        b = torch.randn(4096, 4096, device="cuda")
        emit(f"S2_READY pid={os.getpid()}")
        for i in range(batches):
            t_busy = time.monotonic()
            while time.monotonic() - t_busy < 2.2:
                _ = a @ b
            torch.cuda.synchronize()
            time.sleep(3.0 + (i % 3))  # 3-5s DataLoader gap
        emit("S2_DONE")

    elif mode == "s3_dataloader_owner":
        mp_ctx = sys.argv[2] if len(sys.argv) > 2 else "fork"
        ds = TensorDataset(torch.randn(128, 256), torch.randn(128, 64))
        loader = DataLoader(ds, batch_size=16, num_workers=4, pin_memory=True, multiprocessing_context=mp_ctx)
        lin = nn.Linear(256, 64).cuda()
        it = iter(loader)
        bx, by = next(it)
        _ = lin(bx.cuda(non_blocking=True))
        torch.cuda.synchronize()
        emit(f"S3_READY pid={os.getpid()} ctx={mp_ctx}")
        wait_usr1(1)
        # Trigger reclaim with pinned async HtoD transfer after lending
        total = 0.0
        for bx, _by in it:
            out = lin(bx.cuda(non_blocking=True))
            torch.cuda.synchronize()
            total += float(out.sum().item())
        emit(f"S3_DONE ctx={mp_ctx} total={round(total, 4)}")

    elif mode == "s4_multistream_owner":
        streams = [torch.cuda.Stream() for _ in range(4)]
        mats = [torch.randn(512, 512, device="cuda") for _ in range(4)]
        torch.cuda.synchronize()
        emit(f"S4_READY pid={os.getpid()}")
        wait_usr1(1)
        barrier = threading.Barrier(4)
        results = [None] * 4
        errors = []

        def _worker(idx: int) -> None:
            try:
                barrier.wait()
                with torch.cuda.stream(streams[idx]):
                    ev = torch.cuda.Event()
                    res = mats[idx] @ mats[idx]
                    ev.record(streams[idx])
                    ev.synchronize()
                    results[idx] = float(res.sum().item())
            except Exception as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors or any(r is None for r in results):
            emit(f"S4_ERR errors={errors}")
            sys.exit(1)
        emit(f"S4_DONE sums={[round(r, 2) for r in results]}")

    elif mode == "s5_cpu_owner":
        # Pure CPU preprocessing: NO CUDA call yet (0 MiB VRAM)
        cpu_buf = torch.randn(512, 512)
        _ = cpu_buf @ cpu_buf
        emit(f"S5_CPU_READY pid={os.getpid()}")
        wait_usr1(1)
        # First CUDA call ever! Must trigger reclaim BEFORE allocating VRAM
        gpu_buf = torch.randn(1024, 1024, device="cuda")
        res = (gpu_buf @ gpu_buf).sum().item()
        torch.cuda.synchronize()
        emit(f"S5_CUDA_OK val={round(float(res), 2)}")

    elif mode == "s5_borrower_4g":
        gib = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
        elems = int(gib * 1024 * 1024 * 1024 // 4)
        buf = torch.ones(elems, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        emit(f"BORR_ALLOC_OK pid={os.getpid()} gib={gib}")
        for i in range(30):
            buf[0] += 1.0
            torch.cuda.synchronize()
            time.sleep(0.4)
        emit(f"BORR_4G_DONE buf0={float(buf[0].item())}")

    elif mode == "s7_large_alloc":
        gib = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
        elems = int(gib * 1024 * 1024 * 1024 // 4)
        buf = torch.full((elems,), 1.5, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        emit(f"S7_READY pid={os.getpid()} gib={gib}")
        wait_usr1(1)
        val = float(buf[0].item() + buf[-1].item())
        torch.cuda.synchronize()
        emit(f"S7_OK val={val}")

    elif mode == "s8_import_then_uvm":
        # import torch already resolved driver symbols without calling cuMemAllocManaged!
        _ = torch.zeros(16, device="cuda")
        torch.cuda.synchronize()
        emit(f"S8_IMPORT_OK pid={os.getpid()}")
        wait_usr1(1)
        libcuda = ctypes.CDLL("libcuda.so.1")
        dptr = ctypes.c_uint64(0)
        rc = libcuda.cuMemAllocManaged(ctypes.byref(dptr), ctypes.c_size_t(4096), ctypes.c_uint(1))
        emit(f"S8_UVM_CALLED rc={rc}")

    elif mode == "s8_external_wild":
        buf = torch.randn(1024, 1024, device="cuda")
        torch.cuda.synchronize()
        emit(f"S8_WILD_READY pid={os.getpid()}")
        for _ in range(40):
            _ = buf @ buf
            torch.cuda.synchronize()
            time.sleep(0.25)
        emit("S8_WILD_DONE")

    elif mode == "s9_sleep_cuda":
        buf = torch.ones(64 * 1024 * 1024, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        emit(f"S9_CUDA_READY pid={os.getpid()}")
        while True:
            buf[0] += 1.0
            torch.cuda.synchronize()
            time.sleep(0.3)

    elif mode == "s10_quick_job":
        tag = sys.argv[2] if len(sys.argv) > 2 else "0"
        a = torch.randn(1024, 1024, device="cuda")
        for _ in range(5):
            a = torch.tanh(a @ a * 0.01)
            torch.cuda.synchronize()
            time.sleep(0.15)
        emit(f"S10_JOB_DONE tag={tag} sum={round(float(a.sum().item()), 3)}")

if __name__ == "__main__":
    _run_main()
'''


def _query_nvidia_smi() -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    p_gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=True,
    )
    gpus: dict[int, dict[str, Any]] = {}
    uuid_to_idx: dict[str, int] = {}
    for line in p_gpu.stdout.splitlines():
        parts = [c.strip() for c in line.split(",")]
        if len(parts) < 5:
            continue
        idx = int(parts[0])
        uuid_to_idx[parts[1]] = idx
        gpus[idx] = {
            "index": idx,
            "uuid": parts[1],
            "memUsedMiB": int(float(parts[2])),
            "memTotalMiB": int(float(parts[3])),
            "util": float(parts[4]),
        }

    p_apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=True,
    )
    procs: dict[int, list[dict[str, Any]]] = {idx: [] for idx in gpus}
    for line in p_apps.stdout.splitlines():
        parts = [c.strip() for c in line.split(",")]
        if len(parts) < 4:
            continue
        idx = uuid_to_idx.get(parts[0])
        if idx is None:
            continue
        procs[idx].append({"pid": int(parts[1]), "usedMemoryMiB": int(float(parts[2])), "name": parts[3]})
    return gpus, procs


def _assert_gpus_free_at_startup(gpu_ids: list[int]) -> dict[int, dict[str, Any]]:
    gpus, procs = _query_nvidia_smi()
    for g in gpu_ids:
        if g not in gpus:
            raise RuntimeError(f"Requested GPU {g} not found in nvidia-smi (available: {sorted(gpus)})")
        if procs.get(g):
            raise RuntimeError(
                f"SAFETY ABORT: GPU {g} already has active compute process(es): {procs[g]}. "
                "Refusing to run stress tests on an occupied GPU!"
            )
        if gpus[g]["memUsedMiB"] > 200:
            raise RuntimeError(
                f"SAFETY ABORT: GPU {g} already uses {gpus[g]['memUsedMiB']} MiB VRAM (>200 MiB). Refusing to touch!"
            )
    return gpus


def _wait_stdout(proc: subprocess.Popen[str], prefix: str, timeout_s: float = 60.0) -> str:
    deadline = time.monotonic() + timeout_s
    seen: list[str] = []
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if line:
            clean = line.strip()
            seen.append(clean)
            if clean.startswith(prefix):
                return clean
        elif proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Process exited rc={proc.returncode} waiting for {prefix!r}; seen={seen} stderr={err}")
        else:
            time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {prefix!r}; seen={seen}")


def _gpu_vram_mib(gpu_idx: int) -> int:
    gpus, _ = _query_nvidia_smi()
    return int(gpus[gpu_idx]["memUsedMiB"])


def _make_cfg(
    tmp: Path,
    gpu_ids: list[int],
    *,
    gate_lib: str,
    cuda_ckpt: str,
    min_idle_s: float = 5.0,
    mem_reserve_mib: int = 4096,
    poll_interval_s: float = 0.5,
) -> PreemptConfig:
    return PreemptConfig(
        node_id="live-stress-node",
        slurm_node="live-stress-node",
        enabled_gpus=gpu_ids,
        min_idle_s=min_idle_s,
        poll_interval_s=poll_interval_s,
        swap_amortization_factor=2.0,
        reclaim_cooldown_s=1.0,
        mem_reserve_mib=mem_reserve_mib,
        mem_multiplier=1.5,
        cuda_checkpoint_bin=cuda_ckpt,
        gate_lib_path=gate_lib,
        gpu_probe_bin="nvidia-smi",
        runtime_dir=str(tmp / "run"),
        state_db_path=str(tmp / "state.db"),
        borrow_log_dir=str(tmp / "logs"),
        use_systemd_scope=False,
    )


def _owner_env(gpu_idx: int, gate_lib: str, shm_path: Path, gate_sock: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    env["LD_PRELOAD"] = gate_lib
    env["REXP_GATE_SHM"] = str(shm_path)
    env["REXP_GATE_SOCK"] = str(gate_sock)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    return env


def run_s1(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str) -> dict[str, Any]:
    t0 = time.monotonic()
    # Unpreempted baseline for exact weight/loss parity check
    base = subprocess.run(
        [py, str(script), "s1_owner", "3", "baseline"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    base_line = [ln for ln in base.stdout.splitlines() if ln.startswith("OWNER_DONE")][-1]

    with tempfile.TemporaryDirectory(prefix="rexp-live-s1-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, min_idle_s=60.0, poll_interval_s=60.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        owner_proc = None
        try:
            owner_shm = tmp / "run" / "shm" / "s1_owner.shm"
            create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
            owner_proc = subprocess.Popen(
                [py, str(script), "s1_owner", "3"],
                env=_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            daemon.register_owner(job_id="live-s1", gpu_index=gpu, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm))
            sub = daemon.submit_borrow({"name": "live-s1-borr", "command": f"{py} {script} s1_borrower 20", "gpuIndex": gpu})
            bid = sub["borrowId"]

            reclaim_ms_list: list[int] = []
            for ep in range(1, 4):
                _wait_stdout(owner_proc, f"OWNER_IDLE {ep}", timeout_s=60.0)
                daemon._owners[gpu].vram_mib = _gpu_vram_mib(gpu)
                with daemon._get_gpu_lock(gpu):
                    assert daemon._try_lend_owner_gpu_locked(gpu, daemon._owners[gpu]), f"Lend failed at epoch {ep}"
                time.sleep(2.0)
                t_rec = time.monotonic()
                os.kill(owner_proc.pid, signal.SIGUSR1)
                _wait_stdout(owner_proc, f"OWNER_WAKE {ep}", timeout_s=60.0)
                reclaim_ms_list.append(int((time.monotonic() - t_rec) * 1000))

            done_line = _wait_stdout(owner_proc, "OWNER_DONE", timeout_s=60.0)
            assert owner_proc.wait(timeout=30.0) == 0
            assert done_line == base_line, f"Determinism mismatch!\n  got:  {done_line}\n  base: {base_line}"

            st = daemon.get_status()
            bj = next(j for j in st["borrowJobs"] if j["borrowId"] == bid)
            assert bj["freezeCount"] == 3, f"Expected freezeCount==3, got {bj['freezeCount']}"

            daemon.release_owner(gpu, job_id="live-s1")
            deadline = time.monotonic() + 90.0
            while time.monotonic() < deadline:
                daemon.poll_once()
                bj_now = next(j for j in daemon.get_status()["borrowJobs"] if j["borrowId"] == bid)
                if bj_now["state"] in (BorrowJobState.COMPLETED.value, BorrowJobState.FAILED.value):
                    break
                time.sleep(0.5)
            assert bj_now["state"] == BorrowJobState.COMPLETED.value
            time.sleep(1.0)
            leaked_mib = _gpu_vram_mib(gpu)
            assert leaked_mib <= 50, f"VRAM leak detected: {leaked_mib} MiB"
            return {
                "ok": True,
                "durationMs": int((time.monotonic() - t0) * 1000),
                "reclaimMs": reclaim_ms_list,
                "freezeCount": bj["freezeCount"],
                "finalVramMiB": leaked_mib,
            }
        finally:
            if owner_proc is not None and owner_proc.poll() is None:
                owner_proc.kill()
            daemon.stop()


def run_s2(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rexp-live-s2-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, min_idle_s=15.0, poll_interval_s=1.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        owner_proc = None
        try:
            owner_shm = tmp / "run" / "shm" / "s2_owner.shm"
            create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
            owner_proc = subprocess.Popen(
                [py, str(script), "s2_noisy_owner", "6"],
                env=_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_stdout(owner_proc, "S2_READY")
            daemon.register_owner(job_id="live-s2", gpu_index=gpu, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm))
            daemon.submit_borrow({"name": "live-s2-waiter", "command": "echo should_not_start", "gpuIndex": gpu})
            _wait_stdout(owner_proc, "S2_DONE", timeout_s=90.0)
            assert owner_proc.wait(timeout=15.0) == 0
            lends = [e for e in daemon.get_status()["recentEvents"] if e["event"] == "LEND_OWNER_GPU"]
            assert len(lends) == 0, f"Unexpected lending during short DataLoader bursts: {lends}"
            return {"ok": True, "durationMs": int((time.monotonic() - t0) * 1000), "lendCount": 0}
        finally:
            if owner_proc is not None and owner_proc.poll() is None:
                owner_proc.kill()
            daemon.stop()


def run_s3(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str) -> dict[str, Any]:
    t0 = time.monotonic()
    results = {}
    for mp_ctx in ("fork", "spawn"):
        with tempfile.TemporaryDirectory(prefix=f"rexp-live-s3-{mp_ctx}-") as tmp_s:
            tmp = Path(tmp_s)
            cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            try:
                owner_shm = tmp / "run" / "shm" / f"s3_{mp_ctx}.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [py, str(script), "s3_dataloader_owner", mp_ctx],
                    env=_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_stdout(owner_proc, "S3_READY", timeout_s=60.0)
                daemon.register_owner(job_id=f"live-s3-{mp_ctx}", gpu_index=gpu, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm))
                sub = daemon.submit_borrow({"name": f"s3-borr-{mp_ctx}", "command": f"{py} {script} s9_sleep_cuda", "gpuIndex": gpu})
                daemon._owners[gpu].vram_mib = _gpu_vram_mib(gpu)
                with daemon._get_gpu_lock(gpu):
                    assert daemon._try_lend_owner_gpu_locked(gpu, daemon._owners[gpu])
                time.sleep(2.5)
                os.kill(owner_proc.pid, signal.SIGUSR1)
                done = _wait_stdout(owner_proc, "S3_DONE", timeout_s=60.0)
                assert owner_proc.wait(timeout=30.0) == 0
                daemon.cancel_borrow(sub["borrowId"])
                results[mp_ctx] = done
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                daemon.stop()
    return {"ok": True, "durationMs": int((time.monotonic() - t0) * 1000), "contexts": results}


def run_s4(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rexp-live-s4-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        owner_proc = None
        try:
            owner_shm = tmp / "run" / "shm" / "s4.shm"
            create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
            owner_proc = subprocess.Popen(
                [py, str(script), "s4_multistream_owner"],
                env=_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_stdout(owner_proc, "S4_READY", timeout_s=60.0)
            daemon.register_owner(job_id="live-s4", gpu_index=gpu, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm))
            sub = daemon.submit_borrow({"name": "live-s4-borr", "command": f"{py} {script} s9_sleep_cuda", "gpuIndex": gpu})
            daemon._owners[gpu].vram_mib = _gpu_vram_mib(gpu)
            with daemon._get_gpu_lock(gpu):
                assert daemon._try_lend_owner_gpu_locked(gpu, daemon._owners[gpu])
            time.sleep(2.5)
            os.kill(owner_proc.pid, signal.SIGUSR1)
            done = _wait_stdout(owner_proc, "S4_DONE", timeout_s=60.0)
            assert owner_proc.wait(timeout=30.0) == 0
            reclaims = [e for e in daemon.get_status()["recentEvents"] if e["event"] == "RECLAIM"]
            assert len(reclaims) == 1
            daemon.cancel_borrow(sub["borrowId"])
            return {"ok": True, "durationMs": int((time.monotonic() - t0) * 1000), "detail": done}
        finally:
            if owner_proc is not None and owner_proc.poll() is None:
                owner_proc.kill()
            daemon.stop()


def run_s5(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rexp-live-s5-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        owner_proc = None
        try:
            owner_shm = tmp / "run" / "shm" / "s5.shm"
            create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
            owner_proc = subprocess.Popen(
                [py, str(script), "s5_cpu_owner"],
                env=_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_stdout(owner_proc, "S5_CPU_READY", timeout_s=60.0)
            daemon.register_owner(job_id="live-s5", gpu_index=gpu, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm))
            daemon._owners[gpu].vram_mib = 0
            sub = daemon.submit_borrow({"name": "live-s5-borr4g", "command": f"{py} {script} s5_borrower_4g 4.0", "gpuIndex": gpu})
            with daemon._get_gpu_lock(gpu):
                assert daemon._try_lend_owner_gpu_locked(gpu, daemon._owners[gpu])
            assert not daemon._owners[gpu].checkpointed
            # Wait for borrower to allocate ~4 GiB VRAM
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and _gpu_vram_mib(gpu) < 3500:
                time.sleep(0.3)
            borr_vram = _gpu_vram_mib(gpu)
            t_rec = time.monotonic()
            os.kill(owner_proc.pid, signal.SIGUSR1)
            done = _wait_stdout(owner_proc, "S5_CUDA_OK", timeout_s=60.0)
            reclaim_ms = int((time.monotonic() - t_rec) * 1000)
            assert owner_proc.wait(timeout=30.0) == 0
            daemon.cancel_borrow(sub["borrowId"])
            return {
                "ok": True,
                "durationMs": int((time.monotonic() - t0) * 1000),
                "borrowerVramMiB": borr_vram,
                "reclaimMs": reclaim_ms,
                "detail": done,
            }
        finally:
            if owner_proc is not None and owner_proc.poll() is None:
                owner_proc.kill()
            daemon.stop()


def run_s6(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str, slurm_node: str | None) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rexp-live-s6-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        try:
            sub = daemon.submit_borrow({"name": "live-s6-borr", "command": f"{py} {script} s9_sleep_cuda", "gpuIndex": gpu})
            bid = sub["borrowId"]
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and _gpu_vram_mib(gpu) < 200:
                time.sleep(0.3)

            rexp_wrap = tmp / "rexp"
            rexp_wrap.write_text(f"#!/usr/bin/env bash\nexec {py} -m rexp \"$@\"\n", encoding="utf-8")
            os.chmod(rexp_wrap, 0o755)
            hook_env = {
                **os.environ,
                "REXP_BIN": str(rexp_wrap),
                "REXP_PYTHON_BIN": py,
                "REXP_PREEMPT_CONTROL_SOCK": str(cfg.control_socket_path),
                "SLURM_JOB_ID": "9906",
                "SLURM_JOB_UID": str(os.getuid()),
                "SLURM_JOB_GPUS": str(gpu),
            }
            hook_dir = _resolve_slurm_preempt_dir()
            t_pro = time.monotonic()
            subprocess.run(["bash", str(hook_dir / "prolog.sh")], env=hook_env, check=True, timeout=30)
            prolog_ms = int((time.monotonic() - t_pro) * 1000)
            vram_after_prolog = _gpu_vram_mib(gpu)
            assert vram_after_prolog <= 50, f"VRAM after prolog not 0: {vram_after_prolog} MiB"

            if slurm_node and shutil.which("srun"):
                subprocess.run(
                    ["srun", "-w", slurm_node, "--gres=gpu:1", "--time=00:02:00", "nvidia-smi", "-L"],
                    check=True,
                    timeout=45,
                )

            subprocess.run(["bash", str(hook_dir / "epilog.sh")], env=hook_env, check=True, timeout=30)
            bj = next(j for j in daemon.get_status()["borrowJobs"] if j["borrowId"] == bid)
            assert bj["state"] == BorrowJobState.RUNNING.value and bj["everRestored"]
            daemon.cancel_borrow(bid)
            return {
                "ok": True,
                "durationMs": int((time.monotonic() - t0) * 1000),
                "prologReclaimMs": prolog_ms,
                "vramAfterPrologMiB": vram_after_prolog,
            }
        finally:
            daemon.stop()


def run_s7(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str, total_vram_mib: int, allow_mem_fuse: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    owner_gib = 12.0 if total_vram_mib >= 24000 else 5.0
    borr_gib = 8.0 if total_vram_mib >= 24000 else 4.0
    with tempfile.TemporaryDirectory(prefix="rexp-live-s7-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        owner_proc = None
        try:
            owner_shm = tmp / "run" / "shm" / "s7.shm"
            create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
            owner_proc = subprocess.Popen(
                [py, str(script), "s7_large_alloc", str(owner_gib)],
                env=_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_stdout(owner_proc, "S7_READY", timeout_s=60.0)
            daemon.register_owner(job_id="live-s7", gpu_index=gpu, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm))
            owner_vram = _gpu_vram_mib(gpu)
            daemon._owners[gpu].vram_mib = owner_vram
            sub = daemon.submit_borrow({"name": "live-s7-borr", "command": f"{py} {script} s5_borrower_4g {borr_gib}", "gpuIndex": gpu})

            fuse_rejected = None
            if allow_mem_fuse:
                orig_reserve = daemon.config.mem_reserve_mib
                daemon.config.mem_reserve_mib = 10_000_000  # 10 TB impossible reserve -> must refuse!
                with daemon._get_gpu_lock(gpu):
                    fuse_rejected = not daemon._try_lend_owner_gpu_locked(gpu, daemon._owners[gpu])
                assert fuse_rejected, "Tight MemAvailable fuse failed to reject lending!"
                daemon.config.mem_reserve_mib = orig_reserve

            t_lend = time.monotonic()
            with daemon._get_gpu_lock(gpu):
                assert daemon._try_lend_owner_gpu_locked(gpu, daemon._owners[gpu])
            lend_ms = int((time.monotonic() - t_lend) * 1000)

            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and _gpu_vram_mib(gpu) < int(borr_gib * 900):
                time.sleep(0.3)
            t_rec = time.monotonic()
            os.kill(owner_proc.pid, signal.SIGUSR1)
            done = _wait_stdout(owner_proc, "S7_OK", timeout_s=90.0)
            reclaim_ms = int((time.monotonic() - t_rec) * 1000)
            assert owner_proc.wait(timeout=30.0) == 0
            daemon.cancel_borrow(sub["borrowId"])
            return {
                "ok": True,
                "durationMs": int((time.monotonic() - t0) * 1000),
                "ownerVramMiB": owner_vram,
                "ownerGiB": owner_gib,
                "borrowerGiB": borr_gib,
                "lendMs": lend_ms,
                "reclaimMs": reclaim_ms,
                "memFuseRejected": fuse_rejected,
                "detail": done,
            }
        finally:
            if owner_proc is not None and owner_proc.poll() is None:
                owner_proc.kill()
            daemon.stop()


def run_s8(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rexp-live-s8-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        owner_proc = None
        wild_proc = None
        try:
            owner_shm = tmp / "run" / "shm" / "s8.shm"
            create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
            owner_proc = subprocess.Popen(
                [py, str(script), "s8_import_then_uvm"],
                env=_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_stdout(owner_proc, "S8_IMPORT_OK", timeout_s=60.0)
            daemon.register_owner(job_id="live-s8", gpu_index=gpu, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm))
            time.sleep(0.5)
            elig_before = daemon._owners[gpu].is_lending_eligible()[0]
            assert elig_before, "False positive: import torch marked owner ineligible!"

            os.kill(owner_proc.pid, signal.SIGUSR1)
            _wait_stdout(owner_proc, "S8_UVM_CALLED", timeout_s=30.0)
            assert owner_proc.wait(timeout=15.0) == 0
            elig_after, reason = daemon._owners[gpu].is_lending_eligible()
            assert not elig_after and "uvm" in (reason or ""), f"UVM fuse did not trigger: {elig_after} {reason}"
            daemon.release_owner(gpu, job_id="live-s8")

            # Standalone non-gate PyTorch process protection
            wild_proc = subprocess.Popen(
                [py, str(script), "s8_external_wild"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_stdout(wild_proc, "S8_WILD_READY", timeout_s=60.0)
            daemon.poll_once()
            g_st = daemon.get_status()["gpus"][0]
            assert g_st["state"] == GpuPreemptState.DISABLED.value, f"Expected DISABLED for wild process, got {g_st}"
            assert wild_proc.poll() is None
            wild_proc.terminate()
            wild_proc.wait(timeout=15.0)
            return {"ok": True, "durationMs": int((time.monotonic() - t0) * 1000), "uvmReason": reason}
        finally:
            for p in (owner_proc, wild_proc):
                if p is not None and p.poll() is None:
                    p.kill()
            daemon.stop()


def run_s9(py: str, script: Path, gpu: int, gate_lib: str, ckpt: str) -> dict[str, Any]:
    t0 = time.monotonic()
    # 9a + 9b: #53 cancel in RUNNING, FROZEN, ever_restored=True + lock-timeout fallback eviction
    with tempfile.TemporaryDirectory(prefix="rexp-live-s9-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        try:
            for label in ("running", "frozen", "restored"):
                sub = daemon.submit_borrow({"name": f"live-s9-{label}", "command": f"{py} {script} s9_sleep_cuda", "gpuIndex": gpu})
                bid = sub["borrowId"]
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline and _gpu_vram_mib(gpu) < 200:
                    time.sleep(0.3)
                if label == "frozen":
                    daemon.reclaim_gpu(gpu, reason="s9_freeze")
                elif label == "restored":
                    daemon.reclaim_gpu(gpu, reason="s9_freeze")
                    daemon.release_owner(gpu)
                    time.sleep(1.0)
                res = daemon.cancel_borrow(bid)
                assert res["suspendBeforeKill"] is True
                time.sleep(0.5)
                assert _gpu_vram_mib(gpu) <= 50, f"VRAM leak after {label} cancel: {_gpu_vram_mib(gpu)} MiB"

            # Lock-timeout eviction wrapper: force lock failure on borrower PID -> must evict & unblock!
            sub_ev = daemon.submit_borrow(
                {"name": "live-s9-timeout", "command": f"{py} {script} s9_sleep_cuda", "gpuIndex": gpu, "autoRequeue": True}
            )
            ev_bid = sub_ev["borrowId"]
            ev_pid = sub_ev["job"]["pid"]
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and _gpu_vram_mib(gpu) < 200:
                time.sleep(0.3)
            fail_wrap = tmp / "fail_lock_ckpt.sh"
            fail_wrap.write_text(
                f"#!/usr/bin/env bash\n"
                f"if [[ \"$*\" == *\"--action lock\"* ]]; then\n"
                f"  echo 'simulated lock timeout' >&2; exit 124\n"
                f"fi\nexec \"{ckpt}\" \"$@\"\n",
                encoding="utf-8",
            )
            os.chmod(fail_wrap, 0o755)
            daemon.checkpoint.bin_path = str(fail_wrap)
            rec = daemon.reclaim_gpu(gpu, reason="s9_lock_timeout")
            assert rec["reclaimed"] is True, f"reclaim failed: {rec}"
            daemon.checkpoint.bin_path = ckpt
            bj_ev = next(j for j in daemon.get_status()["borrowJobs"] if j["borrowId"] == ev_bid)
            assert bj_ev["state"] == BorrowJobState.QUEUED.value, f"expected QUEUED after timeout eviction, got {bj_ev}"
            daemon.cancel_borrow(ev_bid)
            time.sleep(0.5)
            assert _gpu_vram_mib(gpu) <= 50
        finally:
            daemon.stop()

    # 9c: Real SIGKILL daemon crash recovery unblocks a lent PyTorch Owner
    with tempfile.TemporaryDirectory(prefix="rexp-live-s9c-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, [gpu], gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=60.0)
        cfg_yaml = tmp / "s9c.yaml"
        cfg_yaml.write_text(
            "\n".join(
                [
                    f"node_id: {cfg.node_id}",
                    f"slurm_node: {cfg.slurm_node}",
                    f"enabled_gpus: [{gpu}]",
                    f"cuda_checkpoint_bin: {ckpt}",
                    f"gate_lib_path: {gate_lib}",
                    "gpu_probe_bin: nvidia-smi",
                    f"runtime_dir: {cfg.runtime_dir}",
                    f"state_db_path: {cfg.state_db_path}",
                    f"borrow_log_dir: {cfg.borrow_log_dir}",
                    "use_systemd_scope: false",
                ]
            ),
            encoding="utf-8",
        )
        d1 = subprocess.Popen([py, "-m", "rexp", "preempt", "daemon", "--config", str(cfg_yaml)])
        d2 = None
        owner_proc = None
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not cfg.control_socket_path.exists():
                time.sleep(0.1)
            assert cfg.control_socket_path.exists()
            owner_shm = tmp / "run" / "shm" / "s9c.shm"
            create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
            owner_proc = subprocess.Popen(
                [py, str(script), "s1_owner", "1"],
                env={**_owner_env(gpu, gate_lib, owner_shm, cfg.gate_socket_path), "REXP_GATE_TIMEOUT_MS": "20000"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_stdout(owner_proc, "OWNER_IDLE 1", timeout_s=60.0)
            control_request(
                cfg.control_socket_path,
                {
                    "action": "REGISTER_OWNER",
                    "job_id": "live-s9c",
                    "gpu_index": gpu,
                    "uid": os.getuid(),
                    "pid": owner_proc.pid,
                    "shm_path": str(owner_shm),
                },
            )
            write_shm_state(owner_shm, REXP_STATE_LENT_OWNER)
            os.kill(d1.pid, signal.SIGKILL)
            d1.wait(timeout=5.0)
            os.kill(owner_proc.pid, signal.SIGUSR1)
            time.sleep(0.5)
            d2 = subprocess.Popen([py, "-m", "rexp", "preempt", "daemon", "--config", str(cfg_yaml)])
            _wait_stdout(owner_proc, "OWNER_DONE", timeout_s=30.0)
            assert owner_proc.wait(timeout=15.0) == 0
            assert read_shm(owner_shm)["state"] == REXP_STATE_ACTIVE
        finally:
            for p in (owner_proc, d1, d2):
                if p is not None and p.poll() is None:
                    p.kill()
                    p.wait(timeout=5.0)
    return {"ok": True, "durationMs": int((time.monotonic() - t0) * 1000), "finalVramMiB": _gpu_vram_mib(gpu)}


def run_s10(py: str, script: Path, gpu_ids: list[int], gate_lib: str, ckpt: str, hub_url: str | None) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rexp-live-s10-") as tmp_s:
        tmp = Path(tmp_s)
        cfg = _make_cfg(tmp, gpu_ids, gate_lib=gate_lib, cuda_ckpt=ckpt, poll_interval_s=0.5)
        daemon = PreemptDaemon(cfg)
        daemon.start()
        try:
            total_jobs = max(4, len(gpu_ids) * 2)
            bids = []
            for i in range(total_jobs):
                sub = daemon.submit_borrow({"name": f"live-s10-{i}", "command": f"{py} {script} s10_quick_job {i}"})
                bids.append(sub["borrowId"])
            deadline = time.monotonic() + 180.0
            while time.monotonic() < deadline:
                st = daemon.get_status()
                jobs = {j["borrowId"]: j for j in st["borrowJobs"]}
                if all(jobs.get(b, {}).get("state") == BorrowJobState.COMPLETED.value for b in bids):
                    break
                if any(jobs.get(b, {}).get("state") == BorrowJobState.FAILED.value for b in bids):
                    raise RuntimeError(f"A borrow job failed in S10: {jobs}")
                time.sleep(0.5)
            else:
                raise TimeoutError("S10 multi-GPU queue did not finish within 180s")

            hub_checked = False
            if hub_url:
                with urllib.request.urlopen(f"{hub_url.rstrip('/')}/api/preemption/status", timeout=10) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    assert payload.get("ok") is True
                    hub_checked = True
            return {
                "ok": True,
                "durationMs": int((time.monotonic() - t0) * 1000),
                "gpus": gpu_ids,
                "completedJobs": len(bids),
                "hubChecked": hub_checked,
            }
        finally:
            daemon.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-hardware PyTorch/CUDA 10-scenario preemption stress runner.")
    parser.add_argument("--python", default=sys.executable, help="PyTorch/CUDA Python executable.")
    parser.add_argument("--gpus", required=True, help="Comma-separated FREE physical GPU indices (e.g. 0,1).")
    parser.add_argument("--gate-lib", default="/usr/local/lib/rexp/librexp_gpu_gate.so")
    parser.add_argument("--cuda-checkpoint", default="/usr/local/bin/cuda-checkpoint")
    parser.add_argument("--scenarios", default="all", help="'all' or comma-separated numbers 1..10 (e.g. 1,2,5).")
    parser.add_argument(
        "--mem-fuse",
        "--allow-mem-fuse",
        dest="allow_mem_fuse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run S7 memory headroom fuse test (pass --no-mem-fuse to skip).",
    )
    parser.add_argument("--hub-url", default=None)
    parser.add_argument("--slurm-node", default=None)
    parser.add_argument("--json-report", default=None)
    args = parser.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpu_ids:
        print("ERROR: --gpus must specify at least one GPU index", file=sys.stderr)
        return 2

    if args.scenarios.strip().lower() == "all":
        selected = list(range(1, 11))
    else:
        selected = [int(x.strip().lstrip("sS")) for x in args.scenarios.split(",") if x.strip()]

    # Hard startup safety check: refuse to touch any already-occupied GPU!
    gpu_info = _assert_gpus_free_at_startup(gpu_ids)
    primary_gpu = gpu_ids[0]
    total_vram_mib = int(gpu_info[primary_gpu]["memTotalMiB"])

    with tempfile.TemporaryDirectory(prefix="rexp-live-workloads-") as wtmp:
        script_path = Path(wtmp) / "workloads.py"
        script_path.write_text(_PYTORCH_WORKLOADS_SCRIPT, encoding="utf-8")

        report: dict[str, Any] = {
            "gpus": gpu_ids,
            "gateLib": args.gate_lib,
            "cudaCheckpoint": args.cuda_checkpoint,
            "scenarios": {},
            "ok": True,
        }

        runners = {
            1: lambda: run_s1(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint),
            2: lambda: run_s2(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint),
            3: lambda: run_s3(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint),
            4: lambda: run_s4(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint),
            5: lambda: run_s5(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint),
            6: lambda: run_s6(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint, args.slurm_node),
            7: lambda: run_s7(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint, total_vram_mib, args.allow_mem_fuse),
            8: lambda: run_s8(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint),
            9: lambda: run_s9(args.python, script_path, primary_gpu, args.gate_lib, args.cuda_checkpoint),
            10: lambda: run_s10(args.python, script_path, gpu_ids, args.gate_lib, args.cuda_checkpoint, args.hub_url),
        }

        for num in selected:
            key = f"S{num}"
            print(f"=== Running {key} on GPU(s) {gpu_ids} ===", flush=True)
            try:
                res = runners[num]()
                report["scenarios"][key] = res
                print(f"PASS {key}: {json.dumps(res)}", flush=True)
            except Exception as exc:
                report["ok"] = False
                report["scenarios"][key] = {"ok": False, "error": str(exc)}
                print(f"FAIL {key}: {exc}", file=sys.stderr, flush=True)

        if args.json_report:
            Path(args.json_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
